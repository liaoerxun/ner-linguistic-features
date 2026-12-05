#!/usr/bin/env python3
"""Step 07: logistic-regression extension of frozen CoNLL-2003 DT experiments.

Commands: smoke (synthetic only), dev (train/dev + freeze), evaluate (test only
once after LR freeze). No earlier outputs are modified. This is a retrospective
cross-classifier extension, not a jointly preregistered DT/LR test experiment.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata as md
import json
import warnings
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

import step02_dt_baseline as v3
from step03_feature_selection import binary_information_gain
from step04_ablation_controls import GROUPS, feature_groups, frequency_bins, stratified_random
import step05_robustness as v6
import step06_dt_heldout as v7

VERSION = 'step07-logistic-regression-renamed-v1'
CS = (0.01, 0.1, 1.0, 10.0)
KS = tuple(v7.KS)
SEED = v7.SEED
MAX_ITER = 5000
TOL = 1e-4
REPEATS = 20
BOOT_N = 1000
SOURCES = tuple(v7.SOURCE_FILES) + ('step07_logistic_regression.py',)
ERROR_COLUMNS = ['model','sentence_index','side','entity_type','error_category','start','end','entity_text','context','overlapping_other_spans']


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def now():
    return datetime.now(timezone.utc).isoformat()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def write_json(path, obj):
    with path.open('x', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)
        f.write('\n')


def write_jsonl(path, rows):
    with path.open('x', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')


def hashes():
    root = Path(__file__).resolve().parent
    return {name: v7.sha256_file(root / name) for name in SOURCES}


def versions():
    return {p: md.version(p) for p in ('numpy','scipy','scikit-learn','seqeval','threadpoolctl')}


def prepare(train, other):
    rows, y = v3.vector_rows(train, 'C4')
    vec = DictVectorizer(sparse=True)
    x = vec.fit_transform(rows).tocsr()
    del rows
    z = transform(vec, other)
    x.eliminate_zeros()
    require(np.all(x.data == 1), 'Expected binary train indicators')
    return vec, x, y, z


def transform(vec, sentences):
    rows, _ = v3.vector_rows(sentences, 'C4')
    z = vec.transform(rows).tocsr()
    z.eliminate_zeros()
    require(np.all(z.data == 1), 'Expected binary evaluation indicators')
    return z


def make_subsets(x, y, names, ks, repeats):
    ig, freq = binary_information_gain(x, y)
    n = x.shape[1]
    require(max(ks) < n, 'Feature budget must be smaller than full space')
    order_ig = np.lexsort((np.arange(n), -ig))
    order_freq = np.lexsort((np.arange(n), -freq))
    groups = feature_groups(names)
    bins = frequency_bins(freq)
    subsets = {'FULL': np.arange(n, dtype=np.int64)}
    for k in ks:
        target = np.sort(order_ig[:k]).astype(np.int64)
        subsets[f'IG_{k}'] = target
        subsets[f'FREQUENCY_{k}'] = np.sort(order_freq[:k]).astype(np.int64)
        for r in range(1, repeats + 1):
            seed = SEED + 100000 + 1009*k + 31*r + 10000000
            subsets[f'GROUP_FREQ_RANDOM_{k}_r{r}'] = stratified_random(groups, bins, target, seed, True)
    return subsets, groups, ig, freq


def tree_id(key, n):
    if key == 'FULL':
        return f'FULL_k{n}_d12'
    method, k, *rep = key.rsplit('_', 2) if key.startswith('GROUP_FREQ_RANDOM') else key.split('_')
    return f'{method}_k{k}_d12' + (f'_{rep[0]}' if rep else '')


def lr_id(key, n):
    return 'LR_' + tree_id(key, n).replace('_d12', '')


def subset_sha(idx):
    return v7.selected_sha(np.asarray(idx, dtype=np.int64))


def model_fit(x, y, c):
    # lbfgs + finite C uses L2 by default; for >=3 classes sklearn uses multinomial.
    # Do not pass deprecated multi_class or penalty parameters.
    model = LogisticRegression(solver='lbfgs', C=c, max_iter=MAX_ITER,
                               tol=TOL, class_weight=None, random_state=SEED)
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        model.fit(x, y)
    require(int(model.n_iter_.max()) < MAX_ITER, 'LR reached iteration limit; stop before proceeding')
    return model


def assess(model, z, sentences):
    gold = [s[2] for s in sentences]
    raw = v3.unflatten(model.predict(z).tolist(), sentences)
    scores, fixed = v3.evaluate(gold, raw)
    counts, by_type = v6.per_sentence_counts(gold, fixed)
    independent = v6.prf(counts)
    for metric in ('precision','recall','f1'):
        require(abs(independent[metric] - scores[metric]) <= 1e-6, 'seqeval / manual span mismatch')
    return scores, counts, by_type, raw, fixed


def coverage(x):
    return round(float(np.mean(x.getnnz(axis=1) > 0)), 6)


def prediction_records(mid, sentences, raw, fixed):
    return ({'model':mid,'sentence_index':i,'tokens':s[0],'gold':s[2],
             'pred_raw':r,'pred_iob2':p} for i,(s,r,p) in enumerate(zip(sentences,raw,fixed)))


def comparison_specs(keys, n):
    return [(lr_id(f'IG_{k}',n), lr_id(f'FREQUENCY_{k}',n)) for k in keys] + [
        (lr_id('IG_500',n),lr_id('FULL',n)), (lr_id('FREQUENCY_250',n),lr_id('FULL',n))]


def boot_rows(counts, pairs, n_sent, seed, note):
    indices = np.random.default_rng(seed).integers(0,n_sent,size=(BOOT_N,n_sent),dtype=np.int32)
    boot = {m:v6.bootstrap_f1(a,indices) for m,a in counts.items()}
    rows = []
    for a,b in pairs:
        delta = boot[a]-boot[b]
        lo,hi = np.quantile(delta,[.025,.975])
        rows.append({'model_a':a,'model_b':b,'delta_f1_a_minus_b':round(v6.prf(counts[a])['f1']-v6.prf(counts[b])['f1'],6),
                     'bootstrap_ci95_low':round(float(lo),6),'bootstrap_ci95_high':round(float(hi),6),
                     'bootstrap_repeats':BOOT_N,'resampling_unit':'sentence','note':note})
    return rows, boot


def dev(args):
    require(not args.out.exists(), 'Dev output already exists; choose a fresh path')
    require(args.train.resolve()!=args.dev.resolve(), 'Train and dev must differ')
    require(args.train.name=='eng.train' and args.dev.name=='eng.testa', 'Use official train/dev filenames')
    cfg = read_json(args.stage4 / 'run_config.json')
    old_rows = read_csv(args.stage4 / 'model_results.csv')
    v7.validate_stage4(cfg,old_rows,args.train,args.dev)
    require(cfg.get('matched_repeats')==REPEATS, 'Need original 20 matched random draws')
    old = {r['model']:r for r in old_rows}
    require(len(old)==len(old_rows)==67,'Expected 67 distinct Step 05 runs')
    train, development = v3.read_conll(args.train),v3.read_conll(args.dev)
    vec,x,y,z = prepare(train,development)
    n=x.shape[1]
    require((len(train),len(development),n)==(v7.EXPECTED_TRAIN_SENTENCES,v7.EXPECTED_DEV_SENTENCES,v7.EXPECTED_FEATURES),'Unexpected split size or feature count')
    require(set(y)=={'O'} | {f'{p}-{t}' for p in ('B','I') for t in v6.ENTITY_TYPES},'Unexpected train label inventory')
    subsets,groups,ig,freq = make_subsets(x,y,vec.get_feature_names_out(),KS,REPEATS)
    for key,idx in subsets.items():
        require(old[tree_id(key,n)]['selected_sha256']==subset_sha(idx),f'DT/LR subset mismatch: {key}')
    args.out.mkdir(parents=True,exist_ok=False)
    print('All 67 feature-subset hashes match Step 05. No test access.',flush=True)
    tuning=[]; full_cache={}
    for c in CS:
        model=model_fit(x,y,c)
        scores,*rest=assess(model,z,development)
        tuning.append({'C':c,'n_iter':int(model.n_iter_.max()),**scores})
        full_cache[c]=model
        print(f'C={c:g} dev F1={scores["f1"]:.6f}',flush=True)
    c=max(tuning,key=lambda r:(r['f1'],-r['C']))['C']
    v6.save_csv(args.out/'regularization_selection.csv',tuning)
    print(f'Fixed C={c:g}; reused across every subset.',flush=True)
    records=[]; cumulative=[]; ablation=[]; counts={}; types=[]; errors=[]; preds=[]
    def run(key,idx,detail=False):
        tr,dv=x[:,idx].tocsr(),z[:,idx].tocsr()
        model=full_cache[c] if key=='FULL' else model_fit(tr,y,c)
        scores,ct,bt,raw,fixed=assess(model,dv,development)
        mid=lr_id(key,n) if key in subsets else 'LR_'+key
        row={'model':mid,'key':key,'k':len(idx),'C':c,'n_iter':int(model.n_iter_.max()),
             'train_coverage':coverage(tr),'dev_coverage':coverage(dv),
             'selected_sha256':subset_sha(idx),**scores}
        if detail:
            counts[mid]=ct
            types.extend({'model':mid,'entity_type':t,**v6.prf(a)} for t,a in bt.items())
            errors.extend(v6.collect_errors(mid,development,fixed,10))
            preds.extend(prediction_records(mid,development,raw,fixed))
        print(f'{mid} dev F1={scores["f1"]:.6f}',flush=True)
        return row
    keep=[]
    for condition,g in zip(('C1','C2','C3','C4'),GROUPS):
        keep.append(g)
        row=run('FULL' if condition=='C4' else condition,np.flatnonzero(np.isin(groups,keep)))
        cumulative.append({'condition':condition,**row})
    for g in GROUPS:
        ablation.append({'excluded_group':g,**run('DROP_'+g,np.flatnonzero(groups!=g))})
    for key,idx in subsets.items():
        row=run(key,idx,not key.startswith('GROUP_FREQ_RANDOM'))
        tid=tree_id(key,n)
        target=subsets.get('IG_'+str(len(idx)))
        row.update({'dt_model':tid,'dt_f1':float(old[tid]['f1']),
                    'overlap_with_ig':len(np.intersect1d(idx,target)) if target is not None else ''})
        records.append(row)
    full=next(r for r in records if r['key']=='FULL')
    ablation.insert(0,{'excluded_group':'',**{k:full[k] for k in ablation[0] if k!='excluded_group'}})
    v6.save_csv(args.out/'cumulative_summary.csv',cumulative)
    v6.save_csv(args.out/'ablation_summary.csv',ablation)
    v6.save_csv(args.out/'model_results.csv',records)
    v6.save_csv(args.out/'entity_type_scores.csv',types)
    v6.save_csv(args.out/'error_examples.csv',errors,ERROR_COLUMNS)
    write_jsonl(args.out/'prediction_sequences.jsonl',preds)
    robustness=[]
    for k in KS:
        rows=[r for r in records if r['key'].startswith(f'GROUP_FREQ_RANDOM_{k}_')]
        f=np.array([r['f1'] for r in rows]); dt=np.array([r['dt_f1'] for r in rows])
        a=next(r for r in records if r['key']==f'IG_{k}'); b=next(r for r in records if r['key']==f'FREQUENCY_{k}')
        robustness.append({'k':k,'lr_ig_f1':a['f1'],'lr_frequency_f1':b['f1'],'lr_random_mean_f1':float(f.mean()),'lr_random_sd_f1':float(f.std(ddof=1)),
                           'lr_random_min_f1':float(f.min()),'lr_random_max_f1':float(f.max()),'lr_ig_minus_frequency':a['f1']-b['f1'],
                           'lr_ig_minus_random_mean':a['f1']-float(f.mean()),'dt_ig_f1':a['dt_f1'],'dt_frequency_f1':b['dt_f1'],
                           'dt_random_mean_f1':float(dt.mean()),'dt_random_sd_f1':float(dt.std(ddof=1)),
                           'dt_ig_minus_frequency':a['dt_f1']-b['dt_f1'],'matched_repeats':len(rows),
                           'mean_overlap_fraction':float(np.mean([r['overlap_with_ig']/k for r in rows])),
                           'unique_random_subsets':len({r['selected_sha256'] for r in rows})})
    v6.save_csv(args.out/'robustness_summary.csv',robustness)
    paired,_=boot_rows(counts,comparison_specs(KS,n),len(development),SEED+40000000,'Exploratory dev; fixed predictions, unadjusted percentile CI')
    v6.save_csv(args.out/'paired_bootstrap.csv',paired)
    deterministic={key:subset_sha(idx) for key,idx in subsets.items() if not key.startswith('GROUP_FREQ_RANDOM')}
    manifest={'version':VERSION,'frozen_utc':now(),'train_sha256':v7.sha256_file(args.train),'dev_sha256':v7.sha256_file(args.dev),
              'stage4_config_sha256':v7.sha256_file(args.stage4/'run_config.json'),'stage4_results_sha256':v7.sha256_file(args.stage4/'model_results.csv'),
              'source_sha256':hashes(),'versions':versions(),'C':c,'C_grid':list(CS),'selection':'max dev entity F1; ties smaller C',
              'solver':'lbfgs','penalty':'L2 (default)','max_iter':MAX_ITER,'tol':TOL,'class_weight':None,'seed':SEED,'k_budgets':list(KS),'total_features':n,
              'matched_repeats':REPEATS,'threads':args.threads,'all_subsets_verified_against_stage4':True,'subsets':deterministic,
              'dev_output_sha256':{p.name:v7.sha256_file(p) for p in sorted(args.out.iterdir()) if p.is_file()},
              'test_comparisons':comparison_specs(KS,n),'test_data_accessed_by_stage7_dev':False,
              'design':'retrospective cross-classifier extension; originally developed after DT test access; rerun freezes LR before its evaluation'}
    write_json(args.out/'frozen_protocol.json',manifest)
    print('Frozen LR protocol saved. Test has not been opened by Step 07 dev.',flush=True)


def load_dt_predictions(path, sentences, rows):
    n=len(sentences)
    models={r['model'] for r in rows}
    pred={m:[None]*n for m in models}
    raw={m:[None]*n for m in models}
    with path.open(encoding='utf-8') as f:
        for line in f:
            r=json.loads(line); m=r['model']; i=r['sentence_index']
            require(m in models and isinstance(i,int) and 0<=i<n and pred[m][i] is None,'Invalid/duplicate DT prediction record')
            require(r['tokens']==sentences[i][0] and r['gold']==sentences[i][2],'DT test token/gold alignment mismatch')
            require(v3.repair_iob2(r['pred_raw'])[0]==r['pred_iob2'],'DT BIO repair mismatch')
            pred[m][i]=r['pred_iob2']; raw[m][i]=r['pred_raw']
    gold=[s[2] for s in sentences]; counts={}
    for r in rows:
        m=r['model']
        require(all(p is not None for p in pred[m]),'Incomplete DT predictions')
        scores,fixed=v3.evaluate(gold,raw[m]); require(fixed==pred[m],'DT repaired sequences differ')
        for metric in ('precision','recall','f1'):
            require(abs(scores[metric]-float(r[metric]))<=1e-6,f'DT prediction/CSV {metric} mismatch')
        counts[m]=v6.per_sentence_counts(gold,pred[m])[0]
    return counts


def evaluate(args):
    require(not args.out.exists(),'Test output exists; refusing to overwrite or retune')
    m=read_json(args.manifest)
    require(m.get('version')==VERSION and m.get('test_data_accessed_by_stage7_dev') is False,'Invalid LR freeze manifest')
    require(m['source_sha256']==hashes() and m['versions']==versions(),'Source or software environment changed since LR freeze')
    for file,h in m['dev_output_sha256'].items():
        require(v7.sha256_file(args.manifest.parent/file)==h,f'Frozen dev output changed: {file}')
    require(m['train_sha256']==v7.sha256_file(args.train),'Training data changed')
    require(m['threads']==args.threads,'Use the same --threads as dev freeze')
    require(m['C'] in CS and m['C_grid']==list(CS) and m['solver']=='lbfgs' and m['max_iter']==MAX_ITER and m['tol']==TOL and m['seed']==SEED and m['class_weight'] is None,'Invalid frozen LR settings')
    require(m['k_budgets']==list(KS) and m['total_features']==v7.EXPECTED_FEATURES and m['test_comparisons']==[list(p) for p in comparison_specs(KS,m['total_features'])],'Frozen comparison protocol changed')
    require(args.test.name=='eng.testb' and args.test.resolve()!=args.train.resolve(),'Expected official test file')
    dt_manifest=read_json(args.dt_manifest)
    dt_prov=read_json(args.dt_test/'evaluation_provenance.json')
    require(dt_prov.get('one_time_evaluation') is True and dt_prov.get('test_used_for_selection') is False,'Missing frozen DT test provenance')
    require(dt_prov['freeze_manifest_sha256']==v7.sha256_file(args.dt_manifest),'DT manifest hash mismatch')
    require(dt_manifest['train_sha256']==dt_prov['train_sha256']==m['train_sha256'] and dt_manifest['dev_sha256']==m['dev_sha256'],'DT/LR train or dev mismatch')
    require(dt_manifest['stage4_config_sha256']==m['stage4_config_sha256'] and dt_manifest['stage4_results_sha256']==m['stage4_results_sha256'],'DT/LR Step 05 provenance mismatch')
    # Verify original v3-v7 sources, independently of LR freeze.
    require(all(m['source_sha256'].get(k)==v for k,v in dt_manifest['source_sha256'].items()),'Original DT source changed')
    vec,x,y,dt_subsets,_=v7.get_train_ranking(args.train)
    n=x.shape[1]; keys=['FULL']+[f'{method}_{k}' for method in ('IG','FREQUENCY') for k in KS]
    require(set(m['subsets'])==set(keys),'Unexpected frozen LR candidate set')
    for key in keys:
        tid=tree_id(key,n); h=subset_sha(dt_subsets[tid])
        require(h==m['subsets'][key]==dt_manifest['features_by_model_sha256'][tid],f'Frozen feature subset mismatch: {key}')
    dt_rows=read_csv(args.dt_test/'test_model_results.csv')
    require(len(dt_rows)==7 and {r['model'] for r in dt_rows}==set(v7.MODEL_IDS)==set(dt_prov['models_evaluated']),'Unexpected DT test candidate set')
    for r in dt_rows:
        require(r['selected_sha256']==subset_sha(dt_subsets[r['model']]),'DT test subset hash mismatch')
    # Fit all LR models on train before accessing test content.
    models={key:model_fit(x[:,dt_subsets[tree_id(key,n)]].tocsr(),y,m['C']) for key in keys}
    test_hash=v7.sha256_file(args.test)
    require(test_hash==dt_prov['test_sha256'] and test_hash not in (m['train_sha256'],m['dev_sha256']),'Test hash differs from original DT evaluation')
    args.out.mkdir(parents=True,exist_ok=False)
    test=v3.read_conll(args.test); z=transform(vec,test)
    require(len(test)==dt_prov['test_sentences'] and z.shape[0]==dt_prov['test_tokens'],'DT/LR test shape mismatch')
    counts=load_dt_predictions(args.dt_test/'test_prediction_sequences.jsonl',test,dt_rows)
    dt_by_id={r['model']:r for r in dt_rows}
    summary=[]; types=[]; errors=[]; preds=[]; comparison=[]
    for key in keys:
        tid=tree_id(key,n); mid=lr_id(key,n); idx=dt_subsets[tid]
        scores,ct,bt,raw,fixed=assess(models[key],z[:,idx].tocsr(),test)
        counts[mid]=ct
        method=key.split('_')[0]
        summary.append({'model':mid,'method':method,'selected_features':len(idx),'fraction_features':round(len(idx)/n,6),'C':m['C'],
                        'n_iter':int(models[key].n_iter_.max()),'test_coverage':coverage(z[:,idx]),'selected_sha256':subset_sha(idx),**v6.prf(ct),
                        **{k:scores[k] for k in ('invalid_I','total_pred_I','invalid_I_rate')}})
        types.extend({'model':mid,'method':method,'entity_type':t,**v6.prf(a)} for t,a in bt.items())
        errors.extend(v6.collect_errors(mid,test,fixed,8)); preds.extend(prediction_records(mid,test,raw,fixed))
        d=dt_by_id[tid]
        comparison.append({'method':method,'k':len(idx),'dt_model':tid,'lr_model':mid,
                           **{f'{name}_{metric}':float(r[metric]) for name,r in [('dt',d),('lr',scores)] for metric in ('precision','recall','f1')}})
        print(f'{mid} test F1={scores["f1"]:.6f}',flush=True)
    full=next(r for r in comparison if r['method']=='FULL')
    for r in comparison:
        for name in ('dt','lr'):
            r[f'{name}_delta_vs_full']=round(r[f'{name}_f1']-full[f'{name}_f1'],6)
        r['lr_minus_dt_f1']=round(r['lr_f1']-r['dt_f1'],6)
    v6.save_csv(args.out/'test_model_results.csv',summary)
    v6.save_csv(args.out/'test_entity_type_scores.csv',types)
    v6.save_csv(args.out/'test_error_examples.csv',errors,ERROR_COLUMNS)
    write_jsonl(args.out/'test_prediction_sequences.jsonl',preds)
    v6.save_csv(args.out/'cross_classifier_test.csv',comparison)
    pairs=comparison_specs(KS,n)
    paired,boot=boot_rows(counts,pairs,len(test),v7.BOOTSTRAP_SEED,'Retrospective LR extension; unadjusted percentile CI')
    v6.save_csv(args.out/'test_paired_bootstrap.csv',paired)
    cross=[]
    for key in keys:
        a=lr_id(key,n); b=tree_id(key,n); diff=boot[a]-boot[b]; lo,hi=np.quantile(diff,[.025,.975])
        cross.append({'comparison':'LR minus DT','key':key,'delta_f1':round(v6.prf(counts[a])['f1']-v6.prf(counts[b])['f1'],6),
                      'ci95_low':round(float(lo),6),'ci95_high':round(float(hi),6),'bootstrap_repeats':BOOT_N})
    # Difference-in-differences: does the IG-vs-frequency contrast vary by classifier?
    for k in KS:
        a,b=f'IG_{k}',f'FREQUENCY_{k}'
        ids=[lr_id(a,n),lr_id(b,n),tree_id(a,n),tree_id(b,n)]
        diff=boot[ids[0]]-boot[ids[1]]-boot[ids[2]]+boot[ids[3]]; lo,hi=np.quantile(diff,[.025,.975])
        f=[v6.prf(counts[i])['f1'] for i in ids]
        cross.append({'comparison':'(LR IG - LR frequency) - (DT IG - DT frequency)','key':f'k{k}',
                      'delta_f1':round(f[0]-f[1]-f[2]+f[3],6),'ci95_low':round(float(lo),6),'ci95_high':round(float(hi),6),'bootstrap_repeats':BOOT_N})
    v6.save_csv(args.out/'cross_classifier_bootstrap.csv',cross)
    write_json(args.out/'evaluation_provenance.json',{'version':VERSION,'evaluated_utc':now(),'test_sha256':test_hash,'test_sentences':len(test),'test_tokens':z.shape[0],
        'train_sha256':m['train_sha256'],'lr_manifest_sha256':v7.sha256_file(args.manifest),'dt_manifest_sha256':v7.sha256_file(args.dt_manifest),
        'dt_provenance_sha256':v7.sha256_file(args.dt_test/'evaluation_provenance.json'),'dt_results_sha256':v7.sha256_file(args.dt_test/'test_model_results.csv'),
        'dt_predictions_sha256':v7.sha256_file(args.dt_test/'test_prediction_sequences.jsonl'),'models_evaluated':[r['model'] for r in summary],
        'C':m['C'],'bootstrap_seed':v7.BOOTSTRAP_SEED,'bootstrap_repeats':BOOT_N,'resampling_unit':'sentence',
        'metric':'strict IOB2 exact-span after v3 deterministic repair','design':m['design'],'one_time_evaluation':True,
        'note':'Do not tune on test outcomes; descriptive comparisons; no multiplicity correction; fixed-model sentence bootstrap only.'})
    print('Step 07 test completed. Existing DT/BERT outputs unchanged.',flush=True)


def smoke():
    # Synthetic sentences exercise real parser-independent v3 feature extraction,
    # ranking, selection, LR fitting, decoding, and bootstrap without test files.
    train=[]
    for i in range(24):
        for typ,word in [('PER','Alice'),('LOC','London'),('ORG','Acme'),('MISC','Dutch')]:
            train.append(([word,str(i),'works','today'],['NNP','CD','VBZ','NN'],[f'B-{typ}',f'I-{typ}','O','O']))
    dev_s=train[::3]
    vec,x,y,z=prepare(train,dev_s); n=x.shape[1]
    subsets,groups,_,_=make_subsets(x,y,vec.get_feature_names_out(),(5,10),2)
    for key,idx in subsets.items():
        require(len(idx)==len(np.unique(idx)), 'Duplicate synthetic subset')
        require(tree_id(key,n).startswith(('FULL','IG','FREQUENCY','GROUP_FREQ_RANDOM')),'Bad identifier')
    model=model_fit(x,y,1.0); scores,ct,*_=assess(model,z,dev_s)
    rows,_=boot_rows({'a':ct,'b':ct},[('a','b')],len(dev_s),42,'synthetic')
    require(rows[0]['delta_f1_a_minus_b']==rows[0]['bootstrap_ci95_low']==rows[0]['bootstrap_ci95_high']==0,'Paired bootstrap failed')
    print(f'Synthetic smoke passed: {n} features; {len(subsets)} subsets; {len(model.classes_)} labels; F1={scores["f1"]:.6f} (NOT a real-data result)')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='action',required=True)
    d=sub.add_parser('dev',help='Run full train/dev experiments and freeze LR settings')
    d.add_argument('--train',type=Path,default=Path('data/eng.train'))
    d.add_argument('--dev',type=Path,default=Path('data/eng.testa'))
    d.add_argument('--stage4',type=Path,default=Path('results/step05_robustness'))
    d.add_argument('--out',type=Path,default=Path('results/step07_logistic_regression/dev'))
    e=sub.add_parser('evaluate',help='Evaluate frozen LR models on same official test as DT')
    e.add_argument('--train',type=Path,default=Path('data/eng.train'))
    e.add_argument('--test',type=Path,default=Path('data/eng.testb'))
    e.add_argument('--manifest',type=Path,default=Path('results/step07_logistic_regression/dev/frozen_protocol.json'))
    e.add_argument('--dt-manifest',type=Path,default=Path('results/step06_dt_heldout/frozen_protocol.json'))
    e.add_argument('--dt-test',type=Path,default=Path('results/step06_dt_heldout/test'))
    e.add_argument('--out',type=Path,default=Path('results/step07_logistic_regression/test'))
    sub.add_parser('smoke',help='Synthetic smoke test; no files or real dataset')
    for s in (d,e):
        s.add_argument('--threads',type=int,default=1,help='BLAS thread limit; default 1')
    args=p.parse_args()
    if getattr(args,'threads',1)<1: p.error('threads must be >= 1')
    try:
        with threadpool_limits(limits=getattr(args,'threads',1)):
            if args.action=='smoke': smoke()
            elif args.action=='dev': dev(args)
            else: evaluate(args)
    except (OSError,ValueError,RuntimeError,KeyError,ConvergenceWarning) as exc:
        p.exit(2,f'ERROR: {exc}\n')


if __name__=='__main__':
    main()
