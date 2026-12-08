#!/usr/bin/env python3
"""Read frozen NER outputs and export paper-ready figures and tables.

Usage (from repository root):
    uv run python scripts/step10_visualize_results.py
    uv run python scripts/step10_visualize_results.py --validate-only
    uv run python scripts/step10_visualize_results.py --results results.zip --output figures

Dependencies: numpy, pandas, matplotlib. No training or prediction is performed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import zipfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, FuncFormatter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
if ROOT.name == 'scripts':
    ROOT = ROOT.parent

DT, LR = '#0072B2', '#D55E00'
COLORS = {'IG': '#0072B2', 'FREQUENCY': '#D55E00', 'FULL': '#454545',
          'RANDOM': '#999999', 'GROUP_RANDOM': '#009E73', 'GROUP_FREQ_RANDOM': '#777777'}
LABELS = {'IG': 'Information gain', 'FREQUENCY': 'Frequency', 'FULL': 'Full C4',
          'RANDOM': 'Uniform random', 'GROUP_RANDOM': 'Group-matched random',
          'GROUP_FREQ_RANDOM': 'Group + frequency-matched random'}
GROUPS = ['ORTHO', 'MORPH', 'POS', 'CONTEXT']
GROUP_COLORS = ['#0072B2', '#E69F00', '#009E73', '#CC79A7']
BUDGETS = [250, 500, 1000]

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.titleweight': 'bold',
    'axes.labelsize': 9, 'axes.titlesize': 10, 'legend.fontsize': 8,
    'legend.frameon': False, 'figure.dpi': 130, 'savefig.dpi': 300,
    'pdf.fonttype': 42, 'svg.fonttype': 'none', 'axes.axisbelow': True})

class Results:
    def __init__(self, path):
        self.path = path
        self.zip = zipfile.ZipFile(path) if path.is_file() else None
    def read(self, rel):
        if self.zip:
            with self.zip.open('results/' + rel) as f:
                return pd.read_csv(f)
        return pd.read_csv(self.path / rel)
    def config(self, rel):
        if self.zip:
            return json.loads(self.zip.read('results/' + rel))
        return json.loads((self.path / rel).read_text())
    def close(self):
        if self.zip:
            self.zip.close()


def load(r):
    paths = {
        'pilot':'step01_pilot/summary.csv', 'baseline':'step02_dt_baseline/summary.csv',
        'sweep':'step03_feature_selection/summary.csv', 'ranking':'step03_feature_selection/feature_ranking.csv',
        'controls':'step04_ablation_controls/selection_controls.csv', 'dt_ablation':'step04_ablation_controls/ablation_summary.csv',
        'composition':'step04_ablation_controls/ig_composition.csv', 'dt_dev':'step05_robustness/model_results.csv',
        'dt_dev_boot':'step05_robustness/paired_bootstrap.csv', 'dt_dev_entity':'step05_robustness/entity_type_scores.csv',
        'dt_test':'step06_dt_heldout/test/test_model_results.csv', 'dt_test_boot':'step06_dt_heldout/test/test_paired_bootstrap.csv',
        'dt_test_entity':'step06_dt_heldout/test/test_entity_type_scores.csv',
        'lr_dev':'step07_logistic_regression/dev/model_results.csv', 'lr_cumulative':'step07_logistic_regression/dev/cumulative_summary.csv',
        'lr_ablation':'step07_logistic_regression/dev/ablation_summary.csv', 'lr_regularization':'step07_logistic_regression/dev/regularization_selection.csv',
        'lr_dev_boot':'step07_logistic_regression/dev/paired_bootstrap.csv', 'lr_dev_entity':'step07_logistic_regression/dev/entity_type_scores.csv',
        'lr_test':'step07_logistic_regression/test/test_model_results.csv', 'lr_test_boot':'step07_logistic_regression/test/test_paired_bootstrap.csv',
        'lr_test_entity':'step07_logistic_regression/test/test_entity_type_scores.csv',
        'cross':'step07_logistic_regression/test/cross_classifier_test.csv', 'cross_boot':'step07_logistic_regression/test/cross_classifier_bootstrap.csv',
        'bert':'step08_bert_reference/bert_test_results.csv', 'bert_entity':'step08_bert_reference/bert_entity_type_scores.csv'}
    d = {k:r.read(v) for k,v in paths.items()}
    d['total'] = int(r.config('step06_dt_heldout/frozen_protocol.json')['total_features'])
    d['depth'] = int(r.config('step06_dt_heldout/frozen_protocol.json')['depth'])
    d['C'] = float(r.config('step07_logistic_regression/dev/frozen_protocol.json')['C'])
    d['lr_dev'] = d['lr_dev'].assign(method=d['lr_dev'].key.str.replace(r'_\d+(?:_r\d+)?$', '', regex=True))
    return d


def validate(d):
    for key in ['dt_test','lr_test']:
        a = d[key]
        expected = {(m,k) for m in ['IG','FREQUENCY'] for k in BUDGETS} | {('FULL',d['total'])}
        assert set(zip(a.method,a.selected_features)) == expected and len(a)==len(expected), key
    t = d['dt_test'].merge(d['lr_test'], on=['method','selected_features'], suffixes=('_dt','_lr'), validate='one_to_one')
    assert (t.selected_sha256_dt == t.selected_sha256_lr).all(), 'Feature subset mismatch'
    for c in ['dt','lr']:
        a = d[c+'_dev']
        assert (a[a.method=='GROUP_FREQ_RANDOM'].groupby('k').size().reindex(BUDGETS)==20).all(), c
        m = d[c+'_test'].merge(d['cross'],left_on=['method','selected_features'],right_on=['method','k'],validate='one_to_one')
        assert np.allclose(m.f1,m[c+'_f1']), 'Cross-classifier mismatch'
    for name,a in d.items():
        if isinstance(a,pd.DataFrame) and 'f1' in a:
            assert a.f1.between(0,1).all(), name
    assert len(d['ranking'])==d['total']
    assert len(d['cross_boot'])==10


def fig(n=1, size=None):
    f, a = plt.subplots(1,n,figsize=size or (3.5*n,3.0),squeeze=False,layout='constrained')
    return f,a.ravel()


def score(ax, label='Entity-level micro-F1 (%)', bottom=0, top=1):
    ax.set_ylabel(label); ax.set_ylim(bottom,top); ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0)); ax.grid(axis='y',alpha=.2)


def delta_axis(ax, horizontal=False):
    if horizontal:
        ax.axvline(0,color='.45',lw=1,ls='--'); ax.set_xlabel('Difference in micro-F1 (pp)'); ax.grid(axis='x',alpha=.2)
    else:
        ax.axhline(0,color='.45',lw=1,ls='--'); ax.set_ylabel('Difference in micro-F1 (pp)'); ax.grid(axis='y',alpha=.2)


def annotate(ax, bars, fmt=lambda x:f'{x*100:.1f}'):
    ax.bar_label(bars,labels=[fmt(b.get_height()) for b in bars],padding=2,fontsize=7)


def cumulative_ablation(d):
    f,(a,b)=fig(2,(7.3,3.15)); x=np.arange(4); w=.36
    dt=d['baseline'].query('class_weight == "none" and requested_depth == @depth',local_dict={'depth':d['depth']}).set_index('condition').reindex(['C1','C2','C3','C4'])
    lr=d['lr_cumulative'].set_index('condition').reindex(dt.index)
    for i,(name,s,color) in enumerate([('DT',dt,DT),('LR',lr,LR)]):
        annotate(a,a.bar(x+(i-.5)*w,s.f1,w,label=name,color=color))
    a.set_xticks(x,dt.index); score(a,top=.9); a.set_title('(a) Cumulative feature sets'); a.legend(loc='upper left')
    for i,(name,s,color) in enumerate([('DT',d['dt_ablation'].query('depth_requested == @depth',local_dict={'depth':d['depth']}),DT),('LR',d['lr_ablation'],LR)]):
        full=s.loc[s.excluded_group.isna(),'f1'].item()
        values=100*(s.set_index('excluded_group').reindex(GROUPS).f1-full)
        b.bar(x+(i-.5)*w,values,w,color=color,label=name)
    b.set_xticks(x,GROUPS); delta_axis(b); b.set_title('(b) Leave-one-group-out'); b.set_xlabel('Removed feature group'); b.legend()
    f.suptitle('Linguistic feature contribution | Development set',fontsize=11)
    return f


def robustness(d):
    f,axes=fig(2,(7.3,3.3))
    for ax,c,label in zip(axes,['dt','lr'],['Decision tree','Logistic regression']):
        s=d[c+'_dev']; x=np.arange(len(BUDGETS))
        rand=[s.loc[(s.method=='GROUP_FREQ_RANDOM')&(s.k==k),'f1'].to_numpy() for k in BUDGETS]
        ax.boxplot(rand,positions=x,widths=.34,patch_artist=True,showfliers=False,boxprops={'facecolor':'#DDDDDD','edgecolor':'#777777'},medianprops={'color':'#444444'})
        for i,v in enumerate(rand):
            ax.scatter(i+np.linspace(-.11,.11,len(v)),np.sort(v),s=9,color='#777777',alpha=.65,zorder=3,label='20 matched random subsets' if i==0 else None)
        for m,marker,offset in [('IG','o',-.23),('FREQUENCY','s',.23)]:
            y=s[s.method==m].set_index('k').reindex(BUDGETS).f1
            ax.plot(x+offset,y,marker=marker,color=COLORS[m],label=LABELS[m],lw=1.2,zorder=4)
        ax.axhline(s.loc[s.method=='FULL','f1'].item(),ls='--',color=COLORS['FULL'],label='Full C4')
        ax.set_xticks(x,BUDGETS); ax.set_xlabel('Selected encoded features'); score(ax,bottom=.40,top=.80); ax.set_title(label)
    axes[0].legend(loc='upper left',fontsize=7); f.suptitle('Selection robustness | Development set',fontsize=11)
    return f


def test_compression(d):
    f,axes=fig(2,(7.3,3.3))
    s=d['cross']; x=np.arange(len(BUDGETS)); w=.34
    for ax,c,label in zip(axes,['dt','lr'],['Decision tree','Logistic regression']):
        for i,m in enumerate(['IG','FREQUENCY']):
            y=s[s.method==m].set_index('k').reindex(BUDGETS)[c+'_f1']
            annotate(ax,ax.bar(x+(i-.5)*w,y,w,color=COLORS[m],label=LABELS[m]))
        ax.axhline(s.loc[s.method=='FULL',c+'_f1'].item(),ls='--',color=COLORS['FULL'],label='Full C4')
        ax.set_xticks(x,[f'{k:,}\n({k/d["total"]:.1%})' for k in BUDGETS]); ax.set_xlabel('Selected features (% of C4)'); score(ax,top=.8); ax.set_title(label)
    axes[0].legend(loc='upper left',fontsize=7); f.suptitle('Feature compression | Official test set',fontsize=11)
    return f


def draw_ci(ax,x,y,lo,hi,color,marker,label=None):
    ax.errorbar(x,y,yerr=[np.maximum(0,y-lo),np.maximum(0,hi-y)],fmt=marker,color=color,capsize=3,lw=1.2,label=label)


def contrasts(d):
    f,axes=fig(2,(7.3,3.2)); a,b=axes; x=np.arange(3)
    for i,(c,name,col,marker) in enumerate([('dt','DT',DT,'o'),('lr','LR',LR,'s')]):
        t=d[c+'_test_boot']; t=t[t.model_a.str.contains('IG_k')&t.model_b.str.contains('FREQUENCY_k')].copy()
        t['k']=t.model_a.str.extract(r'_k(\d+)').astype(int); t=t.set_index('k').reindex(BUDGETS)
        draw_ci(a,x+(i-.5)*.24,100*t.delta_f1_a_minus_b.to_numpy(),100*t.bootstrap_ci95_low.to_numpy(),100*t.bootstrap_ci95_high.to_numpy(),col,marker,name)
    t=d['cross_boot']; t=t[t.comparison.str.startswith('(LR IG')].copy(); t['k']=t.key.str.extract(r'(\d+)').astype(int); t=t.set_index('k').reindex(BUDGETS)
    draw_ci(b,x,100*t.delta_f1.to_numpy(),100*t.ci95_low.to_numpy(),100*t.ci95_high.to_numpy(),'#444444','D')
    for ax,title in zip(axes,['(a) IG minus frequency','(b) Difference of differences (LR − DT)']):
        delta_axis(ax); ax.set_xticks(x,BUDGETS); ax.set_xlabel('Selected encoded features'); ax.set_title(title); ax.set_ylim(-2,3.2)
    a.legend(); f.suptitle('Selection advantage | Test, unadjusted 95% paired bootstrap CIs',fontsize=10)
    return f


def tuning(d,key):
    f,axes=fig(2,(7.3,3.1))
    for ax,weight in zip(axes,['none','balanced']):
        s=d[key].query('class_weight == @weight')
        for cond,col in zip(['C1','C2','C3','C4'],GROUP_COLORS):
            t=s[s.condition==cond].sort_values('requested_depth'); ax.plot(t.requested_depth,t.f1,'o-',label=cond,color=col)
        ax.set_xticks(sorted(s.requested_depth.unique())); ax.set_xlabel('Requested maximum depth'); score(ax,top=.8); ax.set_title('Class weight: '+weight)
    axes[0].legend(); f.suptitle(('Pilot subset' if key=='pilot' else 'Full training corpus')+' | Development tuning',fontsize=11)
    return f


def selection_sweep(d,key):
    f,axes=fig(2,(7.3,3.1)); s=d[key]
    for ax,depth in zip(axes,sorted(s.depth_requested.unique())):
        z=s[s.depth_requested==depth];
        for m in z.method.unique():
            t=z[z.method==m].groupby('selected_features').f1.agg(['mean','min','max']).sort_index(); xx=t.index.to_numpy(dtype=float)
            if m=='FULL':
                ax.axhline(t['mean'].iloc[0],ls='--',color=COLORS[m],label=LABELS[m]); continue
            ax.plot(xx,t['mean'].to_numpy(),'o-',ms=3,color=COLORS[m],label=LABELS[m]);
            if 'RANDOM' in m: ax.fill_between(xx,t['min'].to_numpy(),t['max'].to_numpy(),color=COLORS[m],alpha=.14)
        ax.set_xscale('log'); ax.set_xlabel('Encoded features (log scale)'); score(ax,bottom=0,top=.65); ax.set_title(f'Depth {depth}')
    axes[0].legend(fontsize=7); f.suptitle('Development feature selection | '+('Initial sweep' if key=='sweep' else 'Matched controls')+' (bands: min–max of 3 runs)',fontsize=10)
    return f


def feature_composition(d):
    f,(a,b)=fig(2,(7.3,3.25)); r=d['ranking']; comp=d['composition'];
    counts=pd.DataFrame([json.loads(s) for s in comp.group_counts],index=comp.top_k).reindex(columns=GROUPS,fill_value=0)
    counts.loc[d['total']]=r.group.value_counts().reindex(GROUPS).fillna(0)
    share=counts.div(counts.sum(axis=1),axis=0); bottom=np.zeros(len(share)); x=np.arange(len(share))
    for g,col in zip(GROUPS,GROUP_COLORS):
        a.bar(x,share[g],bottom=bottom,color=col,label=g); bottom+=share[g].to_numpy()
    a.set_xticks(x,[str(k) if k!=d['total'] else 'Full' for k in share.index]); a.set_xlabel('IG feature budget'); score(a,'Share of encoded columns',top=1); a.legend(ncol=2,loc='upper left',bbox_to_anchor=(0,1.05)); a.set_title('(a) Feature composition',pad=27)
    for g,col in zip(GROUPS,GROUP_COLORS):
        t=r[r.group==g]; b.scatter(t.train_frequency,t.information_gain_bits,s=7,alpha=.45,color=col,label=g,rasterized=True)
    b.set_xscale('log'); b.set_xlabel('Training activation count (log scale)'); b.set_ylabel('Information gain (bits)'); b.set_title('(b) IG versus frequency'); b.grid(alpha=.15)
    f.suptitle('Training-only feature ranking',fontsize=11); return f


def regularization(d):
    f,(a,)=fig(1,(4.1,3.1)); t=d['lr_regularization'].sort_values('C'); a.plot(t.C,t.f1,'o-',color=LR); a.axvline(d['C'],ls='--',color='.45',label=f'Frozen C = {d["C"]:g}'); a.set_xscale('log'); a.set_xticks(t.C,[f'{v:g}' for v in t.C]); a.set_xlabel('Inverse regularization strength C'); score(a,bottom=.5,top=.85); a.legend(); a.set_title('Logistic regression tuning | Development'); return f


def entity_reference(d):
    f,(a,b)=fig(2,(7.3,3.4)); vals=[]
    for c,name,col in [('dt','DT',DT),('lr','LR',LR)]:
        t=d[c+'_test']; model=t.loc[t.method=='FULL','model'].item(); vals.append((name,col,d[c+'_test_entity'].query('model == @model'),t[t.method=='FULL'].iloc[0]))
    vals.append(('BERT (external)','#777777',d['bert_entity'],d['bert'].iloc[0])); x=np.arange(4); w=.25
    for i,(name,col,t,overall) in enumerate(vals):
        a.bar(x+(i-1)*w,t.set_index('entity_type').reindex(['PER','LOC','ORG','MISC']).f1,w,color=col,label=name)
        b.bar(np.arange(3)+(i-1)*w,[overall.precision,overall.recall,overall.f1],w,color=col,label=name)
    a.set_xticks(x,['PER','LOC','ORG','MISC']); b.set_xticks(np.arange(3),['Precision','Recall','F1']);
    for ax,title in [(a,'(a) Entity type'),(b,'(b) Overall')]: score(ax,top=1.05); ax.set_title(title)
    a.legend(fontsize=7); b.set_ylabel('Score (%)'); f.suptitle('Official test set | BERT is an external, resource-unmatched reference',fontsize=10); return f


def diagnostics(d):
    f,axes=fig(2,(7.3,3.2)); x=np.arange(7); w=.35
    order=[('FULL',d['total'])]+[(m,k) for k in BUDGETS for m in ['IG','FREQUENCY']]
    for ax,metric,title in zip(axes,['invalid_I_rate','f1'],['(a) Invalid I-tag rate before repair','(b) Development → test F1 change']):
        for i,(c,col) in enumerate([('dt',DT),('lr',LR)]):
            test=d[c+'_test'].set_index(['method','selected_features']).reindex(order)
            y=test[metric].to_numpy()*100
            if metric=='f1':
                dev=d[c+'_dev']; dev=dev[dev.method.isin(['IG','FREQUENCY','FULL'])].set_index(['method','k']).reindex(order); y-=dev.f1.to_numpy()*100
            ax.bar(x+(i-.5)*w,y,w,color=col,label=c.upper())
        ax.set_xticks(x,['Full']+[f'{"IG" if m=="IG" else "Freq"}\n{k}' for m,k in order[1:]],fontsize=7); ax.set_title(title); ax.legend()
        if metric=='f1': delta_axis(ax)
        else: ax.set_ylabel('Invalid / predicted I-tags (%)'); ax.set_ylim(0,65); ax.grid(axis='y',alpha=.2)
    f.suptitle('Diagnostic results',fontsize=11); return f


def additional_bootstrap(d):
    f,axes=fig(2,(7.3,3.3));
    for ax,c in zip(axes,['dt','lr']):
        t=d[c+'_test_boot']; t=t[t.model_b.str.contains('FULL')].reset_index(drop=True); yy=np.arange(len(t));
        for i,row in t.iterrows():
            ax.hlines(i,100*row.bootstrap_ci95_low,100*row.bootstrap_ci95_high,color=DT if c=='dt' else LR); ax.plot(100*row.delta_f1_a_minus_b,i,'o',color=DT if c=='dt' else LR)
        ax.set_yticks(yy,['IG 500 − Full','Frequency 250 − Full']); ax.invert_yaxis(); delta_axis(ax,True); ax.set_title(c.upper())
    f.suptitle('Compression contrasts | Test, unadjusted 95% paired bootstrap CIs',fontsize=10); return f


def tables(d):
    rows=[]
    for c in ['dt','lr']:
        a=d[c+'_test'].copy(); a['classifier']=c.upper(); rows.append(a)
    b=d['bert'].assign(classifier='BERT (external)'); t=pd.concat(rows+[b],ignore_index=True)
    cols=['classifier','model','method','selected_features','precision','recall','f1','invalid_I_rate']; t=t[cols]
    for k in ['precision','recall','f1','invalid_I_rate']: t[k]=100*t[k]
    t['feature_percent']=100*t.selected_features/d['total']; t['method']=t.method.map(lambda m: LABELS.get(m,m))
    t=t.sort_values(['classifier','selected_features','method'],ascending=[True,False,True]);
    entity=[]
    for c in ['dt','lr','bert']:
        a=d[c+'_test_entity' if c!='bert' else 'bert_entity'].copy().assign(classifier=c.upper()); entity.append(a)
    return {'table01_test_models_percent':t,'table02_entity_type_scores':pd.concat(entity,ignore_index=True),
            'table03_cross_classifier_bootstrap':d['cross_boot'], 'table04_dt_test_bootstrap':d['dt_test_boot'],
            'table05_lr_test_bootstrap':d['lr_test_boot'], 'table06_feature_group_counts':d['ranking'].groupby('group').size().rename('encoded_features').reset_index()}


FIGURES = [
    ('main','fig01_feature_contribution',cumulative_ablation,'Dev; cumulative and drop-one-group comparisons at frozen DT depth and LR C.'),
    ('main','fig02_selection_robustness',robustness,'Dev; 20 group + frequency-matched random subsets. Boxplots are subset distributions, not confidence intervals.'),
    ('main','fig03_test_compression',test_compression,'Official test; matching encoded feature subsets across DT and LR.'),
    ('main','fig04_test_selection_contrasts',contrasts,'Official test; 1,000 sentence-paired bootstrap replicates, unadjusted 95% percentile intervals. LR extension is retrospective.'),
    ('supplement','figS01_pilot_tuning',lambda d:tuning(d,'pilot'),'Pilot subset only; not directly comparable to full-corpus dev.'),
    ('supplement','figS02_dt_tuning',lambda d:tuning(d,'baseline'),'Full-corpus development depth and class weighting.'),
    ('supplement','figS03_initial_selection_sweep',lambda d:selection_sweep(d,'sweep'),'Dev; random bands show min–max across three subsets.'),
    ('supplement','figS04_matched_controls',lambda d:selection_sweep(d,'controls'),'Dev; three random subsets per condition; separate from 20-repeat robustness.'),
    ('supplement','figS05_feature_composition',feature_composition,'Train-only; composition of selected columns, not feature importance or activation share.'),
    ('supplement','figS06_lr_regularization',regularization,'Dev; frozen inverse regularization strength.'),
    ('supplement','figS07_entity_reference',entity_reference,'Official test; external CoNLL-fine-tuned BERT is not a resource-matched baseline.'),
    ('supplement','figS08_diagnostics',diagnostics,'Invalid I-tag rate before repair; development-to-test difference is descriptive.'),
    ('supplement','figS09_compression_contrasts',additional_bootstrap,'Official test; unadjusted paired bootstrap intervals, not equivalence tests.'),
]


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--results',type=Path,default=ROOT/'results'); p.add_argument('--output',type=Path,default=ROOT/'figures'); p.add_argument('--formats',nargs='+',choices=['png','pdf','svg'],default=['png','pdf','svg']); p.add_argument('--only',choices=['all','main','supplement'],default='all'); p.add_argument('--validate-only',action='store_true',help='Check source schemas, subset matching and figure code without writing files.'); args=p.parse_args()
    r=Results(args.results)
    try: d=load(r); validate(d)
    finally: r.close()
    selected=[v for v in FIGURES if args.only=='all' or v[0]==args.only]
    manifest=[]
    for section,name,fn,note in selected:
        f=fn(d)
        try:
            if not args.validate_only:
                path=args.output/section; path.mkdir(parents=True,exist_ok=True)
                for fmt in args.formats: f.savefig(path/f'{name}.{fmt}',bbox_inches='tight',facecolor='white')
            print(('Validated ' if args.validate_only else 'Saved ')+name)
        finally: plt.close(f)
        manifest.append({'section':section,'figure':name,'interpretation_note':note})
    ts=tables(d)
    if not args.validate_only:
        out=args.output/'tables'; out.mkdir(parents=True,exist_ok=True)
        for name,t in ts.items(): t.to_csv(out/f'{name}.csv',index=False,float_format='%.6f')
        # Separate manifest per selection mode so partial reruns do not erase full manifest.
        pd.DataFrame(manifest).to_csv(args.output/f'figure_manifest_{args.only}.csv',index=False)
        (args.output/'README.md').write_text('# NER results visualization\n\n'
            'Figures use strict entity-level micro-F1 after BIO repair unless noted. Percent scores and percentage-point differences are distinct.\n\n'
            'Development comparisons are exploratory. Official test results come from frozen reruns; earlier DT test exposure remains, and LR is a retrospective extension. Bootstrap intervals are unadjusted, not confirmatory. No equivalence margin was tested. BERT is an external, resource-unmatched reference.\n\n'
            'Table 01 scores use percentages; Table 02 and bootstrap tables retain source proportions (0–1) or differences in proportions. Error-example CSVs are sampled examples and are not used to estimate error prevalence.\n',encoding='utf-8')
    print(f'{len(selected)} figures and {len(ts)} tables '+('validated; no files written.' if args.validate_only else f'ready under {args.output}'))

if __name__=='__main__': main()
