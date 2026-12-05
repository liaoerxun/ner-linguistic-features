#!/usr/bin/env python3
"""Inventory and verify completed step01–step08 artifacts, then write a freeze manifest.

This does not train models, tune parameters, or delete files. Run after completing
all experiments, from the repository root. The manifest contains hashes, not data.
"""
from __future__ import annotations

import csv
import hashlib
import importlib.metadata as md
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

STEPS = (
    'step01_pilot', 'step02_dt_baseline', 'step03_feature_selection',
    'step04_ablation_controls', 'step05_robustness', 'step06_dt_heldout',
    'step07_logistic_regression', 'step08_bert_reference',
)
SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
ROOT = Path('results')
OUT = ROOT / 'step09_freeze_experiment' / 'frozen_experiment.json'
EXPECTED_ROWS = {
    'step01_pilot/summary.csv': 24,
    'step02_dt_baseline/summary.csv': 24,
    'step03_feature_selection/summary.csv': 66,
    'step04_ablation_controls/ablation_summary.csv': 10,
    'step04_ablation_controls/selection_controls.csv': 64,
    'step05_robustness/model_results.csv': 67,
    'step05_robustness/robustness_summary.csv': 3,
    'step06_dt_heldout/test/test_model_results.csv': 7,
    'step06_dt_heldout/test/test_entity_type_scores.csv': 28,
    'step06_dt_heldout/test/test_paired_bootstrap.csv': 5,
    'step07_logistic_regression/dev/regularization_selection.csv': 4,
    'step07_logistic_regression/dev/cumulative_summary.csv': 4,
    'step07_logistic_regression/dev/ablation_summary.csv': 5,
    'step07_logistic_regression/dev/model_results.csv': 67,
    'step07_logistic_regression/dev/robustness_summary.csv': 3,
    'step07_logistic_regression/test/test_model_results.csv': 7,
    'step07_logistic_regression/test/test_entity_type_scores.csv': 28,
    'step07_logistic_regression/test/test_paired_bootstrap.csv': 5,
    'step07_logistic_regression/test/cross_classifier_test.csv': 7,
    'step07_logistic_regression/test/cross_classifier_bootstrap.csv': 10,
    'step08_bert_reference/bert_test_results.csv': 1,
    'step08_bert_reference/bert_entity_type_scores.csv': 4,
    'step08_bert_reference/reference_comparison.csv': 8,
}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def load(relative):
    return json.loads((ROOT / relative).read_text(encoding='utf-8'))


def match(path, digest, label):
    require(sha(path) == digest, f'{label}: hash mismatch for {path}')


def main():
    require(Path.cwd().resolve() == REPO_ROOT, 'Run from repository root: python scripts/step09_freeze_experiment.py')
    require(not OUT.exists(), f'Freeze already exists: {OUT}')
    require(all((SCRIPT_DIR / (step + '.py')).is_file() for step in STEPS), 'Run from repository root with all eight scripts')
    require(all((ROOT / step).is_dir() for step in STEPS), 'Missing step output directory')
    for relative, expected in EXPECTED_ROWS.items():
        with (ROOT / relative).open(newline='', encoding='utf-8') as f:
            actual = sum(1 for _ in csv.DictReader(f))
        require(actual == expected, f'{relative}: expected {expected} data rows, found {actual}')
    dt_dir = ROOT / STEPS[5]
    lr_dir = ROOT / STEPS[6]
    bert_dir = ROOT / STEPS[7]
    dt_m = load(f'{STEPS[5]}/frozen_protocol.json')
    dt_p = load(f'{STEPS[5]}/test/evaluation_provenance.json')
    lr_m = load(f'{STEPS[6]}/dev/frozen_protocol.json')
    lr_p = load(f'{STEPS[6]}/test/evaluation_provenance.json')
    bert_p = load(f'{STEPS[7]}/bert_provenance.json')
    require(dt_m['test_data_accessed'] is False and lr_m['test_data_accessed_by_stage7_dev'] is False,
            'Expected frozen train/dev-only manifests')
    require(dt_p['one_time_evaluation'] is True and dt_p['test_used_for_selection'] is False and lr_p['one_time_evaluation'] is True,
            'Missing expected evaluation provenance')
    # Check chronology of this rerun, not of the historical experiments.
    parse = datetime.fromisoformat
    require(max(parse(dt_m['frozen_utc']), parse(lr_m['frozen_utc'])) < parse(dt_p['evaluation_started_utc']),
            'Both DT and LR manifests must predate the current DT evaluation')
    require(parse(dt_p['evaluated_utc']) < parse(lr_p['evaluated_utc']) < parse(bert_p['evaluated_utc']),
            'Unexpected evaluation order: expected DT, LR, then BERT')
    train, dev, test = map(Path, ('data/eng.train', 'data/eng.testa', 'data/eng.testb'))
    for m in (dt_m, lr_m):
        match(train, m['train_sha256'], 'train'); match(dev, m['dev_sha256'], 'dev')
        for filename, digest in m['source_sha256'].items():
            match(SCRIPT_DIR / filename, digest, 'frozen source')
    for p in (dt_p, lr_p, bert_p):
        match(test, p['test_sha256'], 'test')
    for m in (dt_m, lr_m):
        match(ROOT / STEPS[4] / 'run_config.json', m['stage4_config_sha256'], 'robustness config')
        match(ROOT / STEPS[4] / 'model_results.csv', m['stage4_results_sha256'], 'robustness results')
    for name, digest in lr_m['dev_output_sha256'].items():
        match(lr_dir / 'dev' / name, digest, 'LR development output')
    match(dt_dir / 'frozen_protocol.json', dt_p['freeze_manifest_sha256'], 'DT manifest')
    match(dt_dir / 'frozen_protocol.json', lr_p['dt_manifest_sha256'], 'DT manifest used by LR')
    match(lr_dir / 'dev/frozen_protocol.json', lr_p['lr_manifest_sha256'], 'LR manifest')
    match(dt_dir / 'test/evaluation_provenance.json', lr_p['dt_provenance_sha256'], 'DT provenance used by LR')
    match(dt_dir / 'test/test_model_results.csv', lr_p['dt_results_sha256'], 'DT results used by LR')
    match(dt_dir / 'test/test_prediction_sequences.jsonl', lr_p['dt_predictions_sha256'], 'DT predictions used by LR')
    match(dt_dir / 'test/evaluation_provenance.json', bert_p['stage5_provenance_sha256'], 'DT provenance used by BERT')
    match(dt_dir / 'test/test_model_results.csv', bert_p['stage5_results_sha256'], 'DT results used by BERT')
    # Include all outputs under canonical directories (not earlier results or archive).
    outputs = {str(p): sha(p) for step in STEPS for p in sorted((ROOT / step).rglob('*')) if p.is_file()}
    files = [Path('scripts') / (s + '.py') for s in STEPS] + [Path('scripts') / Path(__file__).name]
    files += [Path(name) for name in ('pyproject.toml', 'uv.lock', '.python-version', 'README_NER_STEPS.md', 'run_steps.sh') if Path(name).is_file()]
    packages = ('numpy', 'scipy', 'scikit-learn', 'seqeval', 'threadpoolctl', 'torch', 'transformers', 'tokenizers')
    manifest = {
        'protocol': 'ner-step-pipeline-v1',
        'frozen_utc': datetime.now(timezone.utc).isoformat(),
        'historical_test_exposure': True,
        'note': 'Retrospective rerun. Both current DT and LR configurations were frozen before the current DT evaluation; earlier test exposure is not undone. This is an integrity inventory, not independent validation or preregistration.',
        'data_sha256': {str(p): sha(p) for p in (train, dev, test)},
        'source_and_environment_sha256': {str(p): sha(p) for p in files},
        'output_sha256': outputs,
        'python': sys.version,
        'platform': platform.platform(),
        'package_versions': {p: md.version(p) for p in packages},
        'bert_checkpoint': {k: bert_p.get(k) for k in ('model_id', 'model_revision_resolved', 'tokenizer_revision_resolved')},
        'selected_lr_C': lr_m['C'],
        'verified': {'expected_csv_row_counts': True, 'linked_provenance_hashes': True, 'current_freeze_order': True},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open('x', encoding='utf-8') as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
        f.write('\n')
    print(f'Frozen experiment inventory: {OUT} ({len(outputs)} output files)')
    print('No models retrained. Commit permitted files and tag the final experiment separately.')


if __name__ == '__main__':
    main()
