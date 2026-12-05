# NER — canonical step pipeline

All active Python scripts are stored in `scripts/`; data and results remain at the repository root. This package reorganizes the supplied scripts without changing the feature definitions, model settings, selection methods, random seeds, or BIO metric. It is intended for a **fresh local rerun** in the existing NER repository. The archive is historical, not executable as part of this pipeline.

## 1. File and output mapping

| Step | Active script | Original source | Default output directory |
|---|---|---|---|
| 01 | `step01_pilot.py` | `ner_ig_pilot_v2(2).py` | `results/step01_pilot/` |
| 02 | `step02_dt_baseline.py` | `ner_ig_full_baseline_v3.py` | `results/step02_dt_baseline/` |
| 03 | `step03_feature_selection.py` | `ner_ig_feature_selection_v4(1).py` | `results/step03_feature_selection/` |
| 04 | `step04_ablation_controls.py` | `ner_ig_stage3_ablation_controls_v5.py` | `results/step04_ablation_controls/` |
| 05 | `step05_robustness.py` | `ner_ig_stage4_robustness_v6.py` | `results/step05_robustness/` |
| 06 | `step06_dt_heldout.py` | `ner_ig_stage5_heldout_v7.py` | `results/step06_dt_heldout/` |
| 07 | `step07_logistic_regression.py` | `ner_lr_stage7_v9.py` | `results/step07_logistic_regression/` |
| 08 | `step08_bert_reference.py` | `ner_bert_reference_v8_fixed.py` | `results/step08_bert_reference/` |
| 09 | `step09_freeze_experiment.py` | New integrity inventory | `results/step09_freeze_experiment/` |

The first pilot and the pre-fix BERT script are preserved byte-for-byte in `archive/` under legacy names. Do not run them. The canonical pilot uses the v2 repair/weighting audit, not the strict seqeval evaluator used from step02 onward. The canonical BERT uses the fixed special-token handling for tokenizer compatibility.

All active imports, source-file hash references, and default output folders now point to the step names. Protocol version identifiers are updated. Internal aliases such as `v3`, JSON keys such as `stage4_config_sha256`, the `--stage4`/`--stage5-*` CLI options, and individual filenames such as `model_results.csv` remain unchanged where necessary for compatibility. They refer to the same functions/artifacts as before; in the new numbering old Stage 4 is step05 and old Stage 5 is step06. The folder name is the step namespace. Steps01–05 now refuse to overwrite existing output directories. Step06 records the start of the current test evaluation and explicitly records prior test exposure. The existing LR and BERT output guards remain.

## 2. Install into your repository

1. Extract the ZIP, then copy `scripts/`, `run_steps.sh`, `README_NER_STEPS.md` and optionally `archive/` into the **root** of your existing NER repository (alongside `data/`, `pyproject.toml` and `uv.lock`). Keep all nine active Python files together inside `scripts/`. Run all commands from the repository root, not from inside `scripts/`.
2. Retain the old scripts and old `results/` outputs separately (e.g. on an old branch or in an archive); do not rename the previous result directories to the new names. Their manifests contain the old source names and hashes and cannot be reused for this rerun. No deletion is required. Do not overwrite pre-existing `archive/` contents with the same names without checking them.
3. Keep the existing `data/eng.train`, `data/eng.testa`, `data/eng.testb` unchanged. The package does not include any CoNLL data or experimental outputs.
4. Use your existing locked environment. From the repository root, run `uv sync --locked` and check that all required packages are available. Dependencies: numpy, scipy, scikit-learn, seqeval, threadpoolctl, torch, transformers (plus tokenizer dependencies). If a dependency is missing, add it and finalize the lockfile **before** the full rerun. Do not upgrade the environment halfway through the pipeline. If this repository does not yet have a lockfile, establish it before using `--locked`.

```bash
uv sync --locked
uv run --locked python -c "import numpy, scipy, sklearn, seqeval, threadpoolctl, torch, transformers; print('Dependencies OK')"
```

## 3. Run all development experiments and freeze both model configurations

```bash
uv run --locked python scripts/step07_logistic_regression.py smoke
uv run --locked python scripts/step01_pilot.py
uv run --locked python scripts/step02_dt_baseline.py
uv run --locked python scripts/step03_feature_selection.py
uv run --locked python scripts/step04_ablation_controls.py
uv run --locked python scripts/step05_robustness.py
uv run --locked python scripts/step06_dt_heldout.py freeze
uv run --locked python scripts/step07_logistic_regression.py dev
```

Or, from the repository root: `bash run_steps.sh dev` (runs exactly the commands above). This is only for a fresh run; if interrupted, resume manually at the first incomplete step after investigating the failure. Preserve partial outputs and move the failed step's directory to a separate diagnostic location before retrying; do not overwrite completed steps.

Expected row counts with the default settings: step01 24 pilot rows; step02 24 full-data baseline rows; step03 66 selection rows; step04 10 ablation and 64 control rows; step05 67 robustness rows; step07 4 regularization rows, 4 cumulative rows, 5 ablation rows, and 67 main selection rows (77 unique dev LR fits). Step07 must verify all 67 feature-subset SHA-256 values against step05 before fitting LR models.

Check the dev results and both manifests before proceeding:

- `results/step06_dt_heldout/frozen_protocol.json`
- `results/step07_logistic_regression/dev/frozen_protocol.json`

The LR dev command selects C on the full C4 development set and fixes it for the rest of the LR experiments. It writes its freeze manifest automatically. Neither command needs the test file. Do not change any code or the software environment after these freezes; the source hashes intentionally enforce this.

## 4. Evaluate the locked models (only after the previous phase)

```bash
uv run --locked python scripts/step06_dt_heldout.py evaluate
uv run --locked python scripts/step07_logistic_regression.py evaluate
uv run --locked python scripts/step08_bert_reference.py
```

Or `bash run_steps.sh test` (checks both manifests exist before executing the evaluation commands). This rerun deliberately freezes **both** DT and LR configurations before the current DT evaluation. Step06 evaluates seven DT models. Step07 evaluates seven LR models and verifies stored DT predictions; it does not retrain the trees. Step08 evaluates the external fixed BERT checkpoint with the same data/metric, but not equal training resources. The BERT script records its resolved checkpoint revision; this package does not pin the original checkpoint revision because no previous BERT provenance was provided. If you have it, compare revisions before interpreting reproducibility.

The historical DT test was already accessed during earlier work. Re-running from scratch does **not** make this a new untouched test set or convert the design into a preregistered study. Describe the LR extension and rerun as retrospective. Do not tune on test outcomes.

## 5. Final inventory and Git freeze

After checking outputs:

```bash
uv run --locked python scripts/step09_freeze_experiment.py
```

Or `bash run_steps.sh freeze`.

Step09 does not train anything. It checks expected result table sizes, cross-stage data/source/provenance hashes and the current freeze/evaluation order. It records SHA-256 of all active scripts, data files, canonical output files, available environment files, package versions, chosen C and BERT revision in `results/step09_freeze_experiment/frozen_experiment.json`. It refuses to overwrite an existing manifest. The inventory cannot verify that code without an earlier source hash was unchanged before this final inventory, nor does it independently validate scientific conclusions. It records the current files for reproducibility.

Review your Git status and `.gitignore` before committing. CoNLL files and JSONL predictions can contain original corpus text: do not automatically add or publish those. Retain all permitted artifacts locally/securely even if they are excluded from Git. Example (adapt the explicit file list to your repository):

```bash
git status --short
git add scripts/step0[1-9]_*.py run_steps.sh README_NER_STEPS.md
# If permitted, stage the experiment manifest and the updated environment files.
git add pyproject.toml uv.lock
# If results/ is ignored, keep the manifest securely or explicitly stage only it if permitted.
git diff --cached --stat
git commit -m "freeze: finalize NER DT and LR experiments"
git tag -a ner-experiment-v1.0 -m "Frozen NER experiment pipeline and results"
```

Do not use `git add .` unless you have checked all staged files. Git tags do not automatically preserve untracked/ignored outputs; keep an independent secure backup of data and result files matching the final manifest.

## 6. Validation and limitations

All active scripts were syntax-compiled and the runner checked with `bash -n`. The actual repository, locked environment, CoNLL data and prior results are not present in the generation environment. Real `seqeval` and `transformers` are not installed there; full real-data execution and BERT inference have not been verified. See the accompanying validation report for the checks actually performed. No real experiments have been run and no actual repo has been changed by creating this package.
