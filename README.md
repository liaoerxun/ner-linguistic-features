# NER — Linguistic Feature Contribution and Selection

## 1. Installation

This project uses Python 3.13 and `uv` for dependency management.

### Install uv

macOS / Linux:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Windows:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

### Set up the environment

From the repository root, run:

```bash
uv sync --locked
```

This installs the dependencies specified in `pyproject.toml`
and `uv.lock`.




## 2. Running the Experiments

All commands must be executed from the repository root.

### Phase 1 — Development Experiments

The following experiments use the training and development
sets for feature analysis and model configuration.

#### Step 01: Pilot experiment

```bash
uv run --locked python scripts/step01_pilot.py
```

#### Step 02: Decision tree baseline

Evaluate the cumulative linguistic feature configurations
(C1–C4) and decision tree settings.

```bash
uv run --locked python scripts/step02_dt_baseline.py
```

#### Step 03: Feature selection

Evaluate information-gain-based feature selection across
different feature budgets.

```bash
uv run --locked python scripts/step03_feature_selection.py
```

#### Step 04: Ablation and selection controls

Conduct leave-one-group-out ablation experiments and
additional feature-selection comparisons.

```bash
uv run --locked python scripts/step04_ablation_controls.py
```

#### Step 05: Robustness analysis

Compare information gain, frequency-based selection and
group-and-frequency-matched random subsets.

```bash
uv run --locked python scripts/step05_robustness.py
```

### Phase 2 — Configuration Freeze

Both classical classifiers must be configured and frozen
before proceeding to the final test evaluation.

#### Step 06: Freeze the decision tree protocol

```bash
uv run --locked python scripts/step06_dt_heldout.py freeze
```

This records the selected configurations, feature subsets,
experimental settings and provenance information.

#### Step 07: Logistic regression development experiments

```bash
uv run --locked python scripts/step07_logistic_regression.py dev
```

This performs regularisation selection, cumulative feature
analysis, ablation and feature-selection experiments using
logistic regression.

The development stage also produces the frozen LR protocol
for subsequent test evaluation.

### Phase 3 — Test Evaluation

Proceed only after both DT and LR protocols have been frozen.

#### Step 06: Decision tree evaluation

```bash
uv run --locked python scripts/step06_dt_heldout.py evaluate
```

#### Step 07: Logistic regression evaluation

```bash
uv run --locked python scripts/step07_logistic_regression.py evaluate
```

Both classifiers are evaluated using the original
training and test partitions, without combining the
training and development sets.

#### Step 08: BERT external reference

```bash
uv run --locked python scripts/step08_bert_reference.py
```

The pretrained `dslim/bert-base-NER` checkpoint is evaluated
without additional fine-tuning.

Internet access is required when downloading the model
and tokenizer for the first time.



#### Step 09: Freeze the complete experiment

```bash
uv run --locked python scripts/step09_freeze_experiment.py
```

This records the final experiment inventory, including
SHA-256 hashes of source files, datasets, environment
files and experimental outputs.



To inspect the available command-line arguments, use:

```bash
uv run --locked python scripts/step06_dt_heldout.py --help
uv run --locked python scripts/step06_dt_heldout.py freeze --help
uv run --locked python scripts/step06_dt_heldout.py evaluate --help

uv run --locked python scripts/step07_logistic_regression.py --help
uv run --locked python scripts/step07_logistic_regression.py dev --help
uv run --locked python scripts/step07_logistic_regression.py evaluate --help
```

The final experiments constitute a retrospective rerun.
The test set was accessed during earlier DT experiments.
Freezing the final configurations ensures reproducibility
but does not establish an independently held-out evaluation.


#### Step 10: Visualization
```bash
uv run --locked python scripts/step10_visualize_results.py
```
