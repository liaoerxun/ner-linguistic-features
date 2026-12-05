#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
case "${1:-}" in
  dev)
    uv run --locked python scripts/step07_logistic_regression.py smoke
    uv run --locked python scripts/step01_pilot.py
    uv run --locked python scripts/step02_dt_baseline.py
    uv run --locked python scripts/step03_feature_selection.py
    uv run --locked python scripts/step04_ablation_controls.py
    uv run --locked python scripts/step05_robustness.py
    uv run --locked python scripts/step06_dt_heldout.py freeze
    uv run --locked python scripts/step07_logistic_regression.py dev
    echo 'Both configurations are frozen for this rerun. Review dev outputs before running test.'
    ;;
  test)
    test -f results/step06_dt_heldout/frozen_protocol.json
    test -f results/step07_logistic_regression/dev/frozen_protocol.json
    uv run --locked python scripts/step06_dt_heldout.py evaluate
    uv run --locked python scripts/step07_logistic_regression.py evaluate
    uv run --locked python scripts/step08_bert_reference.py
    ;;
  freeze)
    uv run --locked python scripts/step09_freeze_experiment.py
    ;;
  *) echo "Usage: bash run_steps.sh {dev|test|freeze}" >&2; exit 2 ;;
esac
