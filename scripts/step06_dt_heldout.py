#!/usr/bin/env python3
"""Step 06: frozen CoNLL-2003 held-out test evaluation.

Two-step, test-once protocol:
  1) freeze: validate Step 05 training/dev provenance and selection hashes;
     save a write-once manifest WITHOUT READING TEST.
  2) evaluate: verify frozen manifest and train-only feature rankings; then
     evaluate seven predeclared classifiers on official test ONCE.

Requires the unchanged v3, v4 and v6 Python scripts in this directory and
numpy, scipy, scikit-learn, seqeval. No BERT, no test-set tuning.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import sklearn
from sklearn.feature_extraction import DictVectorizer
from sklearn.tree import DecisionTreeClassifier

import step02_dt_baseline as v3
from step03_feature_selection import binary_information_gain
from step05_robustness import (
    ENTITY_TYPES, bootstrap_f1, collect_errors, per_sentence_counts, prf,
    save_csv,
)

PROTOCOL_VERSION = "step06-dt-heldout-renamed-v1"
KS = (250, 500, 1000)
DEPTH = 12
MIN_LEAF = 10
SEED = 42
BOOTSTRAP_N = 1000
BOOTSTRAP_SEED = 50000042
EXPECTED_FEATURES = 11179
EXPECTED_TRAIN_SENTENCES = 14041
EXPECTED_DEV_SENTENCES = 3250
MODEL_IDS = tuple([f"IG_k{k}_d12" for k in KS]
                  + [f"FREQUENCY_k{k}_d12" for k in KS]
                  + ["FULL_k11179_d12"])
COMPARISONS = (
    ("IG_k250_d12", "FREQUENCY_k250_d12"),
    ("IG_k500_d12", "FREQUENCY_k500_d12"),
    ("IG_k1000_d12", "FREQUENCY_k1000_d12"),
    ("IG_k500_d12", "FULL_k11179_d12"),
    ("FREQUENCY_k250_d12", "FULL_k11179_d12"),
)
SOURCE_FILES = (
    "step02_dt_baseline.py",
    "step03_feature_selection.py",
    "step04_ablation_controls.py",
    "step05_robustness.py",
    "step06_dt_heldout.py",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for piece in iter(lambda: f.read(1 << 20), b""):
            digest.update(piece)
    return digest.hexdigest()


def fail(message: str):
    raise RuntimeError(message)


def validate_stage4(config: dict, model_rows: list[dict], train: Path, dev: Path):
    """All provenance checks happen BEFORE official test is opened."""
    if train.resolve() == dev.resolve():
        fail("Train and dev paths must be different")
    expected = {
        "train_sentences": EXPECTED_TRAIN_SENTENCES,
        "dev_sentences": EXPECTED_DEV_SENTENCES,
        "encoded_features": EXPECTED_FEATURES,
        "k_budgets": list(KS),
        "depth": DEPTH,
        "min_samples_leaf": MIN_LEAF,
        "class_weight": "none",
        "criterion": "entropy",
        "seed": SEED,
        "no_test_data_accessed": True,
    }
    for key, value in expected.items():
        if config.get(key) != value:
            fail(f"Step 05 config mismatch for {key}: {config.get(key)!r} != {value!r}")
    if config.get("sklearn_version") != sklearn.__version__:
        fail("scikit-learn version differs from Step 05; reproducibility not guaranteed")
    if not config.get("pos_setting", "").startswith("dataset-supplied POS"):
        fail("Step 05 must use dataset-supplied POS setting")
    if config.get("dataset_sha256", {}).get("train") != sha256_file(train):
        fail("Training file hash differs from Step 05; refusing to freeze")
    if config.get("dataset_sha256", {}).get("dev") != sha256_file(dev):
        fail("Dev file hash differs from Step 05; refusing to freeze")
    known = {r["model"]: r for r in model_rows if r.get("model") in MODEL_IDS}
    if set(known) != set(MODEL_IDS):
        fail(f"Need exactly seven Step 05 deterministic model results; found {sorted(known)}")
    for model_id in MODEL_IDS:
        row = known[model_id]
        if row["method"] not in ("IG", "FREQUENCY", "FULL") or int(row["depth"]) != DEPTH:
            fail(f"Step 05 model settings mismatch: {model_id}")
        if row.get("repeat") not in ("", None):
            fail(f"Step 05 model should be deterministic: {model_id}")
    return known


def get_train_ranking(train_path: Path):
    """Fit v3 C4 DictVectorizer, compute v4 IG/frequency from TRAIN ONLY."""
    train = v3.read_conll(train_path)
    if len(train) != EXPECTED_TRAIN_SENTENCES:
        fail(f"Expected full 14,041-sentence train, got {len(train)}")
    rows, y = v3.vector_rows(train, "C4")
    vec = DictVectorizer(sparse=True)
    Xtr = vec.fit_transform(rows).tocsr()
    Xtr.eliminate_zeros()
    if Xtr.shape[1] != EXPECTED_FEATURES:
        fail(f"Expected 11,179 encoded features, got {Xtr.shape[1]}")
    if Xtr.nnz and not np.all(Xtr.data == 1):
        fail("Unexpected nonbinary encoded features")
    scores, frequencies = binary_information_gain(Xtr, y)
    order_ig = np.lexsort((np.arange(Xtr.shape[1]), -scores))
    order_frequency = np.lexsort((np.arange(Xtr.shape[1]), -frequencies))
    selected = {}
    for k in KS:
        selected[f"IG_k{k}_d12"] = np.sort(order_ig[:k]).astype(np.int64)
        selected[f"FREQUENCY_k{k}_d12"] = np.sort(order_frequency[:k]).astype(np.int64)
    selected["FULL_k11179_d12"] = np.arange(Xtr.shape[1], dtype=np.int64)
    return vec, Xtr, y, selected, len(train)


def selected_sha(arr):
    return hashlib.sha256(arr.tobytes()).hexdigest()


def freeze(args):
    target = args.manifest
    if target.exists():
        fail(f"Manifest already exists and will NOT be overwritten: {target}")
    if not args.train.is_file() or not args.dev.is_file():
        fail("Both original train and dev files are required to freeze")
    stage4_config = json.loads(args.stage4_config.read_text(encoding="utf-8"))
    with args.stage4_results.open(newline="", encoding="utf-8") as f:
        stage4_rows = list(csv.DictReader(f))
    known = validate_stage4(stage4_config, stage4_rows, args.train, args.dev)
    print("Validated original train/dev hashes and Step 05 protocol.", flush=True)
    _, _, _, subsets, _ = get_train_ranking(args.train)
    for model_id in MODEL_IDS:
        actual = selected_sha(subsets[model_id])
        if actual != known[model_id]["selected_sha256"]:
            fail(f"Feature subset changed since Step 05: {model_id}; refuse freeze")
    print("Recomputed seven train-only subsets; all match Step 05 SHA-256.", flush=True)
    src_dir = Path(__file__).resolve().parent
    hashes = {name: sha256_file(src_dir / name) for name in SOURCE_FILES}
    manifest = {
        "protocol_version": PROTOCOL_VERSION,
        "frozen_before_test": True,
        "freeze_scope": "This rerun only; earlier DT test exposure is not undone",
        "historical_test_exposure": True,
        "frozen_utc": datetime.now(timezone.utc).isoformat(),
        "research_question": "How much explicit linguistic information is sufficient for decision-tree NER, and how does IG compare to frequency selection?",
        "dataset": "CoNLL-2003 English; original official train and test split; do not refit on dev",
        "train_sha256": sha256_file(args.train),
        "dev_sha256": sha256_file(args.dev),
        "stage4_config_sha256": sha256_file(args.stage4_config),
        "stage4_results_sha256": sha256_file(args.stage4_results),
        "source_sha256": hashes,
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "feature_space": "v3 C4 DictVectorizer, binary one-hot indicators; train-only ranking",
        "total_features": EXPECTED_FEATURES,
        "features_by_model_sha256": {m: selected_sha(subsets[m]) for m in MODEL_IDS},
        "model_ids": list(MODEL_IDS),
        "depth": DEPTH,
        "min_samples_leaf": MIN_LEAF,
        "class_weight": None,
        "criterion": "entropy",
        "seed": SEED,
        "decoder": "Sentence-local illegal I-X -> B-X without gold, v3",
        "metric": "seqeval strict IOB2 exact-span P/R/F1",
        "bootstrap_repeats": BOOTSTRAP_N,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_unit": "sentence",
        "comparisons": [list(p) for p in COMPARISONS],
        "pos_setting": "dataset-supplied POS, including neighboring token POS",
        "test_data_accessed": False,
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    # Refuse accidental overwrites, even with simultaneous invocations.
    with target.open("x", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"Frozen manifest written: {target}")
    print("OFFICIAL TEST NOT ACCESSED. Review the manifest before evaluating.")


def check_manifest(manifest: dict, train: Path, test: Path):
    if manifest.get("protocol_version") != PROTOCOL_VERSION or not manifest.get("frozen_before_test"):
        fail("Missing/invalid frozen protocol manifest")
    if manifest.get("model_ids") != list(MODEL_IDS) or manifest.get("total_features") != EXPECTED_FEATURES:
        fail("Frozen candidate set has changed")
    if manifest.get("comparisons") != [list(p) for p in COMPARISONS]:
        fail("Frozen bootstrap comparisons have changed")
    if manifest.get("train_sha256") != sha256_file(train):
        fail("Training data changed after freeze")
    if test.resolve() == train.resolve():
        fail("Train and test paths must differ")
    test_hash = sha256_file(test)
    if test_hash in {manifest.get("train_sha256"), manifest.get("dev_sha256")}:
        fail("Provided test file is identical to frozen train/dev; refusing evaluation")
    if manifest.get("sklearn_version") != sklearn.__version__:
        fail("scikit-learn version changed since freeze; results may not be reproducible")
    src_dir = Path(__file__).resolve().parent
    for name, old_hash in manifest.get("source_sha256", {}).items():
        if sha256_file(src_dir / name) != old_hash:
            fail(f"Source file modified since freeze: {name}")
    return test_hash


def evaluate(args):
    if not args.manifest.is_file() or not args.train.is_file() or not args.test.is_file():
        fail("Manifest, frozen train, and official test files must exist")
    if args.out.exists():
        fail(f"Output folder already exists; test-once run will NOT overwrite: {args.out}")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    evaluation_started_utc = datetime.now(timezone.utc).isoformat()
    test_hash = check_manifest(manifest, args.train, args.test)
    vec, Xtr, y_train, subsets, train_count = get_train_ranking(args.train)
    for model_id in MODEL_IDS:
        if selected_sha(subsets[model_id]) != manifest["features_by_model_sha256"][model_id]:
            fail(f"Subset selection mismatch after freeze: {model_id}")
    print("Validated all frozen selections and source hashes BEFORE test is parsed.", flush=True)
    # This is the single, explicitly requested held-out evaluation.
    test = v3.read_conll(args.test)
    gold = [labels for _, _, labels in test]
    test_rows, _ = v3.vector_rows(test, "C4")
    Xtest = vec.transform(test_rows).tocsr()
    Xtest.eliminate_zeros()
    if Xtest.shape[0] != sum(len(s[0]) for s in test):
        fail("Token alignment mismatch")
    print(f"Frozen train={train_count} sentences; TEST={len(test)} sentences, "
          f"{Xtest.shape[0]} tokens", flush=True)

    # Claim output directory BEFORE any evaluation scores are reported.
    args.out.mkdir(parents=True, exist_ok=False)
    summary, types, errors, prediction_records = [], [], [], []
    counts_by_model = {}
    for model_id in MODEL_IDS:
        subset = subsets[model_id]
        Xtrain_sub, Xtest_sub = Xtr[:, subset], Xtest[:, subset]
        model = DecisionTreeClassifier(
            criterion="entropy", max_depth=DEPTH, min_samples_leaf=MIN_LEAF,
            class_weight=None, random_state=SEED,
        )
        model.fit(Xtrain_sub, y_train)
        pred_raw = v3.unflatten(model.predict(Xtest_sub).tolist(), test)
        scores, fixed = v3.evaluate(gold, pred_raw)
        counts, by_type = per_sentence_counts(gold, fixed)
        independent = prf(counts)
        for key in ("precision", "recall", "f1"):
            if abs(independent[key] - scores[key]) > 1e-6:
                fail(f"Independent exact-span {key} differs from seqeval for {model_id}")
        counts_by_model[model_id] = counts
        method = "FULL" if model_id.startswith("FULL") else ("IG" if model_id.startswith("IG") else "FREQUENCY")
        k = len(subset)
        summary.append({
            "model": model_id, "method": method, "selected_features": k,
            "fraction_features": round(k / EXPECTED_FEATURES, 6),
            "depth_requested": DEPTH, "depth_actual": model.get_depth(),
            "leaves": model.get_n_leaves(),
            "avg_path_length": round(float((model.decision_path(Xtest_sub).getnnz(axis=1) - 1).mean()), 5),
            "test_coverage": round(float(np.mean(Xtest_sub.getnnz(axis=1) > 0)), 6),
            **independent,
            "invalid_I": scores["invalid_I"], "total_pred_I": scores["total_pred_I"],
            "invalid_I_rate": scores["invalid_I_rate"],
            "selected_sha256": selected_sha(subset),
        })
        for ent_type in ENTITY_TYPES:
            types.append({"model": model_id, "method": method, "entity_type": ent_type,
                          **prf(by_type[ent_type])})
        errors.extend(collect_errors(model_id, test, fixed, per_type_limit=8))
        for i, ((tokens, _, labels), raw, pred) in enumerate(zip(test, pred_raw, fixed)):
            prediction_records.append({
                "model": model_id, "sentence_index": i, "tokens": tokens,
                "gold": labels, "pred_raw": raw, "pred_iob2": pred,
            })
        print(f"  {model_id:23s} test_F1={scores['f1']:.5f} "
              f"leaves={model.get_n_leaves():4d} invalid-I={scores['invalid_I_rate']:.1%}", flush=True)

    # Five comparisons predeclared in manifest; same sentence resamples for all.
    boot_rng = np.random.default_rng(BOOTSTRAP_SEED)
    sample_idx = boot_rng.integers(0, len(test), size=(BOOTSTRAP_N, len(test)), dtype=np.int32)
    boot = {m: bootstrap_f1(counts_by_model[m], sample_idx) for m in MODEL_IDS}
    paired = []
    for a, b in COMPARISONS:
        diff = boot[a] - boot[b]
        point = prf(counts_by_model[a])["f1"] - prf(counts_by_model[b])["f1"]
        ci_low, ci_high = np.quantile(diff, (0.025, 0.975))
        paired.append({
            "model_a": a, "model_b": b,
            "delta_f1_a_minus_b": round(float(point), 6),
            "bootstrap_ci95_low": round(float(ci_low), 6),
            "bootstrap_ci95_high": round(float(ci_high), 6),
            "bootstrap_repeats": BOOTSTRAP_N, "resampling_unit": "sentence",
            "note": "predeclared exploratory comparisons; percentile CI, no multiplicity adjustment",
        })
    save_csv(args.out / "test_model_results.csv", summary)
    save_csv(args.out / "test_entity_type_scores.csv", types)
    save_csv(args.out / "test_paired_bootstrap.csv", paired)
    save_csv(args.out / "test_error_examples.csv", errors, columns=[
        "model", "sentence_index", "side", "entity_type", "error_category",
        "start", "end", "entity_text", "context", "overlapping_other_spans",
    ])
    with (args.out / "test_prediction_sequences.jsonl").open("x", encoding="utf-8") as f:
        for row in prediction_records:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (args.out / "evaluation_provenance.json").open("x", encoding="utf-8") as f:
        json.dump({
            "protocol_version": PROTOCOL_VERSION,
            "evaluation_started_utc": evaluation_started_utc,
            "evaluated_utc": datetime.now(timezone.utc).isoformat(),
            "test_file": str(args.test), "test_sha256": test_hash,
            "test_sentences": len(test), "test_tokens": Xtest.shape[0],
            "train_sha256": manifest["train_sha256"],
            "freeze_manifest_sha256": sha256_file(args.manifest),
            "source_sha256": manifest["source_sha256"],
            "models_evaluated": list(MODEL_IDS),
            "test_used_for_selection": False,
            "one_time_evaluation": True,
            "metric": "seqeval strict IOB2 exact span after deterministic v3 repair",
            "pos_setting": "dataset-supplied POS; not text-only NER",
            "inference_warning": "Five predeclared comparisons; percentile CIs not multiplicity-adjusted",
        }, f, ensure_ascii=False, indent=2)
    print(f"\nSaved final held-out evaluation to: {args.out}")
    print("TEST RESULTS ARE FINAL. Do NOT tune on these outcomes or run new configurations.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    f = sub.add_parser("freeze", help="Validate Step 05 and freeze seven models WITHOUT test access")
    f.add_argument("--train", type=Path, default=Path("data/eng.train"))
    f.add_argument("--dev", type=Path, default=Path("data/eng.testa"))
    f.add_argument("--stage4-config", type=Path, default=Path("results/step05_robustness/run_config.json"))
    f.add_argument("--stage4-results", type=Path, default=Path("results/step05_robustness/model_results.csv"))
    f.add_argument("--manifest", type=Path, default=Path("results/step06_dt_heldout/frozen_protocol.json"))
    e = sub.add_parser("evaluate", help="ONE held-out test evaluation of frozen models")
    e.add_argument("--train", type=Path, default=Path("data/eng.train"))
    e.add_argument("--test", type=Path, default=Path("data/eng.testb"))
    e.add_argument("--manifest", type=Path, default=Path("results/step06_dt_heldout/frozen_protocol.json"))
    e.add_argument("--out", type=Path, default=Path("results/step06_dt_heldout/test"))
    args = parser.parse_args()
    try:
        (freeze if args.action == "freeze" else evaluate)(args)
    except (FileNotFoundError, KeyError, ValueError, RuntimeError) as exc:
        parser.exit(2, f"ERROR: {exc}\n")


if __name__ == "__main__":
    main()
