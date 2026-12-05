#!/usr/bin/env python3
"""Step 03: train-only information-gain feature selection for CoNLL-2003 NER.

Reuses step02_dt_baseline.py to preserve exact C4 features, IOB2
normalization, BIO repair, and seqeval strict exact-span evaluation.

Rank the *binary one-hot encoded feature columns* by empirical
I(Y; X_j) on training tokens. Compare IG top-k to seeded random subsets
and the full C4 feature set, using matched entropy decision trees.

This script never reads the official test split. Requires scikit-learn,
scipy, numpy, seqeval, and the v3 script in the same directory.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import sklearn
from scipy import sparse
from sklearn.feature_extraction import DictVectorizer
from sklearn.tree import DecisionTreeClassifier

import step02_dt_baseline as v3

DEFAULT_TOP_K = (25, 50, 100, 250, 500, 1000, 2000, 5000)


def binary_information_gain(X: sparse.spmatrix, y: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Return training-only I(Y; X_j) in bits and document frequency per column.

    Assumes each encoded feature column is a binary indicator (0 or 1).
    The implementation uses sparse matrix multiplication, not per-column
    loops over tokens or expensive kNN mutual-information estimators.
    """
    if X.shape[0] != len(y):
        raise ValueError("Number of label entries does not equal token rows")
    if X.nnz and (not np.isfinite(X.data).all() or not np.all(X.data == 1)):
        raise ValueError(
            "Expected binary one-hot columns from v3 DictVectorizer. "
            "Found a non-binary feature; do not silently binarize it."
        )
    n = X.shape[0]
    if n == 0:
        raise ValueError("Empty training matrix")
    labels, encoded = np.unique(np.asarray(y), return_inverse=True)
    n_classes = len(labels)
    class_count = np.bincount(encoded, minlength=n_classes).astype(np.float64)
    counts_1 = np.zeros((X.shape[1], n_classes), dtype=np.float64)
    X_T = X.T.tocsr()
    for class_id in range(n_classes):
        indicator = (encoded == class_id).astype(np.float64)
        counts_1[:, class_id] = np.asarray(X_T @ indicator).ravel()

    present = np.asarray(X.sum(axis=0)).ravel().astype(np.float64)
    if np.any(counts_1 < -1e-8) or np.any(counts_1 > class_count[None, :] + 1e-8):
        raise AssertionError("Unexpected feature/label co-occurrence counts")
    counts_0 = class_count[None, :] - counts_1

    p_y = class_count / n
    p_1 = present / n
    p_0 = 1.0 - p_1
    scores = np.zeros(X.shape[1], dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        for joint_counts, p_x in ((counts_1, p_1), (counts_0, p_0)):
            joint = joint_counts / n
            denominator = p_x[:, None] * p_y[None, :]
            term = np.zeros_like(joint)
            mask = joint > 0
            term[mask] = joint[mask] * np.log2(joint[mask] / denominator[mask])
            scores += term.sum(axis=1)

    scores = np.maximum(scores, 0.0)
    if not np.isfinite(scores).all():
        raise AssertionError("Non-finite information-gain scores")
    return scores, present.astype(np.int64)


def feature_group(feature_name: str) -> str:
    return feature_name.split("__", 1)[0]


def save_csv(path: Path, rows: list[dict], fieldnames: list[str] | None = None):
    if not rows:
        raise ValueError("Cannot export an empty CSV")
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames or list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/eng.train"))
    parser.add_argument("--dev", type=Path, default=Path("data/eng.testa"))
    parser.add_argument("--n-train", type=int, default=0, help="0 = full training split")
    parser.add_argument("--n-dev", type=int, default=0, help="0 = full dev split")
    parser.add_argument("--depths", type=int, nargs="+", default=[8, 12])
    parser.add_argument("--top-k", type=int, nargs="+", default=list(DEFAULT_TOP_K))
    parser.add_argument("--random-repeats", type=int, default=3)
    parser.add_argument("--min-samples-leaf", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("results/step03_feature_selection"))
    args = parser.parse_args()
    if args.train.resolve() == args.dev.resolve():
        parser.error("Training and development files must differ")
    if (any(v < 0 for v in (args.n_train, args.n_dev)) or
            any(d < 1 for d in args.depths) or
            any(k < 1 for k in args.top_k) or
            args.random_repeats < 0 or args.min_samples_leaf < 1):
        parser.error("Invalid sample size, tree depth, top-k, repeats, or leaf size")

    train = v3.sample(v3.read_conll(args.train), args.n_train, args.seed)
    dev = v3.sample(v3.read_conll(args.dev), args.n_dev, args.seed + 1)
    gold = [labels for _, _, labels in dev]
    train_rows, y_train = v3.vector_rows(train, "C4")
    dev_rows, _ = v3.vector_rows(dev, "C4")
    vectorizer = DictVectorizer(sparse=True)
    X_train = vectorizer.fit_transform(train_rows).tocsr()
    X_dev = vectorizer.transform(dev_rows).tocsr()
    # DictVectorizer can store explicit zeros for False boolean values.
    # Remove these so nonzero counts/coverage truly represent active indicators.
    X_train.eliminate_zeros()
    X_dev.eliminate_zeros()
    names = vectorizer.get_feature_names_out()
    n_total = len(names)
    if n_total == 0:
        raise ValueError("No encoded features")
    if not np.array_equal(np.unique(X_train.data), np.array([1.0])):
        raise ValueError("Feature matrix must have binary indicator columns")

    # Crucially: IG uses training labels only. No dev/test labels enter ranking.
    scores, frequency = binary_information_gain(X_train, y_train)
    # Stable tie-break by lexicographically ordered DictVectorizer columns.
    ranking = np.lexsort((np.arange(n_total), -scores))
    requested_ks = sorted(set(args.top_k))
    ks = sorted(set(min(k, n_total) for k in requested_ks) | {n_total})
    depths = list(dict.fromkeys(args.depths))
    args.out.mkdir(parents=True, exist_ok=False)

    ranking_rows = []
    for rank, idx in enumerate(ranking, 1):
        ranking_rows.append({
            "rank": rank,
            "feature": str(names[idx]),
            "group": feature_group(str(names[idx])),
            "information_gain_bits": round(float(scores[idx]), 12),
            "train_frequency": int(frequency[idx]),
            "train_fraction": round(float(frequency[idx]) / X_train.shape[0], 9),
        })
    save_csv(args.out / "feature_ranking.csv", ranking_rows)

    print(f"Train: {len(train)} sentences, {len(y_train)} tokens")
    print(f"Dev:   {len(dev)} sentences, {X_dev.shape[0]} tokens")
    print(f"Encoded C4 columns: {n_total}; IG computed on training labels only")
    print(f"Top IG features: {[str(names[i]) for i in ranking[:min(5, n_total)]]}")
    print("Decoder: v3 deterministic BIO repair; metric: seqeval strict IOB2")
    results = []

    # Reproducible nested random permutations. Each repeat is one control draw.
    random_permutations = [
        np.random.default_rng(args.seed + 1000 + rep).permutation(n_total)
        for rep in range(args.random_repeats)
    ]

    def run_subset(method: str, k: int, idxs: np.ndarray, repeat: int | None):
        idxs = np.asarray(idxs, dtype=np.int64)
        # Sort to preserve original feature ordering and match v3 exactly at k=all.
        idxs.sort()
        Xtr = X_train[:, idxs]
        Xdv = X_dev[:, idxs]
        group_counts = Counter(feature_group(str(names[i])) for i in idxs)
        train_coverage = float(np.mean(Xtr.getnnz(axis=1) > 0))
        dev_coverage = float(np.mean(Xdv.getnnz(axis=1) > 0))
        for depth in depths:
            model = DecisionTreeClassifier(
                criterion="entropy", max_depth=depth,
                min_samples_leaf=args.min_samples_leaf,
                class_weight=None, random_state=args.seed,
            )
            model.fit(Xtr, y_train)
            raw = v3.unflatten(model.predict(Xdv).tolist(), dev)
            evaluation, _ = v3.evaluate(gold, raw)
            split_counts = Counter()
            for feature_id in model.tree_.feature:
                if feature_id >= 0:
                    split_counts[feature_group(str(names[idxs[feature_id]]))] += 1
            entry = {
                "method": method,
                "repeat": "" if repeat is None else repeat,
                "selected_features": int(k),
                "full_features": int(n_total),
                "fraction_features": round(k / n_total, 6),
                "depth_requested": depth,
                "depth_actual": int(model.get_depth()),
                "leaves": int(model.get_n_leaves()),
                "avg_path_length": round(float((model.decision_path(Xdv).getnnz(axis=1) - 1).mean()), 4),
                "train_nonzero_row_fraction": round(train_coverage, 6),
                "dev_nonzero_row_fraction": round(dev_coverage, 6),
                "selected_group_counts": json.dumps(dict(sorted(group_counts.items())), sort_keys=True),
                "split_group_counts": json.dumps(dict(sorted(split_counts.items())), sort_keys=True),
                **evaluation,
            }
            results.append(entry)
            print(f"{method:6s} k={k:5d}/{n_total:<5d} depth={depth:2d} "
                  f"repeat={str(repeat):>2s} F1={evaluation['f1']:.4f} "
                  f"leaves={entry['leaves']:4d} dev_coverage={dev_coverage:.1%}", flush=True)

    for k in ks:
        if k == n_total:
            run_subset("FULL", n_total, np.arange(n_total), None)
        else:
            run_subset("IG", k, ranking[:k].copy(), None)
            for rep, perm in enumerate(random_permutations, 1):
                run_subset("RANDOM", k, perm[:k].copy(), rep)

    save_csv(args.out / "summary.csv", results)
    ig_only = [row for row in results if row["method"] in ("IG", "FULL")]
    best = max(ig_only, key=lambda r: (r["f1"], -r["selected_features"], -r["leaves"]))
    with (args.out / "best_ig_dev_config.json").open("w", encoding="utf-8") as file:
        json.dump(best, file, ensure_ascii=False, indent=2)
    config = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "stage": "IG ranking of binary C4 DictVectorizer columns, train-only",
        "train": str(args.train), "dev": str(args.dev),
        "train_sentences": len(train), "dev_sentences": len(dev),
        "train_tokens": len(y_train), "dev_tokens": X_dev.shape[0],
        "encoded_features": n_total,
        "requested_top_k": args.top_k, "effective_top_k_including_full": ks,
        "depths": depths, "random_repeats": args.random_repeats,
        "seed": args.seed, "random_seeds": [args.seed + 1000 + r for r in range(args.random_repeats)],
        "criterion": "entropy", "class_weight": "none",
        "min_samples_leaf": args.min_samples_leaf,
        "metric": "seqeval strict IOB2 after sentence-local v3 deterministic BIO repair",
        "pos_setting": "Dataset-supplied POS",
        "feature_space": "v3 C4 orthographic, morphology, POS, contextual features",
        "ranking_tie_break": "name order (DictVectorizer lexicographic columns)",
        "ig_definition": "empirical I(Y; indicator(feature active)) in bits, each one-hot column independently",
        "scikit_learn_version": sklearn.__version__,
        "test_data_accessed": False,
    }
    with (args.out / "run_config.json").open("w", encoding="utf-8") as file:
        json.dump(config, file, ensure_ascii=False, indent=2)
    print(f"\nBest dev IG/FULL config: {best['method']} k={best['selected_features']} "
          f"depth={best['depth_requested']} F1={best['f1']:.4f}")
    print(f"Files written to {args.out}: feature_ranking.csv, summary.csv, "
          "best_ig_dev_config.json, run_config.json")
    print("No test split was accessed.")


if __name__ == "__main__":
    main()
