#!/usr/bin/env python3
"""Step 04: leave-one-feature-group-out ablation and stronger IG selection controls.

Reuses the exact feature extraction / IOB2-normalization / seqeval protocol of
step02_dt_baseline.py, plus the binary IG definition from
step03_feature_selection.py. Place all three scripts in the same folder.

Experiments:
 A. Train full-C4 and leave-one-group-out entropy trees (same train/dev).
 B. Compare train-only IG top-k against train-frequency top-k, random features
    matched to IG's group composition, and random features matched to IG's
    group composition AND log2 training-frequency bin.

NO official test access. NO BERT. No changes to earlier saved scripts.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy
import sklearn
from sklearn.feature_extraction import DictVectorizer
from sklearn.tree import DecisionTreeClassifier

import step02_dt_baseline as v3
from step03_feature_selection import binary_information_gain

GROUPS = ("ORTHO", "MORPH", "POS", "CONTEXT")


def save_csv(path, records):
    if not records:
        raise ValueError(f"No results for {path}")
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)


def group_from_name(name: str) -> str:
    g = name.split("__", 1)[0]
    if g not in GROUPS:
        raise ValueError(f"Unexpected feature group in {name!r}")
    return g


def feature_groups(names):
    return np.asarray([group_from_name(str(name)) for name in names])


def frequency_bins(frequency):
    """Log-scale training prevalence bins; bin b means floor(log2(1+freq))=b."""
    return np.floor(np.log2(1.0 + frequency.astype(np.float64))).astype(np.int32)


def stratified_random(groups, bins, target, seed, match_frequency: bool):
    """Sample without replacement matching selected IG columns by group,
    and optionally group+training-frequency bin. No labels enter sampling.
    """
    rng = np.random.default_rng(seed)
    key = (lambda idx: (str(groups[idx]), int(bins[idx]))) if match_frequency else (lambda idx: (str(groups[idx]),))
    target_counts = Counter(key(int(i)) for i in target)
    pools = defaultdict(list)
    for i in range(len(groups)):
        pools[key(i)].append(i)
    selection = []
    for cell in sorted(target_counts):
        count = target_counts[cell]
        pool = np.asarray(pools[cell], dtype=np.int64)
        if len(pool) < count:
            raise AssertionError(f"Insufficient random candidates for {cell}: {len(pool)} < {count}")
        selection.extend(rng.choice(pool, count, replace=False).tolist())
    chosen = np.asarray(sorted(selection), dtype=np.int64)
    if len(chosen) != len(target) or len(np.unique(chosen)) != len(chosen):
        raise AssertionError("Random selection has wrong size or duplicates")
    assert Counter(groups[chosen]) == Counter(groups[target]), "Group counts were not matched"
    if match_frequency:
        assert Counter(zip(groups[chosen], bins[chosen])) == Counter(zip(groups[target], bins[target])), "Frequency bins were not matched"
    return chosen


def summarize_split_groups(model, original_names_for_selected):
    return dict(sorted(Counter(
        group_from_name(str(original_names_for_selected[i]))
        for i in model.tree_.feature if i >= 0
    ).items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, default=Path("data/eng.train"))
    parser.add_argument("--dev", type=Path, default=Path("data/eng.testa"))
    parser.add_argument("--n-train", type=int, default=0, help="0 = full training split")
    parser.add_argument("--n-dev", type=int, default=0, help="0 = full development split")
    parser.add_argument("--depths", type=int, nargs="+", default=[8, 12])
    parser.add_argument("--top-k", type=int, nargs="+", default=[100, 250, 500, 1000])
    parser.add_argument("--random-repeats", type=int, default=3)
    parser.add_argument("--min-samples-leaf", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--experiments", choices=["both", "ablation", "controls"], default="both")
    parser.add_argument("--out", type=Path, default=Path("results/step04_ablation_controls"))
    args = parser.parse_args()

    if args.train.resolve() == args.dev.resolve():
        parser.error("Train and dev must be different files")
    if any(d < 1 for d in args.depths) or any(k < 1 for k in args.top_k):
        parser.error("Depths and top-k must be positive")
    if args.n_train < 0 or args.n_dev < 0 or args.min_samples_leaf < 1 or args.random_repeats < 1:
        parser.error("Invalid sample size, min leaf size, or random repeats")

    train = v3.sample(v3.read_conll(args.train), args.n_train, args.seed)
    dev = v3.sample(v3.read_conll(args.dev), args.n_dev, args.seed + 1)
    gold = [y for _, _, y in dev]

    train_rows, y_train = v3.vector_rows(train, "C4")
    dev_rows, _ = v3.vector_rows(dev, "C4")
    vec = DictVectorizer(sparse=True)
    X_train = vec.fit_transform(train_rows).tocsr()
    X_dev = vec.transform(dev_rows).tocsr()
    X_train.eliminate_zeros()
    X_dev.eliminate_zeros()
    if X_train.nnz and not np.all(X_train.data == 1):
        raise ValueError("Train matrix must be binary; do not silently binarize")
    if X_dev.nnz and not np.all(X_dev.data == 1):
        raise ValueError("Dev matrix must be binary; do not silently binarize")
    names = vec.get_feature_names_out()
    groups = feature_groups(names)
    pool_counts = dict(sorted(Counter(groups).items()))
    n_total = X_train.shape[1]
    depths = list(dict.fromkeys(args.depths))
    ks = sorted(set(args.top_k))
    if args.experiments != "ablation" and max(ks) >= n_total:
        parser.error(f"top-k must be < encoded feature count ({n_total}); full set is ablation reference")

    args.out.mkdir(parents=True, exist_ok=False)
    print(f"Training: {len(train)} sentences / {len(y_train)} tokens", flush=True)
    print(f"Dev: {len(dev)} sentences / {X_dev.shape[0]} tokens", flush=True)
    print(f"C4 encoded features: {n_total} {pool_counts}", flush=True)
    print("Protocol: v3 deterministic BIO repair + seqeval strict IOB2; class_weight=None", flush=True)

    def fit_evaluate(method, idxs, depth, repeat="", excluded_group="", target=None):
        """Shared evaluation function for all arms; never uses dev labels for selection."""
        idxs = np.sort(np.asarray(idxs, dtype=np.int64))
        if not len(idxs) or np.unique(idxs).size != len(idxs):
            raise ValueError("Empty subset / repeated feature")
        tr = X_train[:, idxs]
        dv = X_dev[:, idxs]
        model = DecisionTreeClassifier(
            criterion="entropy", class_weight=None, random_state=args.seed,
            min_samples_leaf=args.min_samples_leaf, max_depth=depth,
        )
        model.fit(tr, y_train)
        raw = v3.unflatten(model.predict(dv).tolist(), dev)
        scores, _ = v3.evaluate(gold, raw)
        target_set = set(np.asarray(target, dtype=np.int64).tolist()) if target is not None else set()
        entry = {
            "method": method,
            "excluded_group": excluded_group,
            "repeat": repeat,
            "selected_features": int(len(idxs)),
            "full_features": int(n_total),
            "fraction_features": round(len(idxs) / n_total, 6),
            "depth_requested": int(depth),
            "depth_actual": int(model.get_depth()),
            "leaves": int(model.get_n_leaves()),
            "avg_path_length": round(float((model.decision_path(dv).getnnz(axis=1) - 1).mean()), 4),
            "dev_nonzero_row_fraction": round(float(np.mean(dv.getnnz(axis=1) > 0)), 6),
            "selected_group_counts": json.dumps(dict(sorted(Counter(groups[idxs]).items())), sort_keys=True),
            "split_group_counts": json.dumps(summarize_split_groups(model, names[idxs]), sort_keys=True),
            "overlap_with_ig": "" if target is None else len(set(idxs.tolist()) & target_set),
            **scores,
        }
        print(f"  {method:18s} depth={depth:2d} k={len(idxs):5d} rep={str(repeat):>2s} "
              f"F1={scores['f1']:.4f} leaves={entry['leaves']:4d}", flush=True)
        return entry

    if args.experiments in ("both", "ablation"):
        print("\n[A] Full-C4 leave-one-group-out ablation", flush=True)
        records = []
        for exclusion in ("",) + GROUPS:
            idxs = np.flatnonzero(groups != exclusion) if exclusion else np.arange(n_total)
            for depth in depths:
                method = "FULL" if not exclusion else "DROP_GROUP"
                records.append(fit_evaluate(method, idxs, depth, excluded_group=exclusion))
        save_csv(args.out / "ablation_summary.csv", records)

    if args.experiments in ("both", "controls"):
        print("\n[B] Selection controls: IG / frequency / group-matched random / frequency-bin+group matched random", flush=True)
        ig, frequency = binary_information_gain(X_train, y_train)
        bins = frequency_bins(frequency)
        ig_order = np.lexsort((np.arange(n_total), -ig))
        freq_order = np.lexsort((np.arange(n_total), -frequency))
        records = []
        composition = []
        for k in ks:
            target = np.sort(ig_order[:k].copy())
            counts = Counter(groups[target])
            bin_counts = Counter((str(groups[idx]), int(bins[idx])) for idx in target)
            composition.append({
                "top_k": int(k),
                "group_counts": json.dumps(dict(sorted(counts.items())), sort_keys=True),
                "frequency_bin_counts": json.dumps({f"{g}|{b}": n for (g,b),n in sorted(bin_counts.items())}, sort_keys=True),
            })
            subset_defs = [("IG", target, "")]
            subset_defs.append(("FREQUENCY", np.sort(freq_order[:k].copy()), ""))
            for rep in range(1, args.random_repeats + 1):
                seed = args.seed + 100000 + 1009*k + 31*rep
                group_random = stratified_random(groups, bins, target, seed, match_frequency=False)
                group_freq_random = stratified_random(groups, bins, target, seed + 10000000, match_frequency=True)
                subset_defs.append(("GROUP_RANDOM", group_random, rep))
                subset_defs.append(("GROUP_FREQ_RANDOM", group_freq_random, rep))
            for method, idxs, rep in subset_defs:
                for depth in depths:
                    records.append(fit_evaluate(method, idxs, depth, repeat=rep, target=target))
        save_csv(args.out / "selection_controls.csv", records)
        save_csv(args.out / "ig_composition.csv", composition)
        selection_config = {
            "ig_formula": "Empirical I(Y; 1[one-hot feature active]) bits on TRAIN tokens only",
            "frequency": "Training token count with encoded indicator active",
            "group_random": "Matches IG top-k counts per feature group; uniform without replacement within group",
            "group_freq_random": "Matches IG top-k counts per (feature group, floor(log2(1+train frequency))) stratum; uniform without replacement in each cell",
            "frequency_selection": "Top-k one-hot indicators by descending training activation frequency",
            "tie_break": "DictVectorizer lexicographic feature-column index",
        }
    else:
        selection_config = {}

    config = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "stage": "Step 04 group ablation and selection controls",
        "train": str(args.train), "dev": str(args.dev),
        "train_sentences": len(train), "dev_sentences": len(dev),
        "train_tokens": len(y_train), "dev_tokens": X_dev.shape[0],
        "features": "Exact v3 C4 features; no additional features",
        "encoded_features": n_total, "full_feature_group_counts": pool_counts,
        "experiment_mode": args.experiments,
        "top_k": ks, "depths": depths,
        "random_repeats": args.random_repeats,
        "seed": args.seed,
        "seed_rule": "random: base_seed + 100000 + 1009*k + 31*rep; group+freq: same + 10000000",
        "criterion": "entropy", "class_weight": "none",
        "min_samples_leaf": args.min_samples_leaf,
        "metric": "seqeval strict IOB2 after sentence-local v3 deterministic BIO repair",
        "pos_setting": "Dataset-supplied POS (includes adjacent POS in CONTEXT)",
        "control_definition": selection_config,
        "dataset_sha256": {"train": hashlib.sha256(args.train.read_bytes()).hexdigest(),
                           "dev": hashlib.sha256(args.dev.read_bytes()).hexdigest()},
        "scikit_learn_version": sklearn.__version__, "numpy_version": np.__version__,
        "scipy_version": scipy.__version__, "test_data_accessed": False,
    }
    with (args.out / "run_config.json").open("w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)
    print(f"\nDone. Files saved under {args.out}. Official test split NOT accessed.", flush=True)


if __name__ == "__main__":
    main()
