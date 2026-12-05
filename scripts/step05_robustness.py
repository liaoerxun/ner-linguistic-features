#!/usr/bin/env python3
"""Step 05: IG-vs-frequency robustness, paired sentence bootstrap, NER errors.

Uses the exact CoNLL reader, C4 feature definitions, BIO repair, and strict
IOB2 seqeval protocol from v3; binary one-hot feature IG from v4; matched
random feature strata from v5. Never reads official test data.

All feature ranking and random selection use the train split only. Development
labels are used only for the predeclared comparisons, error diagnostics, and
paired bootstrap; dev resampling is exploratory, NOT an independent test.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import sklearn
from sklearn.feature_extraction import DictVectorizer
from sklearn.tree import DecisionTreeClassifier

import step02_dt_baseline as v3
from step03_feature_selection import binary_information_gain
from step04_ablation_controls import feature_groups, frequency_bins, stratified_random

ENTITY_TYPES = ("PER", "LOC", "ORG", "MISC")


def save_csv(path: Path, rows: list[dict], columns: list[str] | None = None):
    if not rows and not columns:
        raise ValueError(f"No rows or column schema for {path}")
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns or list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def spans(tags):
    """Extract exact (start inclusive, end exclusive, type) spans from valid IOB2.

    This independent implementation is checked against the exact-span scores
    returned by seqeval strict IOB2 for each evaluated model.
    """
    if not v3.valid_iob2(tags):
        raise AssertionError("Entity extraction requires legal IOB2 labels")
    result = set()
    active = None
    start = None
    for i, label in enumerate(list(tags) + ["O"]):
        if active is not None and label != f"I-{active}":
            result.add((start, i, active))
            active, start = None, None
        if label.startswith("B-"):
            start, active = i, label[2:]
        elif label.startswith("I-"):
            if active != label[2:]:
                raise AssertionError("Unexpected continuation label")
    return result


def per_sentence_counts(gold, pred):
    """Arrays [sentences, 3] for TP, FP, FN and per-entity arrays."""
    if len(gold) != len(pred):
        raise ValueError("Sentence count mismatch")
    counts = np.zeros((len(gold), 3), dtype=np.int32)
    by_type = {t: np.zeros((len(gold), 3), dtype=np.int32) for t in ENTITY_TYPES}
    for si, (g, p) in enumerate(zip(gold, pred)):
        if len(g) != len(p):
            raise AssertionError("Token length mismatch")
        gs, ps = spans(g), spans(p)
        matching = gs & ps
        counts[si] = [len(matching), len(ps - gs), len(gs - ps)]
        for t in ENTITY_TYPES:
            by_type[t][si] = [
                sum(s[2] == t for s in matching),
                sum(s[2] == t for s in ps - gs),
                sum(s[2] == t for s in gs - ps),
            ]
    return counts, by_type


def prf(counts):
    tp, fp, fn = (int(x) for x in np.asarray(counts).sum(axis=0))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    return {"tp": tp, "fp": fp, "fn": fn,
            "precision": round(precision, 6),
            "recall": round(recall, 6), "f1": round(f1, 6)}


def bootstrap_f1(counts: np.ndarray, indices: np.ndarray):
    # Paired resampling by sentence: same indices across compared models.
    totals = np.zeros((indices.shape[0], 3), dtype=np.int64)
    for col in range(3):
        totals[:, col] = counts[:, col][indices].sum(axis=1)
    tp, fp, fn = totals.T
    denominator = 2 * tp + fp + fn
    return np.divide(2 * tp, denominator, out=np.zeros(len(tp)), where=denominator != 0)


def overlap(a, b):
    return a[0] < b[1] and b[0] < a[1]


def collect_errors(model_id, dev, predictions, per_type_limit=10):
    """Sample interpretable FNs and FPs, never using gold during prediction."""
    all_examples = []
    for si, ((tokens, _, gold_tags), pred_tags) in enumerate(zip(dev, predictions)):
        gs, ps = spans(gold_tags), spans(pred_tags)
        for side, extras, other in (("FN", gs - ps, ps), ("FP", ps - gs, gs)):
            for start, end, ent_type in sorted(extras):
                exact_other_type = [s for s in other if s[0] == start and s[1] == end]
                overlaps = [s for s in other if overlap((start, end), (s[0], s[1]))]
                category = ("type_confusion" if exact_other_type else
                            "boundary_or_overlap" if overlaps else
                            "missed_entity" if side == "FN" else "spurious_entity")
                before = max(0, start - 8)
                after = min(len(tokens), end + 8)
                all_examples.append({
                    "model": model_id,
                    "sentence_index": si,
                    "side": side,
                    "entity_type": ent_type,
                    "error_category": category,
                    "start": start,
                    "end": end,
                    "entity_text": " ".join(tokens[start:end]),
                    "context": " ".join(tokens[before:after]),
                    "overlapping_other_spans": json.dumps([
                        {"start": st, "end": en, "type": typ} for st,en,typ in sorted(overlaps)
                    ], ensure_ascii=False),
                })
    # Representative deterministic sample: up to N per (FN/FP, entity type).
    selected = []
    for side in ("FN", "FP"):
        for ent_type in ENTITY_TYPES:
            group = [r for r in all_examples if r["side"] == side and r["entity_type"] == ent_type]
            if len(group) <= per_type_limit:
                selected.extend(group)
            else:
                choice = np.linspace(0, len(group)-1, num=per_type_limit, dtype=int)
                selected.extend(group[i] for i in choice)
    return selected


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", type=Path, default=Path("data/eng.train"))
    p.add_argument("--dev", type=Path, default=Path("data/eng.testa"))
    p.add_argument("--n-train", type=int, default=0, help="0 = use complete train")
    p.add_argument("--n-dev", type=int, default=0, help="0 = use complete dev")
    p.add_argument("--top-k", type=int, nargs="+", default=[250, 500, 1000])
    p.add_argument("--depth", type=int, default=12)
    p.add_argument("--min-samples-leaf", type=int, default=10)
    p.add_argument("--matched-repeats", type=int, default=20)
    p.add_argument("--bootstrap-repeats", type=int, default=1000)
    p.add_argument("--errors-per-type", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=Path("results/step05_robustness"))
    args = p.parse_args()
    if args.train.resolve() == args.dev.resolve():
        p.error("Training and development file paths must differ")
    if (min(args.depth, args.min_samples_leaf, args.matched_repeats,
            args.bootstrap_repeats, args.errors_per_type) < 1
            or min(args.top_k) < 1 or min(args.n_train, args.n_dev) < 0):
        p.error("Invalid depth, size, feature budgets, or repeat counts")
    ks = sorted(set(args.top_k))
    train = v3.sample(v3.read_conll(args.train), args.n_train, args.seed)
    dev = v3.sample(v3.read_conll(args.dev), args.n_dev, args.seed + 1)
    gold = [ner for _, _, ner in dev]

    train_rows, y_train = v3.vector_rows(train, "C4")
    dev_rows, _ = v3.vector_rows(dev, "C4")
    vec = DictVectorizer(sparse=True)
    Xtr = vec.fit_transform(train_rows).tocsr()
    Xdv = vec.transform(dev_rows).tocsr()
    Xtr.eliminate_zeros(); Xdv.eliminate_zeros()
    if (Xtr.nnz and not np.all(Xtr.data == 1)) or (Xdv.nnz and not np.all(Xdv.data == 1)):
        raise AssertionError("Expected exact binary indicator features")
    n_features = Xtr.shape[1]
    if max(ks) >= n_features:
        p.error(f"All top-k must be less than total encoded columns ({n_features})")
    names = vec.get_feature_names_out()
    groups = feature_groups(names)
    ig_scores, freqs = binary_information_gain(Xtr, y_train)
    bins = frequency_bins(freqs)
    ig_order = np.lexsort((np.arange(n_features), -ig_scores))
    freq_order = np.lexsort((np.arange(n_features), -freqs))

    args.out.mkdir(parents=True, exist_ok=False)
    print(f"Train {len(train)} sentences / {len(y_train)} tokens; dev {len(dev)} sentences / {Xdv.shape[0]} tokens")
    print(f"Encoded C4 feature indicators: {n_features}; depth={args.depth}; no class balancing")
    print("Only TRAIN labels enter IG; official TEST split is never accessed.", flush=True)
    all_results = []
    type_results = []
    examples = []
    predictions_to_save = []
    counts_by_model = {}
    per_k_random = {}
    deterministic_by_k = {}

    def fit_model(method, chosen, k, rep="", ig_target=None):
        chosen = np.asarray(sorted(chosen), dtype=np.int64)
        if len(chosen) != k or len(np.unique(chosen)) != k:
            raise AssertionError("Feature subset contains duplicates or wrong k")
        model = DecisionTreeClassifier(
            criterion="entropy", max_depth=args.depth,
            min_samples_leaf=args.min_samples_leaf,
            class_weight=None, random_state=args.seed,
        )
        tr, dv = Xtr[:, chosen], Xdv[:, chosen]
        model.fit(tr, y_train)
        raw = v3.unflatten(model.predict(dv).tolist(), dev)
        scores, repaired = v3.evaluate(gold, raw)
        counts, counts_by_type = per_sentence_counts(gold, repaired)
        raw_check = prf(counts)
        for key in ("f1", "precision", "recall"):
            if abs(raw_check[key] - scores[key]) > 1e-6:
                raise AssertionError(f"Manual strict IOB2 {key} disagrees with seqeval: {raw_check[key]} vs {scores[key]}")
        model_id = f"{method}_k{k}_d{args.depth}" + (f"_r{rep}" if rep != "" else "")
        train_coverage = float(np.mean(tr.getnnz(axis=1) > 0))
        dev_coverage = float(np.mean(dv.getnnz(axis=1) > 0))
        matched_overlap = len(set(chosen.tolist()) & set(ig_target.tolist())) if ig_target is not None else ""
        record = {
            "model": model_id,
            "method": method,
            "k": int(k),
            "repeat": rep,
            "depth": args.depth,
            "train_coverage": round(train_coverage, 6),
            "dev_coverage": round(dev_coverage, 6),
            "overlap_with_ig": matched_overlap,
            "overlap_fraction_with_ig": round(matched_overlap/k, 6) if ig_target is not None else "",
            "selected_sha256": hashlib.sha256(chosen.tobytes()).hexdigest(),
            "leaves": int(model.get_n_leaves()),
            "avg_path_length": round(float((model.decision_path(dv).getnnz(axis=1) - 1).mean()), 4),
            **scores,
        }
        all_results.append(record)
        if method != "GROUP_FREQ_RANDOM":
            counts_by_model[model_id] = counts
            for ent_type, type_counts in counts_by_type.items():
                type_results.append({"model": model_id, "method": method, "k": k,
                                     "entity_type": ent_type, **prf(type_counts)})
            examples.extend(collect_errors(model_id, dev, repaired, args.errors_per_type))
            for sentence_index, ((tokens, _, labels), raw_pred, fixed_pred) in enumerate(zip(dev, raw, repaired)):
                predictions_to_save.append({
                    "model": model_id,
                    "sentence_index": sentence_index,
                    "tokens": tokens,
                    "gold": labels,
                    "pred_raw": raw_pred,
                    "pred_iob2": fixed_pred,
                })
        print(f"  {method:18s} k={k:<5d} r={str(rep):>2s} F1={scores['f1']:.5f} "
              f"invalid-I={scores['invalid_I_rate']:.1%} overlap={matched_overlap}", flush=True)
        return model_id, record

    print("\n[1] Train deterministic IG/frequency/full models", flush=True)
    for k in ks:
        target = np.sort(ig_order[:k])
        deterministic_by_k[k] = {}
        for method, selected in (("IG", target), ("FREQUENCY", np.sort(freq_order[:k]))):
            name, _ = fit_model(method, selected, k, ig_target=target)
            deterministic_by_k[k][method] = name
    full_model_id, _ = fit_model("FULL", np.arange(n_features), n_features)

    print("\n[2] Repeated group+frequency matched random feature subsets", flush=True)
    for k in ks:
        target = np.sort(ig_order[:k])
        random_rows = []
        for rep in range(1, args.matched_repeats + 1):
            # V5 seeds for first three repeats: exact reproducibility with Step 04.
            seed = args.seed + 100000 + 1009*k + 31*rep + 10000000
            selected = stratified_random(groups, bins, target, seed, match_frequency=True)
            _, record = fit_model("GROUP_FREQ_RANDOM", selected, k, rep=rep, ig_target=target)
            random_rows.append(record)
        per_k_random[k] = random_rows

    save_csv(args.out / "model_results.csv", all_results)
    robustness = []
    for k in ks:
        ig_id, freq_id = deterministic_by_k[k]["IG"], deterministic_by_k[k]["FREQUENCY"]
        ig_f1 = next(r["f1"] for r in all_results if r["model"] == ig_id)
        freq_f1 = next(r["f1"] for r in all_results if r["model"] == freq_id)
        rows = per_k_random[k]
        f1s = np.asarray([r["f1"] for r in rows], dtype=float)
        overlaps = np.asarray([r["overlap_fraction_with_ig"] for r in rows], dtype=float)
        robustness.append({
            "k": k, "ig_f1": ig_f1, "frequency_f1": freq_f1,
            "matched_repeats": len(rows),
            "random_mean_f1": round(float(f1s.mean()), 6),
            "random_sd_f1": round(float(f1s.std(ddof=1)) if len(f1s) > 1 else 0.0, 6),
            "random_min_f1": round(float(f1s.min()), 6),
            "random_max_f1": round(float(f1s.max()), 6),
            "random_percentile_2_5": round(float(np.percentile(f1s, 2.5)), 6),
            "random_percentile_97_5": round(float(np.percentile(f1s, 97.5)), 6),
            "ig_minus_random_mean": round(float(ig_f1-f1s.mean()), 6),
            "ig_minus_frequency": round(float(ig_f1-freq_f1), 6),
            "random_fraction_at_least_ig": round(float(np.mean(f1s >= ig_f1)), 6),
            "overlap_fraction_mean": round(float(overlaps.mean()), 6),
            "overlap_fraction_min": round(float(overlaps.min()), 6),
            "overlap_fraction_max": round(float(overlaps.max()), 6),
            "unique_random_feature_subsets": len(set(r["selected_sha256"] for r in rows)),
            "identical_to_ig_subsets": sum(r["overlap_with_ig"] == k for r in rows),
        })
    save_csv(args.out / "robustness_summary.csv", robustness)

    print("\n[3] Paired sentence-level bootstrap (dev diagnostics, not independent test)", flush=True)
    boot_rng = np.random.default_rng(args.seed + 40000000)
    sample_indices = boot_rng.integers(0, len(dev), size=(args.bootstrap_repeats, len(dev)), dtype=np.int32)
    f1_samples = {model_id: bootstrap_f1(counts, sample_indices)
                  for model_id, counts in counts_by_model.items()}
    paired = []
    comparisons = []
    for k in ks:
        comparisons.append((deterministic_by_k[k]["IG"], deterministic_by_k[k]["FREQUENCY"]))
    for k in ks:
        comparisons.append((deterministic_by_k[k]["IG"], full_model_id))
    # One clinically useful small-budget comparison as requested in Step 04 findings.
    comparisons.append((deterministic_by_k[ks[0]]["FREQUENCY"], full_model_id))
    for model_a, model_b in comparisons:
        delta = f1_samples[model_a] - f1_samples[model_b]
        point = prf(counts_by_model[model_a])["f1"] - prf(counts_by_model[model_b])["f1"]
        ci = np.quantile(delta, [0.025, 0.975])
        paired.append({
            "model_a": model_a,
            "model_b": model_b,
            "delta_f1_a_minus_b": round(float(point), 6),
            "bootstrap_ci95_low": round(float(ci[0]), 6),
            "bootstrap_ci95_high": round(float(ci[1]), 6),
            "bootstrap_fraction_delta_leq_zero": round(float(np.mean(delta <= 0)), 6),
            "bootstrap_replicates": args.bootstrap_repeats,
            "resampling_unit": "sentence",
            "dataset": "development; exploratory, dev used for feature/model selection",
        })
    save_csv(args.out / "paired_bootstrap.csv", paired)
    save_csv(args.out / "entity_type_scores.csv", type_results)
    save_csv(args.out / "error_examples.csv", examples, columns=[
        "model", "sentence_index", "side", "entity_type", "error_category", "start", "end",
        "entity_text", "context", "overlapping_other_spans",
    ])
    with (args.out / "prediction_sequences.jsonl").open("w", encoding="utf-8") as f:
        for record in predictions_to_save:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    run_config = {
        "stage": "Step 05: IG/frequency robustness & error analysis",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "train": str(args.train), "dev": str(args.dev),
        "train_sentences": len(train), "dev_sentences": len(dev),
        "train_tokens": len(y_train), "dev_tokens": Xdv.shape[0],
        "n_train_arg": args.n_train, "n_dev_arg": args.n_dev,
        "encoded_features": n_features,
        "k_budgets": ks, "depth": args.depth,
        "min_samples_leaf": args.min_samples_leaf,
        "class_weight": "none", "criterion": "entropy",
        "seed": args.seed, "random_seed_rule": "seed + 100000 + 1009*k + 31*rep + 10000000 (v5 matched)",
        "matched_repeats": args.matched_repeats,
        "bootstrap_repeats": args.bootstrap_repeats,
        "bootstrap_seed": args.seed + 40000000,
        "bootstrap_unit": "sentence (paired dev resampling)",
        "confidence_interval": "percentile 2.5-97.5% for paired delta F1; exploratory post-selection",
        "feature_selection": "train-only univariate binary-indicator IG / train frequency / v5 group+log-frequency matched random",
        "strata": "feature group and floor(log2(1+train activation count))",
        "evaluation": "v3 IOB1 to IOB2, gold-independent repair, seqeval strict IOB2 exact span",
        "pos_setting": "dataset-supplied POS, including neighboring POS in CONTEXT",
        "dataset_sha256": {
            "train": hashlib.sha256(args.train.read_bytes()).hexdigest(),
            "dev": hashlib.sha256(args.dev.read_bytes()).hexdigest(),
        },
        "sklearn_version": sklearn.__version__,
        "no_test_data_accessed": True,
        "important_caution": "Dev set used for model/feature budget selection in stages 1-3. Bootstrap CI is descriptive, not final confirmatory inference.",
    }
    with (args.out / "run_config.json").open("w", encoding="utf-8") as f:
        json.dump(run_config, f, ensure_ascii=False, indent=2)
    print("\nOutputs: model_results.csv, robustness_summary.csv, paired_bootstrap.csv, ")
    print("         entity_type_scores.csv, error_examples.csv, prediction_sequences.jsonl, run_config.json")
    print("Official test split not accessed.")


if __name__ == "__main__":
    main()
