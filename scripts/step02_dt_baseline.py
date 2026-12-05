#!/usr/bin/env python3
"""CoNLL-2003 English: full-data entropy-tree NER baseline (v3).

Research stage: standardize BIO/IOB2 evaluation and verify the original
C1-C4 feature trend on the official training/development partitions.
No test data, no information-gain ranking, no BERT training.

Dependencies: scikit-learn and seqeval.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import sklearn
from sklearn.feature_extraction import DictVectorizer
from sklearn.tree import DecisionTreeClassifier
from seqeval.metrics import precision_score, recall_score, f1_score
from seqeval.scheme import IOB2

TYPES = {"PER", "LOC", "ORG", "MISC"}
CONDITIONS = ("C1", "C2", "C3", "C4")


def valid_iob2(labels):
    prev = "O"
    for label in labels:
        if label != "O":
            if "-" not in label:
                return False
            kind, ent_type = label.split("-", 1)
            if kind not in ("B", "I") or ent_type not in TYPES:
                return False
            if kind == "I" and prev not in ("B-" + ent_type, "I-" + ent_type):
                return False
        prev = label
    return True


def repair_iob2(labels):
    """Convert illegal I-X starts/type switches into B-X; do not access gold."""
    repaired = []
    invalid = 0
    total_i = 0
    for label in labels:
        if label.startswith("I-"):
            total_i += 1
            ent_type = label[2:]
            if not repaired or repaired[-1] not in ("B-" + ent_type, "I-" + ent_type):
                label = "B-" + ent_type
                invalid += 1
        repaired.append(label)
    return repaired, invalid, total_i


def read_conll(path):
    """Read original CoNLL token/POS/chunk/NER format, normalizing IOB1 to IOB2."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing CoNLL file: {path}")
    sentences = []
    tokens, pos, labels = [], [], []

    def flush():
        if not tokens:
            return
        normalized, _, _ = repair_iob2(labels)
        if not valid_iob2(normalized):
            raise AssertionError("Malformed gold labels after IOB1 -> IOB2 normalization")
        sentences.append((tokens.copy(), pos.copy(), normalized))
        tokens.clear(); pos.clear(); labels.clear()

    with path.open(encoding="utf-8") as f:
        for line_number, text in enumerate(f, 1):
            text = text.strip()
            if not text:
                flush()
                continue
            fields = text.split()
            if fields[0].startswith("-DOCSTART-"):
                flush()
                continue
            if len(fields) < 4:
                raise ValueError(f"Expected 4+ columns at {path}:{line_number}: {text!r}")
            token, tag, ner = fields[0], fields[1], fields[-1]
            if ner != "O":
                if "-" not in ner:
                    raise ValueError(f"Bad NER tag {ner!r} at {path}:{line_number}")
                prefix, ent_type = ner.split("-", 1)
                if prefix not in ("B", "I") or ent_type not in TYPES:
                    raise ValueError(f"Bad NER tag {ner!r} at {path}:{line_number}")
            tokens.append(token)
            pos.append(tag)
            labels.append(ner)
    flush()
    if not sentences:
        raise ValueError(f"No sentences in {path}")
    return sentences


def sample(sentences, n, seed):
    if n <= 0 or n >= len(sentences):
        return sentences
    indices = sorted(random.Random(seed).sample(range(len(sentences)), n))
    return [sentences[i] for i in indices]


def word_shape(word):
    res = []
    for ch in word[:16]:
        res.append("A" if ch.isupper() else "a" if ch.islower() else "0" if ch.isdigit() else "-")
    return "".join(res)


def features(tokens, pos, i, condition):
    word = tokens[i]
    low = word.lower()
    result = {
        "ORTHO__capitalized": bool(word[:1].isupper()),
        "ORTHO__all_caps": word.isupper(),
        "ORTHO__has_digit": any(ch.isdigit() for ch in word),
        "ORTHO__has_hyphen": "-" in word,
        "ORTHO__length_bucket": str(min(len(word), 12)),
        "ORTHO__shape": word_shape(word),
    }
    if condition in ("C2", "C3", "C4"):
        result.update({
            "MORPH__prefix2": low[:2],
            "MORPH__prefix3": low[:3],
            "MORPH__suffix2": low[-2:],
            "MORPH__suffix3": low[-3:],
        })
    if condition in ("C3", "C4"):
        result["POS__current"] = pos[i]
    if condition == "C4":
        result.update({
            "CONTEXT__prev_pos": pos[i-1] if i > 0 else "<BOS>",
            "CONTEXT__next_pos": pos[i+1] if i+1 < len(tokens) else "<EOS>",
            "CONTEXT__prev_capitalized": bool(tokens[i-1][:1].isupper()) if i > 0 else False,
            "CONTEXT__next_capitalized": bool(tokens[i+1][:1].isupper()) if i+1 < len(tokens) else False,
        })
    return result


def vector_rows(sentences, condition):
    X, y = [], []
    for tokens, pos, ner in sentences:
        X.extend(features(tokens, pos, i, condition) for i in range(len(tokens)))
        y.extend(ner)
    return X, y


def unflatten(flat, sentences):
    out, start = [], 0
    for tokens, _, _ in sentences:
        end = start + len(tokens)
        out.append(flat[start:end])
        start = end
    if start != len(flat):
        raise AssertionError("Token count mismatch")
    return out


def evaluate(gold, raw):
    if len(gold) != len(raw):
        raise AssertionError("Sentence count mismatch")
    repaired = []
    invalid, total_i = 0, 0
    for g, p in zip(gold, raw):
        if len(g) != len(p):
            raise AssertionError("Token alignment mismatch")
        fixed, n_bad, n_i = repair_iob2(p)
        if not valid_iob2(g) or not valid_iob2(fixed):
            raise AssertionError("Invalid BIO after normalizing gold and predictions")
        repaired.append(fixed)
        invalid += n_bad
        total_i += n_i
    scores = {
        "precision": round(precision_score(gold, repaired, scheme=IOB2, mode="strict", zero_division=0), 6),
        "recall": round(recall_score(gold, repaired, scheme=IOB2, mode="strict", zero_division=0), 6),
        "f1": round(f1_score(gold, repaired, scheme=IOB2, mode="strict", zero_division=0), 6),
        "invalid_I": invalid,
        "total_pred_I": total_i,
        "invalid_I_rate": round(invalid / total_i if total_i else 0.0, 6),
    }
    return scores, repaired


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train", type=Path, default=Path("data/eng.train"))
    p.add_argument("--dev", type=Path, default=Path("data/eng.testa"))
    p.add_argument("--n-train", type=int, default=0, help="0: use full train split")
    p.add_argument("--n-dev", type=int, default=0, help="0: use full dev split")
    p.add_argument("--depths", type=int, nargs="+", default=[4, 8, 12])
    p.add_argument("--class-weights", nargs="+", choices=["none", "balanced"], default=["none", "balanced"])
    p.add_argument("--min-samples-leaf", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=Path("results/step02_dt_baseline"))
    args = p.parse_args()
    if args.train.resolve() == args.dev.resolve():
        p.error("Train and dev must be different files")
    if any(depth < 1 for depth in args.depths) or args.min_samples_leaf < 1:
        p.error("All depths and min-samples-leaf must be >= 1")

    train = sample(read_conll(args.train), args.n_train, args.seed)
    dev = sample(read_conll(args.dev), args.n_dev, args.seed + 1)
    gold = [labels for _, _, labels in dev]
    args.out.mkdir(exist_ok=False, parents=True)
    summary = []
    print(f"Train: {len(train)} sentences; dev: {len(dev)} sentences")
    print("Protocol: original IOB1 -> IOB2; deterministic BIO repair -> seqeval strict IOB2")

    for condition in CONDITIONS:
        rows_train, y_train = vector_rows(train, condition)
        rows_dev, _ = vector_rows(dev, condition)
        vectorizer = DictVectorizer(sparse=True)
        X_train = vectorizer.fit_transform(rows_train)
        X_dev = vectorizer.transform(rows_dev)
        names = vectorizer.get_feature_names_out()
        print(f"{condition}: {X_train.shape[0]} tokens, {X_train.shape[1]} encoded columns")
        for weight in args.class_weights:
            for depth in args.depths:
                model = DecisionTreeClassifier(
                    criterion="entropy",
                    max_depth=depth,
                    min_samples_leaf=args.min_samples_leaf,
                    class_weight=None if weight == "none" else "balanced",
                    random_state=args.seed,
                )
                model.fit(X_train, y_train)
                raw = unflatten(model.predict(X_dev).tolist(), dev)
                scores, _ = evaluate(gold, raw)
                groups = Counter()
                for feature_id in model.tree_.feature:
                    if feature_id >= 0:
                        groups[str(names[feature_id]).split("__", 1)[0]] += 1
                info = {
                    "condition": condition,
                    "class_weight": weight,
                    "requested_depth": depth,
                    "actual_depth": int(model.get_depth()),
                    "leaves": int(model.get_n_leaves()),
                    "encoded_features": X_train.shape[1],
                    "avg_path_length": round(float((model.decision_path(X_dev).getnnz(axis=1) - 1).mean()), 4),
                    "split_counts": json.dumps(dict(groups), sort_keys=True),
                    **scores,
                }
                summary.append(info)
                print(f"  {weight:8s} depth={depth:2d} F1={scores['f1']:.4f} "
                      f"leaves={info['leaves']} invalid-I={scores['invalid_I_rate']:.1%}")

    with (args.out / "summary.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)

    # Select on dev ONLY. No test evaluation, no claimed final generalization.
    best = max(summary, key=lambda r: (r["f1"], -r["leaves"], -r["actual_depth"]))
    with (args.out / "best_dev_config.json").open("w", encoding="utf-8") as out:
        json.dump(best, out, ensure_ascii=False, indent=2)
    with (args.out / "run_config.json").open("w", encoding="utf-8") as out:
        json.dump({
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "train": str(args.train), "dev": str(args.dev),
            "train_sentences": len(train), "dev_sentences": len(dev),
            "train_tokens": sum(len(row[0]) for row in train),
            "dev_tokens": sum(len(row[0]) for row in dev),
            "n_train_arg": args.n_train, "n_dev_arg": args.n_dev,
            "seed": args.seed, "depths": args.depths, "class_weights": args.class_weights,
            "criterion": "entropy", "min_samples_leaf": args.min_samples_leaf,
            "decoder": "Deterministic illegal I-X -> B-X, sentence-local, no gold access",
            "metric": "seqeval: mode=strict, scheme=IOB2; exact-span micro P/R/F1",
            "pos_setting": "Dataset-supplied POS (not predicted POS)",
            "features": "Exactly C1-C4 as in v2; no word identity or pretrained embeddings",
            "sklearn_version": sklearn.__version__,
            "test_data_accessed": False,
        }, out, ensure_ascii=False, indent=2)

    print("\nBest development configuration:")
    print(f"  {best['condition']} / {best['class_weight']} / depth {best['requested_depth']}"
          f" -> F1={best['f1']:.4f}")
    print(f"Saved: {args.out} (summary.csv, best_dev_config.json, run_config.json)")
    print("The held-out test split was not accessed.")


if __name__ == "__main__":
    main()
