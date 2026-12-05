#!/usr/bin/env python3
"""NER information-gain decision-tree pilot, v2: BIO and class-weight audit.

Read standard CoNLL-2003 English files (token POS chunk BIO-label),
normalize original IOB1 to IOB2, train cumulative feature sets,
and report exact-span NER F1 on dev.
No test split, no pretrained models, and no gold NER labels as features.

Usage:
    uv add scikit-learn
    uv run python step01_pilot.py --train data/eng.train --dev data/eng.testa
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

from sklearn.feature_extraction import DictVectorizer
from sklearn.tree import DecisionTreeClassifier


def read_conll(path: Path):
    """Return [(tokens, pos_tags, IOB2_ner_labels), ...].

    Original CoNLL-2003 uses IOB1. Normalize to IOB2; this is
    also idempotent for files already in IOB2.
    """
    sentences = []
    tokens, pos_tags, labels = [], [], []

    def flush():
        if tokens:
            if not (len(tokens) == len(pos_tags) == len(labels)):
                raise ValueError(f"Misaligned columns in {path}")
            # Convert IOB1 -> IOB2 (no-op for valid IOB2 labels).
            normalized = []
            for label in labels:
                if label.startswith("I-"):
                    typ = label[2:]
                    prev = normalized[-1] if normalized else "O"
                    if prev == "O" or prev[2:] != typ:
                        label = "B-" + typ
                normalized.append(label)
            sentences.append((tokens.copy(), pos_tags.copy(), normalized))
            tokens.clear(); pos_tags.clear(); labels.clear()

    with path.open(encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                flush()
                continue
            cols = line.split()
            if cols[0].startswith("-DOCSTART-"):
                flush()
                continue
            if len(cols) < 4:
                raise ValueError(f"Expected 4 columns at {path}:{line_num}: {line!r}")
            token, pos, label = cols[0], cols[1], cols[-1]
            if not (label == "O" or label.startswith(("B-", "I-"))):
                raise ValueError(f"Unexpected BIO label at {path}:{line_num}: {label!r}")
            tokens.append(token)
            pos_tags.append(pos)
            labels.append(label)
    flush()
    if not sentences:
        raise ValueError(f"No sentences found in {path}")
    return sentences


def take_sample(sentences, n: int, seed: int):
    if n <= 0 or n >= len(sentences):
        return sentences
    rng = random.Random(seed)
    chosen = sorted(rng.sample(range(len(sentences)), n))
    return [sentences[i] for i in chosen]


def shape(word: str) -> str:
    """Bounded pattern, e.g. McDonald -> AaAaaaaa."""
    out = []
    for char in word[:16]:
        if char.isupper():
            out.append("A")
        elif char.islower():
            out.append("a")
        elif char.isdigit():
            out.append("0")
        else:
            out.append("-")
    return "".join(out)


def feature_dict(tokens, pos_tags, i, condition: str):
    word = tokens[i]
    lower = word.lower()
    feat = {
        "ORTHO__capitalized": bool(word[:1].isupper()),
        "ORTHO__all_caps": word.isupper(),
        "ORTHO__has_digit": any(c.isdigit() for c in word),
        "ORTHO__has_hyphen": "-" in word,
        "ORTHO__length_bucket": str(min(len(word), 12)),
        "ORTHO__shape": shape(word),
    }
    if condition in ("C2", "C3", "C4"):
        feat.update({
            "MORPH__prefix2": lower[:2],
            "MORPH__prefix3": lower[:3],
            "MORPH__suffix2": lower[-2:],
            "MORPH__suffix3": lower[-3:],
        })
    if condition in ("C3", "C4"):
        feat["POS__current"] = pos_tags[i]
    if condition == "C4":
        feat.update({
            "CONTEXT__prev_pos": pos_tags[i-1] if i > 0 else "<BOS>",
            "CONTEXT__next_pos": pos_tags[i+1] if i+1 < len(tokens) else "<EOS>",
            "CONTEXT__prev_capitalized": bool(tokens[i-1][:1].isupper()) if i > 0 else False,
            "CONTEXT__next_capitalized": bool(tokens[i+1][:1].isupper()) if i+1 < len(tokens) else False,
        })
    return feat


def vector_inputs(sentences, condition):
    feature_rows, label_rows = [], []
    for tokens, pos_tags, labels in sentences:
        feature_rows.extend(feature_dict(tokens, pos_tags, i, condition) for i in range(len(tokens)))
        label_rows.extend(labels)
    return feature_rows, label_rows


def segment(flat_labels, sentences):
    out, at = [], 0
    for tokens, _, _ in sentences:
        end = at + len(tokens)
        out.append(flat_labels[at:end])
        at = end
    assert at == len(flat_labels)
    return out


def exact_entities(labels):
    """Exact BIO spans. Illegal I-X does *not* get repaired to B-X."""
    spans = set()
    start, current = None, None
    invalid_i, total_i = 0, 0
    for i, lab in enumerate([*labels, "O"]):
        if lab.startswith("I-"):
            total_i += 1
        if lab.startswith("I-") and current == lab[2:]:
            continue
        if current is not None:
            spans.add((start, i, current))
            start, current = None, None
        if lab.startswith("B-"):
            start, current = i, lab[2:]
        elif lab.startswith("I-"):
            invalid_i += 1
    return spans, invalid_i, total_i


def repair_bio2(labels):
    """Convert illegal I-X starts / type switches into B-X, without using gold.

    A legal I-X continues an existing B-X or I-X span. An illegal I-X begins
    a new entity of type X. This is a deterministic prediction postprocessor,
    not an evaluation-time use of true labels.
    """
    fixed = []
    for lab in labels:
        if lab.startswith("I-"):
            kind = lab[2:]
            prev = fixed[-1] if fixed else "O"
            if prev not in ("B-" + kind, "I-" + kind):
                lab = "B-" + kind
        fixed.append(lab)
    return fixed


def evaluate(gold_sequences, pred_sequences, repair=False):
    tp, ng, npred, invalid, total_i = 0, 0, 0, 0, 0
    for gold, pred in zip(gold_sequences, pred_sequences):
        gs, _, _ = exact_entities(gold)
        _, bad, n_i = exact_entities(pred)  # raw invalid transitions, before repair
        ps, _, _ = exact_entities(repair_bio2(pred) if repair else pred)
        tp += len(gs & ps)
        ng += len(gs)
        npred += len(ps)
        invalid += bad
        total_i += n_i
    p = tp / npred if npred else 0.0
    r = tp / ng if ng else 0.0
    f1 = 2*p*r / (p+r) if (p+r) else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4),
            "f1": round(f1, 4), "gold_entities": ng,
            "pred_entities": npred, "correct_entities": tp,
            "invalid_I": invalid, "total_pred_I": total_i,
            "invalid_I_rate": round(invalid/total_i, 4) if total_i else 0.0}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, default=Path("data/eng.train"))
    parser.add_argument("--dev", type=Path, default=Path("data/eng.testa"))
    parser.add_argument("--n-train", type=int, default=2000,
                        help="Sentence sample size; <=0 means all")
    parser.add_argument("--n-dev", type=int, default=400,
                        help="Sentence sample size; <=0 means all")
    parser.add_argument("--depths", type=int, nargs="+", default=[4, 8, 12])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--class-weights", nargs="+", choices=["none", "balanced"],
                        default=["none", "balanced"],
                        help="Compare unweighted vs balanced labels; selection on dev only")
    parser.add_argument("--out", type=Path, default=Path("results/step01_pilot"))
    args = parser.parse_args()

    train = take_sample(read_conll(args.train), args.n_train, args.seed)
    dev = take_sample(read_conll(args.dev), args.n_dev, args.seed + 1)
    args.out.mkdir(parents=True, exist_ok=False)
    print(f"Train={len(train)} sentences; dev={len(dev)} sentences")
    gold_seq = [row[2] for row in dev]
    outcomes = []

    for condition in ("C1", "C2", "C3", "C4"):
        tr_feat, tr_y = vector_inputs(train, condition)
        dv_feat, _ = vector_inputs(dev, condition)
        vec = DictVectorizer(sparse=True)
        Xtr = vec.fit_transform(tr_feat)
        Xdv = vec.transform(dv_feat)
        feature_names = vec.get_feature_names_out()
        print(f"{condition}: {Xtr.shape[1]} encoded features")

        for weight_mode in args.class_weights:
            for depth in args.depths:
                clf = DecisionTreeClassifier(
                    criterion="entropy", max_depth=depth,
                    min_samples_leaf=10,
                    class_weight=None if weight_mode == "none" else "balanced",
                    random_state=args.seed)
                clf.fit(Xtr, tr_y)
                y_hat = clf.predict(Xdv).tolist()
                pred_seq = segment(y_hat, dev)
                scores = evaluate(gold_seq, pred_seq, repair=True)
                strict_scores = evaluate(gold_seq, pred_seq, repair=False)
                split_groups = Counter()
                for feature_idx in clf.tree_.feature:
                    if feature_idx >= 0:
                        name = str(feature_names[feature_idx])
                        split_groups[name.split("__", 1)[0]] += 1
                row = {
                    "condition": condition, "class_weight": weight_mode,
                    "requested_depth": depth,
                    "actual_depth": clf.get_depth(), "leaves": clf.get_n_leaves(),
                    "encoded_features": Xtr.shape[1],
                    "avg_path_length": round(float((clf.decision_path(Xdv).getnnz(axis=1)-1).mean()), 3),
                    "split_counts": json.dumps(dict(split_groups), sort_keys=True),
                    **scores,
                    "strict_precision": strict_scores["precision"],
                    "strict_recall": strict_scores["recall"],
                    "strict_f1": strict_scores["f1"],
                }
                outcomes.append(row)
                print(f"  weight={weight_mode:8s} depth={depth:2d} "
                      f"repaired-F1={scores['f1']:.3f} "
                      f"strict-F1={strict_scores['f1']:.3f} "
                      f"leaves={row['leaves']:3d} "
                      f"invalid-I={scores['invalid_I_rate']:.2%}")

    with (args.out / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(outcomes[0]))
        writer.writeheader()
        writer.writerows(outcomes)
    with (args.out / "run_config.json").open("w", encoding="utf-8") as f:
        json.dump({"train": str(args.train), "dev": str(args.dev),
                   "train_sentences": len(train), "dev_sentences": len(dev),
                   "n_train_arg": args.n_train, "n_dev_arg": args.n_dev,
                   "seed": args.seed, "depths": args.depths,
                   "class_weights": args.class_weights, "min_samples_leaf": 10,
                   "criterion": "entropy",
                   "metric": "IOB2-normalized exact-span micro F1; main=repair illegal I to B; strict also reported",
                   "strict_metric": "Raw illegal I starts dropped",
                   "label_repair": "Illegal predicted I-X -> B-X when no preceding B-X/I-X"},
                  f, ensure_ascii=False, indent=2)
    print(f"\nSaved: {args.out / 'summary.csv'}")
    print("No test split was accessed; all results are dev only.")


if __name__ == "__main__":
    main()
