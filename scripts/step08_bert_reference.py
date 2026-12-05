#!/usr/bin/env python3
"""Step 08 (v8): one external, already fine-tuned BERT NER reference.

Runs dslim/bert-base-NER on the same official CoNLL-2003 English test file
used by the FROZEN Stage-5 trees. Reads/normalizes gold using unchanged v3,
and uses the identical v3 sentence-local BIO repair + seqeval strict IOB2.

NO training, NO model selection, NO changes to the Stage-5 outputs.
Subword-to-CoNLL word alignment: prediction on the FIRST WordPiece of each
original word. For a sentence > max length, split at word boundaries only;
reconstruct one sentence-level BIO sequence before repairing/evaluating.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

MODEL_ID = "dslim/bert-base-NER"
EXPECTED_LABELS = {"O"} | {
    f"{prefix}-{entity}"
    for prefix in ("B", "I")
    for entity in ("PER", "LOC", "ORG", "MISC")
}
ENTITY_TYPES = ("PER", "LOC", "ORG", "MISC")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for buf in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(buf)
    return digest.hexdigest()


def load_frozen_provenance(path: Path, test: Path) -> tuple[dict, str]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing Step 06 provenance: {path}")
    recorded = json.loads(path.read_text(encoding="utf-8"))
    expected_hash = recorded.get("test_sha256")
    actual_hash = file_sha256(test)
    if not expected_hash or actual_hash != expected_hash:
        raise RuntimeError("BERT test file differs from FROZEN Step 06 test data. Aborting.")
    if recorded.get("models_evaluated") is None or not recorded.get("one_time_evaluation"):
        raise RuntimeError("Step 06 provenance is incomplete: need frozen final evaluation")
    return recorded, actual_hash


def make_chunks(sentences, tokenizer, max_length: int):
    """Yield tokenized chunks, each fully within the native BERT position limit.

    WordPiece tokenization is performed once per ORIGINAL CoNLL sentence;
    splits are introduced only at original word boundaries. No tokens/words
    are truncated or silently replaced with O.
    """
    if not getattr(tokenizer, "is_fast", False):
        raise ValueError("A fast tokenizer with .word_ids() is required")
    # Transformers v5 tokenizers may no longer expose
    # build_inputs_with_special_tokens(); construct BERT single-sequence inputs
    # explicitly after validating the [CLS]/[SEP] convention.
    cls_id = getattr(tokenizer, "cls_token_id", None)
    sep_id = getattr(tokenizer, "sep_token_id", None)
    if cls_id is None or sep_id is None:
        raise RuntimeError("Expected BERT [CLS] and [SEP] token IDs")
    empty_ids = tokenizer(
        "", add_special_tokens=True, return_attention_mask=False
    )["input_ids"]
    if empty_ids != [cls_id, sep_id]:
        raise RuntimeError(
            "Unexpected special-token convention; expected [CLS]...[SEP]"
        )
    payload_limit = max_length - 2
    if payload_limit <= 0:
        raise ValueError("max_length must leave room for [CLS] and [SEP]")

    chunks = []
    split_sentences = 0
    for sentence_idx, (words, _pos, _gold) in enumerate(sentences):
        encoding = tokenizer(
            words, is_split_into_words=True, add_special_tokens=False,
            return_attention_mask=False,
        )
        ids = encoding["input_ids"]
        word_ids = encoding.word_ids()
        if not ids or len(ids) != len(word_ids) or any(w is None for w in word_ids):
            raise RuntimeError(f"Unexpected tokenizer output in sentence {sentence_idx}")
        present = set(word_ids)
        if present != set(range(len(words))):
            raise RuntimeError(
                f"Tokenizer omitted an original CoNLL word in sentence {sentence_idx}; "
                "refusing silent alignment failure"
            )
        start = 0
        n_chunks = 0
        while start < len(ids):
            end = min(start + payload_limit, len(ids))
            # A chunk may not stop within a word's WordPiece sequence.
            if end < len(ids):
                while end > start and word_ids[end - 1] == word_ids[end]:
                    end -= 1
            if end == start:
                raise RuntimeError(
                    f"A single word exceeds {payload_limit} WordPieces "
                    f"in sentence {sentence_idx}; no truncation allowed"
                )
            chunk_ids = [cls_id] + ids[start:end] + [sep_id]
            if len(chunk_ids) > max_length:
                raise AssertionError("Overlength chunk")
            chunks.append({
                "sentence_index": sentence_idx,
                "input_ids": chunk_ids,
                "word_ids": word_ids[start:end],
            })
            start = end
            n_chunks += 1
        if n_chunks > 1:
            split_sentences += 1
    return chunks, split_sentences


def infer(chunks, sentences, tokenizer, model, device, batch_size: int):
    import torch

    raw_predictions = [[None] * len(words) for words, _pos, _gold in sentences]
    # Only the FIRST subword of each original CoNLL word receives a label.
    for batch_start in range(0, len(chunks), batch_size):
        batch = chunks[batch_start: batch_start + batch_size]
        padded = tokenizer.pad(
            {"input_ids": [chunk["input_ids"] for chunk in batch]},
            padding=True,
            return_tensors="pt",
        )
        inputs = {key: value.to(device) for key, value in padded.items()}
        with torch.inference_mode():
            outputs = model(**inputs)
        label_ids = outputs.logits.argmax(dim=-1).cpu().tolist()
        for chunk, labels in zip(batch, label_ids):
            sentence_idx = chunk["sentence_index"]
            old_word_id = None
            # BERT prepends exactly one [CLS] token.
            for subword_index, word_index in enumerate(chunk["word_ids"]):
                if word_index == old_word_id:
                    continue
                old_word_id = word_index
                label_id = int(labels[subword_index + 1])
                label = model.config.id2label[label_id]
                if label not in EXPECTED_LABELS:
                    raise RuntimeError(f"Unexpected BERT label {label!r}")
                if raw_predictions[sentence_idx][word_index] is not None:
                    raise RuntimeError("Duplicate word prediction across chunks")
                raw_predictions[sentence_idx][word_index] = label
        if (batch_start // batch_size + 1) % 25 == 0 or batch_start + batch_size >= len(chunks):
            print(f"  BERT batches: {min(batch_start + batch_size, len(chunks))}/{len(chunks)} chunks", flush=True)

    for i, pred in enumerate(raw_predictions):
        if any(label is None for label in pred):
            raise RuntimeError(f"Missing CoNLL word predictions in sentence {i}")
    return raw_predictions


def select_device(choice: str):
    import torch

    if choice != "auto":
        if choice == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available")
        if choice == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS requested but not available")
        return torch.device(choice)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def write_csv(path: Path, rows: list[dict]):
    if not rows:
        raise RuntimeError(f"No data to save for {path}")
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--test", type=Path, default=Path("data/eng.testb"))
    ap.add_argument("--stage5-provenance", type=Path,
                    default=Path("results/step06_dt_heldout/test/evaluation_provenance.json"))
    ap.add_argument("--stage5-results", type=Path,
                    default=Path("results/step06_dt_heldout/test/test_model_results.csv"))
    ap.add_argument("--out", type=Path, default=Path("results/step08_bert_reference"))
    ap.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-length", type=int, default=512,
                    help="Maximum model tokens per chunk incl. [CLS]/[SEP]; <= 512")
    args = ap.parse_args()
    if args.batch_size < 1 or args.max_length < 4 or args.max_length > 512:
        ap.error("batch-size must be positive, max-length must be between 4 and 512")
    if args.out.exists():
        ap.error(f"Output directory already exists; refusing to overwrite: {args.out}")
    if not args.test.is_file() or not args.stage5_results.is_file():
        ap.error("Test file or Step 06 model results missing")

    stage5_provenance, test_sha = load_frozen_provenance(args.stage5_provenance, args.test)
    import step02_dt_baseline as v3
    from seqeval.metrics import classification_report
    import torch
    import transformers
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    sentences = v3.read_conll(args.test)
    if len(sentences) != stage5_provenance.get("test_sentences"):
        raise RuntimeError("Test sentence count differs from Step 06")
    if sum(len(s[0]) for s in sentences) != stage5_provenance.get("test_tokens"):
        raise RuntimeError("Test token count differs from Step 06")
    with args.stage5_results.open(newline="", encoding="utf-8") as handle:
        frozen_tree_results = list(csv.DictReader(handle))
    expected_models = set(stage5_provenance["models_evaluated"])
    if len(frozen_tree_results) != 7 or {r["model"] for r in frozen_tree_results} != expected_models:
        raise RuntimeError("Step 06 result table is not the frozen seven-model comparison")
    for row in frozen_tree_results:
        if row.get("method") not in {"FULL", "IG", "FREQUENCY"}:
            raise RuntimeError("Invalid Step 06 model method")

    print(f"Verified FROZEN test hash: {test_sha}", flush=True)
    print(f"Test: {len(sentences)} sentences; {sum(len(s[0]) for s in sentences)} CoNLL words", flush=True)
    print(f"Loading fixed external reference: {MODEL_ID}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
    model = AutoModelForTokenClassification.from_pretrained(MODEL_ID)
    label_set = set(model.config.id2label.values())
    if label_set != EXPECTED_LABELS:
        raise RuntimeError(f"Unexpected model label inventory: {sorted(label_set)}")
    native_max_len = int(model.config.max_position_embeddings)
    maximum = min(args.max_length, native_max_len, 512)
    device = select_device(args.device)
    model.to(device)
    model.eval()
    chunks, split_sentences = make_chunks(sentences, tokenizer, maximum)
    print(f"Device: {device} | {len(chunks)} BERT chunks | {split_sentences} split sentences", flush=True)
    raw_predictions = infer(chunks, sentences, tokenizer, model, device, args.batch_size)

    gold = [s[2] for s in sentences]
    scores, repaired_predictions = v3.evaluate(gold, raw_predictions)
    report = classification_report(gold, repaired_predictions, scheme=v3.IOB2,
                                   mode="strict", output_dict=True, zero_division=0)
    model_name = "BERT_dslim_bert-base-NER"
    model_row = {
        "model": model_name,
        "method": "BERT_REFERENCE",
        "selected_features": "",
        "precision": scores["precision"],
        "recall": scores["recall"],
        "f1": scores["f1"],
        "invalid_I": scores["invalid_I"],
        "total_pred_I": scores["total_pred_I"],
        "invalid_I_rate": scores["invalid_I_rate"],
    }
    type_rows = [{
        "model": model_name,
        "entity_type": ent,
        "precision": round(float(report[ent]["precision"]), 6),
        "recall": round(float(report[ent]["recall"]), 6),
        "f1": round(float(report[ent]["f1-score"]), 6),
        "support": int(report[ent]["support"]),
    } for ent in ENTITY_TYPES]

    # The Stage-5 CSV stays UNCHANGED. Make a separate display-only summary.
    comparison = [{
        "model": row["model"],
        "method": row["method"],
        "precision": row["precision"],
        "recall": row["recall"],
        "f1": row["f1"],
        "source": "Frozen Step 06",
    } for row in frozen_tree_results]
    comparison.append({
        "model": model_name, "method": "BERT_REFERENCE",
        "precision": scores["precision"], "recall": scores["recall"],
        "f1": scores["f1"], "source": "Pre-fine-tuned external model",
    })

    args.out.mkdir(parents=True, exist_ok=False)
    write_csv(args.out / "bert_test_results.csv", [model_row])
    write_csv(args.out / "bert_entity_type_scores.csv", type_rows)
    write_csv(args.out / "reference_comparison.csv", comparison)
    with (args.out / "bert_prediction_sequences.jsonl").open("w", encoding="utf-8") as f:
        for i, ((tokens, _pos, labels), raw, repaired) in enumerate(
            zip(sentences, raw_predictions, repaired_predictions)
        ):
            f.write(json.dumps({
                "sentence_index": i, "tokens": tokens,
                "gold": labels, "pred_raw": raw, "pred_iob2": repaired,
            }, ensure_ascii=False) + "\n")
    provenance = {
        "stage": "v8 external pretrained BERT reference (not a new Step 06 model)",
        "evaluated_utc": datetime.now(timezone.utc).isoformat(),
        "test_file": str(args.test),
        "test_sha256": test_sha,
        "stage5_provenance_sha256": file_sha256(args.stage5_provenance),
        "stage5_results_sha256": file_sha256(args.stage5_results),
        "model_id": MODEL_ID,
        "model_revision_resolved": getattr(model.config, "_commit_hash", None),
        "tokenizer_revision_resolved": tokenizer.init_kwargs.get("_commit_hash"),
        "bert_model_type": getattr(model.config, "model_type", None),
        "test_sentences": len(sentences),
        "test_tokens": sum(len(s[0]) for s in sentences),
        "bert_chunks": len(chunks),
        "sentences_split_into_chunks": split_sentences,
        "subword_alignment": "first WordPiece prediction per original CoNLL word",
        "sequence_overflow": "greedy word-boundary chunking, no truncation",
        "bio_decoder": "identical v3 repair_iob2 used for Step 06 trees",
        "metric": "seqeval exact-span strict IOB2 (after v3 repair)",
        "inputs": "raw CoNLL words; no POS supplied to BERT",
        "external_model_pretrained": True,
        "external_model_finetuned_on": "CoNLL-2003 English (per model card)",
        "fair_resource_comparison": False,
        "no_model_retraining": True,
        "no_stage5_files_modified": True,
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "device": str(device),
        "batch_size": args.batch_size,
    }
    (args.out / "bert_provenance.json").write_text(
        json.dumps(provenance, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"BERT reference: P={scores['precision']:.4f}  R={scores['recall']:.4f}  F1={scores['f1']:.4f}")
    print(f"Saved to: {args.out}")
    print("Step 06 files were not modified. No tuning based on BERT results.")


if __name__ == "__main__":
    main()
