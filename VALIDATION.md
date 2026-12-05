# Validation report

- PASS: Python syntax compilation for all nine active scripts and two archived copies.
- PASS: `bash -n run_steps.sh`.
- PASS: all eight experimental scripts' `--help` commands (using a temporary seqeval stand-in).
- PASS: renamed Step 06 source-hash references resolve to the active scripts; Step 07 source-hash set includes all required Step 06 source files and itself.
- PASS: matched-control model identifier for k=500, repeat 20 matches the existing DT naming convention.
- PASS: Step 07 synthetic smoke with installed scikit-learn and a temporary seqeval stand-in (149 features, 9 subsets, 9 labels, paired self-comparison zero). This is a pipeline sanity check, not real performance evidence.
- NOT RUN: actual CoNLL-2003 experiments, real seqeval integration, BERT inference, or Step 09 against completed real outputs. The generation environment has no CoNLL files, existing results, seqeval, or transformers. No stand-in is shipped in this package.

The legacy scripts are archival copies, not active code; their old paths are intentionally unchanged.

## scripts/ layout revision

- PASS: all nine active scripts parse with Python AST; the runner passes `bash -n`.
- PASS: Step 06/07 source references resolve relative to their script directory; Step 09 resolves source hashes under `scripts/` and records repository-relative paths.
- Full execution of the relocated pipeline against real data and final manifest remains unverified. Earlier smoke checks described above were performed before relocation.
