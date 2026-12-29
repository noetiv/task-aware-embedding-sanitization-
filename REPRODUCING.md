# Reproduction guide

## 1. Reproduce the reported aggregate tables

From the package root:

```bash
python scripts/reproduce_tables.py
python -m unittest discover -s tests -p test_release_results.py -v
```

Both commands use the standard library only. The first replaces `results/summary_tables.md`. The tests verify benchmark values, failed-selection reporting and consolidation integrity. Final evidence and generated summary tables are in `results/`. The manuscript and paper narrative documents are not included.

The included runs are Movielens-Adult `59b34b114c8d2bb1`, historical HealthLens, earlier CardioLens `420b78131a842d8bd124` (1500-patient gallery), and corrected CardioLens `ae6e29b13390f660e5b5` (1000-patient gallery). Detailed corrected outputs are concatenated by type without changing original values. Each row retains its source filename. The public appendix uses S-table numbers instead of the internal exhaustive appendix's historical numbering.

## 2. Run isolated implementation tests

Install the package from its root using `python -m pip install -e .`, choosing a suitable CPU/CUDA PyTorch build. This exposes the modules in `src/`. Then:

```bash
python -m unittest discover -s tests -v
```

These tests cover generated fixtures and isolated numerical helpers. They do not reconstruct private clinical data or repeat the complete experiments.

## 3. Reproduce experiments from independently obtained inputs

1. Obtain the data under provider terms; see DATA_AVAILABILITY.md.
2. For `notebooks/recommendation_healthlens.ipynb`, prepare the required HealthLens and MovieLens/fused input tables under `data/healthlens/` and `data/movielens/`, respectively. The constructed demographics are synthetic benchmark associations. Their original patient/user rows are excluded.
3. For `notebooks/cardiolens_pipeline.ipynb`, acquire the source annotations, demographic table and clinical-label tables, then run its preparation/encoding workflow. Required filenames include `CheXpert.csv`, `CHEXPERT DEMO.csv`, `train_cheXbert.csv` and `train_visualCheXbert.csv` under `data/cardiolens/`.
4. Construct the local raw embedding bundle using `embedding_privacy.artifacts.export_bundle` or the explicit local cache migration adapter. Preserve entity-disjoint cohorts and exact row/array ordering.
5. The evaluation notebook defaults `RUN_EVALUATION=False` and retains frozen-only behavior for the original workflow. Original weights are excluded. For a fresh locally reconstructed study, use `EvaluationSession(..., frozen_only=False)` to fit new sanitizers before evaluation. New evaluation outputs belong in `local_runs/` rather than the supplied results.
6. Preserve new manifests, environment versions and identifiers. Aggregate result tables cannot recreate original embeddings or weights. Do not assign the published run ID to a new run.

Exact full reproduction is conditional on access to all original inputs and preprocessing. Complete historical dependency versions and the encoder revision were not locked; `main` appears in the saved encoder configuration. The package therefore supports exact reproduction of aggregate tables and source-level reconstruction of experiments, not a promise of bitwise-identical retraining.

The three main notebooks preserve the original workflow distinction. Archived exploratory notebooks and formula-scaling analyses are intentionally not part of this paper supplement.

The package has one software version in `pyproject.toml`; original run IDs and internal hashing namespaces are retained as provenance, not separate public software versions. The `sanitizer_reference.py` module retains the original frozen producer byte-for-byte, with a descriptive filename.
