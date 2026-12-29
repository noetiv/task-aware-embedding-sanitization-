# Supplementary code: task-label retention and record linkage

A focused paper supplement for **Movielens-Adult**, **HealthLens** and **CardioLens**.

## Quick start: reproduce the paper tables

Python standard library only; no datasets, model downloads or GPU required:

```bash
python scripts/reproduce_tables.py
python -m unittest discover -s tests -p test_release_results.py -v
```

This rebuilds [the result summary tables](results/summary_tables.md) from [the supplied aggregate evidence](results/). It does not rerun training or privacy attacks.

## Main workflows

| Notebook | Purpose | Additional inputs |
|---|---|---|
| `notebooks/recommendation_healthlens.ipynb` | Corrected Movielens-Adult experiment and historical HealthLens use case | Independently acquired/prepared data and encoders |
| `notebooks/cardiolens_pipeline.ipynb` | CardioLens cohort preparation, embeddings and initial evaluation | Clinical sources and pretrained encoder |
| `notebooks/cardiolens_evaluation.ipynb` | Patient-disjoint size/seed evaluation with validation selection and calibrated attacks | Locally reconstructed artifact bundle and sanitizers |

For full workflows, install the package with `python -m pip install -e .` and select that environment as the notebook kernel. Notebook outputs and local identifying paths are removed. Experiment notebooks cannot run against excluded private data simply by downloading this supplement. See [REPRODUCING.md](REPRODUCING.md).

## Package layout

- `src/embedding_privacy/`: artifact handling, sanitizer/evaluation implementation and reporting.
- `src/cardiolens/`: CardioLens preparation and cohort-analysis helpers.
- `notebooks/`: three experiment workflows with descriptive names.
- `data/`: local input location, excluded from the supplement.
- `results/`: final aggregate tables and run settings, with no patient rows or embedding vectors.
- `scripts/reproduce_tables.py`: one-command aggregate reproduction.
- `tests/`: aggregate-evidence checks and isolated numerical/implementation tests.

Detailed CardioLens tables are consolidated by type with original filename, run, seed, training size and condition retained. Numerical values are unchanged. Earlier and corrected protocols must not be pooled. Utility is label retention in the corrected recommendation and CardioLens experiments.

## Citation and supporting information

[Data availability](DATA_AVAILABILITY.md), [environment](ENVIRONMENT.md), [release notes](RELEASE_NOTES.md), and [license status](LICENSE_STATUS.md) document scope and limitations. Author names and emails are in [AUTHORS.md](AUTHORS.md), and citation metadata is in [CITATION.cff](CITATION.cff).
