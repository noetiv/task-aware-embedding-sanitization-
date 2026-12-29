# Data availability and exclusions

This release distributes research code, documentation and aggregate experimental outputs. Aggregate CSVs are result tables, not copies of source patient or interaction datasets.

## Source data

- MovieLens: https://grouplens.org/datasets/movielens/32m/
- Adult: https://archive.ics.uci.edu/dataset/2/adult
- CheXmask annotations: https://physionet.org/content/chexmask-cxr-segmentation-data/1.0.0/
- CheXpert and demographic source pointers are recorded in [the source notes](src/cardiolens/sources.md).
- HealthLens is the study's constructed small medical benchmark. Its original patient/context rows are excluded; aggregate historical results are in `results/healthlens.csv`. This package does not claim that those rows can be reconstructed from the result table.

Users must obtain source data from the respective providers and follow their access and reuse terms. This package does not grant additional rights over third-party data or pretrained models.

## Excluded artifacts

Original or joined patient-level tables; original demographic and clinical-label source CSVs; identity mappings; per-record metadata; raw and sanitized embedding arrays; cached model files; sanitizer checkpoints; local credentials; internal Git/configuration directories; and the exhaustive internal appendix's patient-level previews.

All copied notebooks have outputs, attachments, execution counts and execution metadata removed. The public appendix contains aggregate result tables and profiling summaries only. Original local result files remain unchanged.

Manifests refer to some excluded local artifacts by generic path and/or checksum for provenance. A checksum is not access to that artifact. Model weights and encoders are not distributed here.
