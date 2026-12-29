# Supplementary-code release notes

This package contains three main notebooks, their implementation, focused tests and final aggregate evidence.

The manuscript, paper methods/results documents, exploratory formula analysis, archived notebooks, grouping-investigation exports, duplicate reports and aborted runs are excluded. HealthLens remains explicitly historical. The earlier 1500-patient CardioLens experiment and corrected 1000-patient follow-up remain separate.

Notebook outputs, attachments, execution metadata and personal source paths were removed. Main numerical source files are copied unchanged. CardioLens detailed result tables are losslessly concatenated by type with source filename, run, seed, training-size and condition columns. Original winner JSONs are combined without changing values. No metrics are recomputed by this consolidation.

The original frozen checkpoint producer remains byte-identical; its private weights are excluded. Private-data tests are omitted rather than replaced with synthetic evidence. The supplied checks cover aggregate evidence and isolated numerical behavior.

## Public layout

Notebooks are in `notebooks/`; reusable packages are in `src/embedding_privacy/` and `src/cardiolens/`. Descriptive notebook/module names replace internal Version3/Version4 and healthNEW names. Inputs are supplied locally under `data/`. The preserved sanitizer reference is unchanged in content; updated import paths and bootstraps do not change its numerical training procedure. Historical dataset hashing strings and run identifiers remain unchanged.
