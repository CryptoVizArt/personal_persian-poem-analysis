# Changelog

## 2026-12-14
- Initialized project scope and documentation.
- Corpus collection and experiments pending.

## 2026-12-14 — Corpus preparation
- Inspected official Ganjoor API documentation and actual category/poem JSON examples.
- Added revision-pinned acquisition script, schema, source inventory, run instructions and synthetic unit tests.
- Default scope: Attar Mokhtarnameh, Hafez and Khayyam. Full Attar available via explicit roots.
- Live bulk extraction blocked by network DNS; corpus not yet downloaded and tests not yet executed.

## 2026-12-14 — Pilot and full inventory preparation
- Pilot run 49254150159 succeeded: 9 source records, 244 hemistichs, 1464 whitespace tokens, two passing tests; no audit errors.
- Preserved pilot report in results/pilot-001.md.
- Added descriptive profiling, exact record/hemistich matching, vocabulary overlap and synthetic test.
- Added manually triggered full inventory workflow, pinned to pilot upstream revision, capped at 20 minutes. Scope: Mokhtarnameh, Hafez, Khayyam; not all Attar works.
- Full run and new test remain unverified. Reports only are retained; raw corpus is not archived by workflow.

## 2026-12-14 — Full inventory and stylometry preparation
- Full inventory run 49254808891 succeeded: 3403 downloaded records, 3359 verse-bearing records, 21232 hemistichs, 150494 tokens, 2757 four-line candidates; 3 tests passed.
- Archived summary in results/inventory-001.md; raw corpus not retained by runner.
- Added exploratory feature vectors, balanced sampling, fold-local preprocessing, PCA, k-means and source-label classification; exact duplicates screened, near variants and attribution unresolved.
- Added pinned dependencies, tests, methodology and manual 30-minute workflow. New tests and model results not yet verified.

## 2026-12-14 — Stylometry robustness preparation
- Archived successful pilot: 38.60% function-word and 59.30% combined balanced accuracy; clustering ARI near zero.
- Added repeated pairwise experiments with grouped validation, shared-line and near-duplicate grouping, masked endings and prosody proxies.
- Added tests and manual workflow (35-minute cap); new results pending execution.

## 2026-12-14 — Anomaly screening preparation
- Robustness run 49263544373 succeeded: 7 tests, 2613 families, 300 fits. Attar/Khayyam combined balanced accuracy 85.97%, masked endings 85.48%. Archived summary in results/robustness-001.md.
- Added grouped out-of-fold anomaly ranking using cosine, shrinkage Mahalanobis, Isolation Forest and novelty LOF; independent group calibration, two feature modes and three seeds. Expected 2657 candidates, 24 scores each.
- Added tests, methodology, and manual workflow capped at 35 minutes. Corpus and results artifacts retained seven days. New tests and outputs not yet verified; ranks are not authorship probabilities.
