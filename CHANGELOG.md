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
