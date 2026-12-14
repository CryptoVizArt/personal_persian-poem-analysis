# Phase 7 — Preliminary historical validation (2026-12-14)

Status: historical validation not yet executed. Prior results are source-label discrimination, not authentication.

| Pair | Repeated grouped balanced accuracy (combined features) |
|---|---:|
| Attar / Khayyam | 85.97% |
| Attar / Hafez | 70.74% |
| Hafez / Khayyam | 65.47% |

Selected observations from the earlier anomaly screening:
- Ganjoor 1243 (Khayyam): anomaly consensus 1.00; reported shared attribution to Attar, candidate parallel https://ganjoor.net/attar/mokhtarname/bb24/sh39; independent textual verification required.
- Ganjoor 145651: 0.9134, in Mirafzali's asil collection, https://ganjoor.net/khayyam/mirafzali/asil/sh5.
- Ganjoor 145661: 0.9027, in Mirafzali's asil collection, https://ganjoor.net/khayyam/mirafzali/asil/sh15.
- Ganjoor 145707: 0.9324, in Mirafzali's mohtamal collection.

These selected observations cannot establish precision, sensitivity, AUC, statistical significance, or authorship. Historical source labels are scholarly judgments, not ground truth. Unlabelled poems must not be treated as rejected. Phase 7 will use fixed prior anomaly scores, grouped text families, explicit label conflicts and coverage reporting. No numerical historical agreement is claimed yet.
