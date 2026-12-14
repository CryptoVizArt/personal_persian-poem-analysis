# Stylometry pilot 001
Run https://github.com/CryptoVizArt/personal_persian-poem-analysis/actions/runs/49259492750 (success; five tests passed).
285 balanced four-line candidates; 95 per label. After exact dedup: Attar 2272, Hafez 95, Khayyam 385; five within-label duplicates removed.
Function words: 28 features, balanced accuracy .3859649, PCA first two variance .1184482, ARI -.0027115.
Combined: 2528 features, balanced accuracy .5929825, PCA first two variance .0201851, ARI .0043030. Confusion matrix rows and columns Attar, Hafez, Khayyam: [[66,20,9],[19,42,34],[10,24,61]].
Combined fold scores: .578947, .578947, .596491, .701754, .508772.
No authentication claim. Four-line form is not verified, near variants and edition/topic confounds remain. ResourceWarning for file handles and SciPy solver option warnings; run succeeded. Raw corpus not retained.
