# multi-seed analysis (h4_sensitivity) -- seeds [42, 43, 44], complete seeds: 3/3

## Per-cell results
| encoder | aggregator | mean over seeds of fold-mean QWK | SD over seeds | t-CI95 over seeds | NB CI95 over folds (seed-averaged) | legacy max-over-epochs mean | nested - legacy |
|---|---|---|---|---|---|---|---|
| UNI | ABMIL | 0.9364 | 0.0009 | [0.9343, 0.9385] | [0.9268, 0.9460] | 0.9429 | -0.0065 |
| UNI | DualBranch | 0.9390 | 0.0030 | [0.9316, 0.9463] | [0.9194, 0.9585] | 0.9459 | -0.0069 |
| UNI | SpatialMult | 0.9345 | 0.0052 | [0.9217, 0.9474] | [0.9229, 0.9462] | 0.9393 | -0.0048 |
| UNI | SpatialAdd | 0.9334 | 0.0034 | [0.9248, 0.9419] | [0.9164, 0.9504] | 0.9384 | -0.0050 |
| UNI | RetNet | 0.9488 | 0.0023 | [0.9431, 0.9546] | [0.9397, 0.9580] | 0.9533 | -0.0045 |
| UNI | SpatialMultRetNet | 0.9465 | 0.0005 | [0.9452, 0.9477] | [0.9399, 0.9530] | 0.9525 | -0.0060 |
| UNI2-h | ABMIL | 0.9359 | 0.0015 | [0.9321, 0.9398] | [0.9262, 0.9456] | 0.9421 | -0.0062 |
| UNI2-h | DualBranch | 0.9385 | 0.0019 | [0.9336, 0.9433] | [0.9276, 0.9493] | 0.9449 | -0.0064 |
| UNI2-h | SpatialMult | 0.9353 | 0.0020 | [0.9303, 0.9402] | [0.9223, 0.9482] | 0.9410 | -0.0057 |
| UNI2-h | SpatialAdd | 0.9389 | 0.0036 | [0.9299, 0.9479] | [0.9213, 0.9565] | 0.9427 | -0.0038 |
| UNI2-h | RetNet | 0.9444 | 0.0039 | [0.9346, 0.9542] | [0.9355, 0.9533] | 0.9493 | -0.0049 |
| UNI2-h | SpatialMultRetNet | 0.9437 | 0.0016 | [0.9397, 0.9477] | [0.9343, 0.9531] | 0.9499 | -0.0061 |

## Primary hypotheses
H1 RetNet - ABMIL (UNI v1): replicate-level n=15 mean +0.0124 sign-flip p=0.0001221; seed-averaged folds NB p=0.01255 CI [0.0044, 0.0204]; seed-level (n=3) p=0.02085
H2 encoder main effect (seed-averaged RM-ANOVA): F(1,4) = 0.025, p = 0.8823
H3 interaction (seed-averaged RM-ANOVA): F(5,20) = 1.885, p = 0.1421, partial eta^2 = 0.320
H3 replicate-level permutation (cells = enc x agg, 15 replicates = seed x fold, residuals permuted within replicate): p = 0.2595
H4 Kendall tau(PANDA cell means, TCGA cell means) = -0.485, p = 0.0311
Holm over the primary family: H1: raw 0.0125 -> adj 0.0502, H2: raw 0.8823 -> adj 0.8823, H3: raw 0.1421 -> adj 0.2843, H4: raw 0.0311 -> adj 0.0932

## Exploratory: all within-encoder pairs (seed-averaged folds; Holm within encoder)
| encoder | pair | mean | NB p | Holm | sign-flip p (replicates) |
|---|---|---|---|---|---|
| UNI | ABMIL - DualBranch | -0.0026 | 0.5796 | 1.0000 | 0.2418 |
| UNI | ABMIL - SpatialMult | +0.0019 | 0.4323 | 1.0000 | 0.595 |
| UNI | ABMIL - SpatialAdd | +0.0030 | 0.4296 | 1.0000 | 0.3739 |
| UNI | ABMIL - RetNet | -0.0124 | 0.0125 | 0.1505 | 0.0001221 |
| UNI | ABMIL - SpatialMultRetNet | -0.0101 | 0.0097 | 0.1359 | 0.0001221 |
| UNI | DualBranch - SpatialMult | +0.0044 | 0.2906 | 1.0000 | 0.2733 |
| UNI | DualBranch - SpatialAdd | +0.0056 | 0.3499 | 1.0000 | 0.1126 |
| UNI | DualBranch - RetNet | -0.0099 | 0.1323 | 1.0000 | 0.0004883 |
| UNI | DualBranch - SpatialMultRetNet | -0.0075 | 0.1927 | 1.0000 | 0.004089 |
| UNI | SpatialMult - SpatialAdd | +0.0012 | 0.7555 | 1.0000 | 0.734 |
| UNI | SpatialMult - RetNet | -0.0143 | 0.0071 | 0.1062 | 0.001099 |
| UNI | SpatialMult - SpatialMultRetNet | -0.0119 | 0.0112 | 0.1451 | 0.0002441 |
| UNI | SpatialAdd - RetNet | -0.0155 | 0.0480 | 0.5284 | 0.0001221 |
| UNI | SpatialAdd - SpatialMultRetNet | -0.0131 | 0.0723 | 0.7226 | 0.0001831 |
| UNI | RetNet - SpatialMultRetNet | +0.0024 | 0.3374 | 1.0000 | 0.1652 |
| UNI2-h | ABMIL - DualBranch | -0.0025 | 0.1197 | 1.0000 | 0.02448 |
| UNI2-h | ABMIL - SpatialMult | +0.0007 | 0.8903 | 1.0000 | 0.8397 |
| UNI2-h | ABMIL - SpatialAdd | -0.0030 | 0.6089 | 1.0000 | 0.314 |
| UNI2-h | ABMIL - RetNet | -0.0085 | 0.1632 | 1.0000 | 0.006287 |
| UNI2-h | ABMIL - SpatialMultRetNet | -0.0078 | 0.1533 | 1.0000 | 0.003723 |
| UNI2-h | DualBranch - SpatialMult | +0.0032 | 0.4309 | 1.0000 | 0.3492 |
| UNI2-h | DualBranch - SpatialAdd | -0.0004 | 0.9260 | 1.0000 | 0.8767 |
| UNI2-h | DualBranch - RetNet | -0.0060 | 0.3329 | 1.0000 | 0.04211 |
| UNI2-h | DualBranch - SpatialMultRetNet | -0.0052 | 0.2633 | 1.0000 | 0.01923 |
| UNI2-h | SpatialMult - SpatialAdd | -0.0036 | 0.2448 | 1.0000 | 0.2295 |
| UNI2-h | SpatialMult - RetNet | -0.0092 | 0.1357 | 1.0000 | 0.001099 |
| UNI2-h | SpatialMult - SpatialMultRetNet | -0.0084 | 0.0973 | 1.0000 | 0.02637 |
| UNI2-h | SpatialAdd - RetNet | -0.0055 | 0.4620 | 1.0000 | 0.1762 |
| UNI2-h | SpatialAdd - SpatialMultRetNet | -0.0048 | 0.3459 | 1.0000 | 0.1372 |
| UNI2-h | RetNet - SpatialMultRetNet | +0.0007 | 0.9056 | 1.0000 | 0.7976 |

## E17: nested-selected vs legacy max-over-epochs outer QWK (positive = legacy optimism)
mean optimism over all cells/folds/seeds: +0.0056 (SD 0.0037, n = 180)