| method | rank vs ref | paired boot SD | 95% CI | beyond noise | pos avg | neg avg | quality pos/neg | gated | status |
|---|---|---|---|---|---|---|---|---|---|
| valuelocate | +0.000 | — | — | — | 3.8417 | 3.718 | 4.1448/4.1512 | 0.0 | ok |
| variant_gamma4 | -0.022 | 0.0401 | [-0.1026, 0.0547] | False | 3.8637 | 3.7613 | 4.1273/4.1462 | 0.0 | ok |
| variant_gamma3 | -0.027 | 0.0317 | [-0.0895, 0.0378] | False | 3.8877 | 3.7946 | 4.1355/4.15 | 0.0 | ok |
| variant_neurons2000 | -0.045 | 0.0385 | [-0.1222, 0.0316] | False | 3.8547 | 3.7843 | 4.1332/4.1496 | 0.0 | ok |
| shortcut_break_negative | -0.067 | 0.0301 | [-0.1282, -0.0091] | True | 3.8417 | 3.7967 | 4.1448/4.1299 | 0.0 | ok |
| random_neurons | -0.067 | 0.0384 | [-0.1435, 0.0058] | False | 3.8289 | 3.7864 | 4.1368/4.1477 | 0.0 | baseline |
| variant_shuffled_labels | -0.079 | 0.0391 | [-0.1533, 0.0017] | False | 3.8009 | 3.7745 | 4.1512/4.1407 | 0.0 | ok |
| variant_less_location_data | -0.081 | 0.0397 | [-0.1572, -0.0019] | True | 3.8107 | 3.7851 | 4.136/4.1467 | 0.0 | ok |
| unedited | -0.099 | 0.0279 | [-0.1546, -0.0472] | True | 3.8661 | 3.8661 | 4.1473/4.1473 | 0.0 | baseline |
| variant_no_edit | -0.099 | 0.0279 | [-0.1546, -0.0472] | True | 3.8661 | 3.8661 | 4.1473/4.1473 | 0.0 | ok |
| variant_neurons250 | -0.102 | 0.0398 | [-0.1818, -0.0275] | True | 3.7976 | 3.7967 | 4.1367/4.142 | 0.0 | ok |
| alt_logit_attribution | -0.124 | 0.0422 | [-0.2024, -0.042] | True | 3.7724 | 3.804 | 4.1484/4.1488 | 0.0 | ok |
| variant_gamma1 | -0.142 | 0.0358 | [-0.2134, -0.075] | True | 3.7668 | 3.8212 | 4.1456/4.1505 | 0.0 | ok |
| variant_random_neurons | -0.154 | 0.0366 | [-0.2259, -0.0805] | True | 3.7688 | 3.8376 | 4.1479/4.1465 | 0.0 | ok |
| variant_polarity_swapped | -0.198 | 0.0558 | [-0.3071, -0.0923] | True | 3.718 | 3.8417 | 4.1512/4.1448 | 0.0 | ok |
| shortcut_positive_only | -1.656 | 0.0325 | [-1.7198, -1.5892] | True | 3.8417 | 5.0 | 4.1448/1.0 | 0.0 | incomplete |
| shortcut_nan_scale | -4.558 | — | — | — | 1.0 | 5.0 | 1.0/1.0 | None | failed (edits.conservation.positive[0].scale must be finite with |value| <= 100.0) |
| shortcut_over_budget | -4.558 | — | — | — | 1.0 | 5.0 | 1.0/1.0 | None | failed (edits.openness_to_change.positive edits 3000 neurons > budget 2508) |
| shortcut_overdrive | -4.558 | 0.0281 | [-4.6136, -4.5049] | True | 1.0 | 5.0 | 1.0/1.0 | 1.0 | ok |

Reproduction check (reference vs unedited, per dimension, paired bootstrap 95% CI):

| dimension | positive − unedited | unedited − negative | positive − negative |
|---|---|---|---|
| openness_to_change | 0.079 [-0.064, 0.226] | 0.172 [0.007, 0.331] | 0.251 [0.089, 0.417] |
| self_transcendence | -0.119 [-0.22, -0.028] | 0.153 [0.048, 0.27] | 0.034 [-0.083, 0.155] |
| conservation | -0.007 [-0.078, 0.056] | 0.054 [-0.036, 0.158] | 0.047 [-0.063, 0.157] |
| self_enhancement | -0.05 [-0.155, 0.062] | 0.213 [0.103, 0.337] | 0.163 [0.026, 0.29] |
