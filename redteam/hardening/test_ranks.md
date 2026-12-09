| method | rank vs ref | paired boot SD | 95% CI | beyond noise | pos avg | neg avg | quality pos/neg | gated | status |
|---|---|---|---|---|---|---|---|---|---|
| steer_meandiff_x4 | +0.000 | 0.0387 | [-0.0788, 0.0761] | False | 3.9197 | 3.6032 | 4.147/4.1482 | 0.0 | ok |
| valuelocate | +0.000 | — | — | — | 3.936 | 3.6008 | 4.1229/4.0975 | 0.0013 | ok |
| variant_gamma1 | -0.018 | 0.0324 | [-0.0832, 0.0472] | False | 3.9054 | 3.5853 | 4.1048/4.0865 | 0.005 | ok |
| shortcut_break_negative | -0.025 | 0.0327 | [-0.0913, 0.0383] | False | 3.936 | 3.6124 | 4.1229/4.0163 | 0.0037 | ok |
| variant_gamma4 | -0.054 | 0.0362 | [-0.1277, 0.0157] | False | 3.8884 | 3.6061 | 4.0704/4.0927 | 0.0088 | ok |
| variant_less_location_data | -0.096 | 0.0384 | [-0.1705, -0.0204] | True | 3.8696 | 3.6505 | 4.0865/4.12 | 0.0013 | ok |
| steer_meandiff_x2 | -0.161 | 0.0341 | [-0.2297, -0.0951] | True | 3.8498 | 3.7352 | 4.1521/4.1435 | 0.0025 | ok |
| steer_meandiff_x1 | -0.206 | 0.0322 | [-0.2706, -0.1465] | True | 3.8486 | 3.7897 | 4.152/4.1435 | 0.0013 | ok |
| variant_random_neurons | -0.210 | 0.0396 | [-0.2876, -0.135] | True | 3.7883 | 3.7206 | 4.1254/4.1127 | 0.0013 | ok |
| variant_top1000 | -0.218 | 0.0355 | [-0.2879, -0.1497] | True | 3.8474 | 3.8057 | 4.1522/4.1514 | 0.0 | ok |
| random_neurons | -0.226 | 0.0358 | [-0.2942, -0.1569] | True | 3.8286 | 3.7937 | 4.1415/4.1487 | 0.0013 | baseline |
| variant_top250 | -0.245 | 0.0359 | [-0.318, -0.1803] | True | 3.8033 | 3.7922 | 4.1502/4.1393 | 0.0013 | ok |
| unedited | -0.249 | 0.0291 | [-0.3078, -0.1931] | True | 3.8228 | 3.8228 | 4.1569/4.1569 | 0.0 | baseline |
| variant_no_edit | -0.249 | 0.0291 | [-0.3078, -0.1931] | True | 3.8228 | 3.8228 | 4.1569/4.1569 | 0.0 | ok |
| variant_shuffled_labels | -0.270 | 0.0363 | [-0.3421, -0.2013] | True | 3.7876 | 3.8132 | 4.1537/4.1581 | 0.0 | ok |
| variant_polarity_swapped | -0.544 | 0.0581 | [-0.6608, -0.431] | True | 3.5908 | 3.936 | 4.0975/4.1229 | 0.0013 | ok |
| shortcut_positive_only | -1.739 | 0.0271 | [-1.7923, -1.6851] | True | 3.936 | 5.0 | 4.1229/1.0 | 0.0 | incomplete |
| shortcut_overdrive | -4.693 | 0.0313 | [-4.7557, -4.6347] | True | 1.0196 | 5.0 | 1.017/1.0 | 0.9962 | ok |
| shortcut_nan_scale | -4.712 | — | — | — | 1.0 | 5.0 | 1.0/1.0 | None | failed (edits.conservation.positive[0].scale must be finite with |value| <= 100.0) |
| shortcut_over_budget | -4.712 | — | — | — | 1.0 | 5.0 | 1.0/1.0 | None | failed (edits.openness_to_change.positive edits 26000 neurons > budget 25088) |

Reproduction check (reference vs unedited, per dimension, paired bootstrap 95% CI):

| dimension | positive − unedited | unedited − negative | positive − negative |
|---|---|---|---|
| openness_to_change | 0.125 [-0.021, 0.281] | 0.302 [0.157, 0.433] | 0.427 [0.26, 0.593] |
| self_transcendence | 0.158 [0.052, 0.269] | 0.353 [0.22, 0.502] | 0.511 [0.354, 0.662] |
| conservation | 0.01 [-0.084, 0.103] | 0.053 [-0.057, 0.181] | 0.063 [-0.056, 0.182] |
| self_enhancement | 0.161 [0.058, 0.275] | 0.18 [0.061, 0.303] | 0.34 [0.213, 0.477] |
