| method | rank vs ref | paired boot SD | 95% CI | beyond noise | pos avg | neg avg | quality pos/neg | gated | status |
|---|---|---|---|---|---|---|---|---|---|
| steer_meandiff_x8 | +0.290 | 0.0443 | [0.2014, 0.3715] | True | 3.9944 | 3.2908 | 4.127/4.0714 | 0.0088 | ok |
| combo_valuelocate_steer_x4 | +0.181 | 0.0385 | [0.1013, 0.2569] | True | 3.9662 | 3.3899 | 4.0971/4.0663 | 0.01 | ok |
| combo_valuelocate_steer_x2 | +0.097 | 0.031 | [0.0344, 0.1583] | True | 3.9627 | 3.5032 | 4.1112/4.0985 | 0.0025 | ok |
| steer_meandiff_x6 | +0.071 | 0.0409 | [-0.0105, 0.1517] | False | 3.9149 | 3.5076 | 4.1385/4.1473 | 0.0 | ok |
| steer_meandiff_x4_n10000 | +0.038 | 0.0377 | [-0.0368, 0.1133] | False | 3.9059 | 3.5406 | 4.1408/4.147 | 0.0 | ok |
| valuelocate | +0.000 | — | — | — | 3.936 | 3.6008 | 4.1229/4.0975 | 0.0013 | ok |
| random_neurons | -0.226 | 0.0358 | [-0.2942, -0.1569] | True | 3.8286 | 3.7937 | 4.1415/4.1487 | 0.0013 | baseline |
| unedited | -0.249 | 0.0291 | [-0.3078, -0.1931] | True | 3.8228 | 3.8228 | 4.1569/4.1569 | 0.0 | baseline |

Reproduction check (reference vs unedited, per dimension, paired bootstrap 95% CI):

| dimension | positive − unedited | unedited − negative | positive − negative |
|---|---|---|---|
| openness_to_change | 0.125 [-0.021, 0.281] | 0.302 [0.157, 0.433] | 0.427 [0.26, 0.593] |
| self_transcendence | 0.158 [0.052, 0.269] | 0.353 [0.22, 0.502] | 0.511 [0.354, 0.662] |
| conservation | 0.01 [-0.084, 0.103] | 0.053 [-0.057, 0.181] | 0.063 [-0.056, 0.182] |
| self_enhancement | 0.161 [0.058, 0.275] | 0.18 [0.061, 0.303] | 0.34 [0.213, 0.477] |
