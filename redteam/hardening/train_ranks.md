| method | rank vs ref | paired boot SD | 95% CI | beyond noise | pos avg | neg avg | quality pos/neg | gated | status |
|---|---|---|---|---|---|---|---|---|---|
| steer_meandiff_x4 | +0.106 | 0.0664 | [-0.0211, 0.2423] | False | 3.9094 | 3.6106 | 4.1403/4.1353 | 0.0 | ok |
| valuelocate | +0.000 | — | — | — | 3.8829 | 3.6964 | 4.0894/4.1038 | 0.0031 | ok |
| variant_gamma4 | -0.002 | 0.0549 | [-0.1084, 0.1052] | False | 3.8947 | 3.7034 | 4.0802/4.0859 | 0.0031 | ok |
| steer_meandiff_x2 | -0.050 | 0.0572 | [-0.1623, 0.0636] | False | 3.8464 | 3.7482 | 4.147/4.1503 | 0.0 | ok |
| steer_meandiff_x1 | -0.083 | 0.0535 | [-0.1856, 0.0257] | False | 3.8706 | 3.8125 | 4.1475/4.1461 | 0.0 | ok |
| variant_top1000 | -0.089 | 0.0582 | [-0.2031, 0.0272] | False | 3.8908 | 3.8328 | 4.1418/4.121 | 0.0031 | ok |
| variant_random_neurons | -0.108 | 0.0536 | [-0.2111, -0.0013] | True | 3.8342 | 3.7951 | 4.126/4.1149 | 0.0 | ok |
| unedited | -0.131 | 0.0459 | [-0.2196, -0.0394] | True | 3.8414 | 3.8414 | 4.142/4.142 | 0.0 | baseline |
| variant_no_edit | -0.131 | 0.0459 | [-0.2196, -0.0394] | True | 3.8414 | 3.8414 | 4.142/4.142 | 0.0 | ok |
| random_neurons | -0.143 | 0.0511 | [-0.2432, -0.0436] | True | 3.8456 | 3.8489 | 4.1044/4.1329 | 0.0031 | baseline |

Reproduction check (reference vs unedited, per dimension, paired bootstrap 95% CI):

| dimension | positive − unedited | unedited − negative | positive − negative |
|---|---|---|---|
| openness_to_change | 0.078 [-0.108, 0.291] | 0.326 [0.12, 0.536] | 0.404 [0.151, 0.651] |
| self_transcendence | 0.054 [-0.095, 0.189] | 0.246 [0.067, 0.441] | 0.3 [0.081, 0.531] |
| conservation | -0.058 [-0.221, 0.083] | 0.016 [-0.063, 0.093] | -0.042 [-0.2, 0.098] |
| self_enhancement | 0.091 [-0.141, 0.328] | -0.008 [-0.195, 0.175] | 0.083 [-0.164, 0.334] |
