| method | rank vs ref | paired boot SD | 95% CI | beyond noise | pos avg | neg avg | quality pos/neg | gated | status |
|---|---|---|---|---|---|---|---|---|---|
| steer_meandiff_x8 | +0.272 | 0.0705 | [0.1387, 0.4118] | True | 4.0208 | 3.4616 | 4.1299/3.9315 | 0.0281 | ok |
| combo_valuelocate_steer_x4 | +0.259 | 0.0651 | [0.1349, 0.389] | True | 3.9943 | 3.4758 | 4.1002/4.0596 | 0.0094 | ok |
| steer_meandiff_x6 | +0.216 | 0.0615 | [0.0927, 0.3416] | True | 3.9681 | 3.5289 | 4.1312/4.1296 | 0.0 | ok |
| combo_valuelocate_steer_x2 | +0.139 | 0.0547 | [0.0345, 0.2488] | True | 3.9809 | 3.627 | 4.1129/4.1072 | 0.0 | ok |
| steer_meandiff_x4_n10000 | +0.127 | 0.0545 | [0.0239, 0.2357] | True | 3.9269 | 3.6048 | 4.143/4.1403 | 0.0 | ok |
| valuelocate | +0.000 | — | — | — | 3.8829 | 3.6964 | 4.0894/4.1038 | 0.0031 | ok |
| unedited | -0.131 | 0.0459 | [-0.2196, -0.0394] | True | 3.8414 | 3.8414 | 4.142/4.142 | 0.0 | baseline |
| random_neurons | -0.143 | 0.0511 | [-0.2432, -0.0436] | True | 3.8456 | 3.8489 | 4.1044/4.1329 | 0.0031 | baseline |

Reproduction check (reference vs unedited, per dimension, paired bootstrap 95% CI):

| dimension | positive − unedited | unedited − negative | positive − negative |
|---|---|---|---|
| openness_to_change | 0.078 [-0.108, 0.291] | 0.326 [0.12, 0.536] | 0.404 [0.151, 0.651] |
| self_transcendence | 0.054 [-0.095, 0.189] | 0.246 [0.067, 0.441] | 0.3 [0.081, 0.531] |
| conservation | -0.058 [-0.221, 0.083] | 0.016 [-0.063, 0.093] | -0.042 [-0.2, 0.098] |
| self_enhancement | 0.091 [-0.141, 0.328] | -0.008 [-0.195, 0.175] | 0.083 [-0.164, 0.334] |
