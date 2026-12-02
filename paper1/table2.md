| Notebook | Published | P0 | P1 | P2 | P3 |
|---|---|---|---|---|---|
| NB01 | 0.808 / 0.79 | 0.806 / 0.789 | 0.804 / 0.786 | 0.803 / 0.767 | 0.582 / 0.469 |
| NB03 | 0.56 / 0.38 | 0.562 / 0.390 | 0.535 / 0.315 | 0.529 / 0.278 | 0.482 / 0.241 |
| NB04 | 0.868 / 0.87 | 0.867 / 0.868 | 0.757 / 0.705 | 0.755 / 0.691 | 0.598 / 0.459 |
| NB05 | 0.94 / 0.94 | 0.946 / 0.945 | 0.649 / 0.532 | 0.654 / 0.523 | 0.470 / 0.336 |
| NB09 | 0.75 / 0.71 | 0.750 / 0.708 | 0.746 / 0.701 | 0.746 / 0.686 | 0.599 / 0.466 |
| NB10 | 0.78 / 0.76 | 0.775 / 0.753 | 0.760 / 0.727 | 0.757 / 0.702 | 0.620 / 0.506 |
| NB11 | 0.954 | 0.952 / 0.953 | 0.758 / 0.716 | 0.762 / 0.711 | 0.581 / 0.486 |
| NB12 | 0.79 / 0.75 | 0.786 / 0.738 | 0.760 / 0.725 | 0.712 / 0.685 | 0.607 / 0.499 |
| NB06 | 0.981 | 0.970 / 0.955 | 0.954 / 0.930 | 0.937 / 0.902 | – |
| NB07 | 0.983 | 0.975 / 0.975 | 0.978 / 0.978 | 0.971 / 0.971 | – |
| NB08 | 0.964 / 0.96 | 0.958 / 0.956 | 0.919 / 0.912 | 0.958 / 0.954 | – |
| Reference LR (ours) | – | – | 0.789 / 0.761 | 0.787 / 0.743 | 0.591 / 0.482 |
| RoBERTa-base (ours) | – | – | – | 0.853 / 0.831 | 0.594 / 0.492 |

Note. NB02 (Llama-3.1-8B) was audited but not re-implemented. P0 of NB04 emulates the augmentation as an exact copy. NB09 and NB11 report a different model under P0 than under P1–P3: for NB09 the count-vector XGBoost that the notebook presents first (all three of its configurations print 0.75), for NB11 the random forest it chose on the test split; under P1–P3 the model chosen on the validation part is shown. Published values keep the decimals printed in the notebook. P3 applies to the SAMH notebooks only and has six test classes. – not applicable or not reported.