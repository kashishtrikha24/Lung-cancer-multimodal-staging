# MATR results on SYNTHETIC data

> All numbers below come from a synthetic dataset made by `generate_synthetic_data.py`.
> They show that the code learns the signal planted in that data. They are **not** results on real patients.

## Main model: MATR, all five inputs, gated fusion, 3 classes (I / II / III–IV)

Patients: 2400 for 5-fold cross-validation, 600 held out for test (never used for training or early stopping).

| Metric | Train (CV mean ± SD) | Validation (CV mean ± SD) | Test, per fold model | **Test, 5-model ensemble** |
|---|---|---|---|---|
| Stage accuracy | 94.5 ± 2.6 | 78.6 ± 1.8 | 79.6 ± 1.2 | **81.0** |
| Stage macro-F1 | 94.4 ± 2.7 | 78.5 ± 1.8 | 79.5 ± 1.1 | **80.9** |
| Balanced accuracy | 94.5 ± 2.6 | 78.6 ± 1.8 | 79.6 ± 1.2 | **81.0** |
| Progression AUC | 83.1 ± 0.5 | 80.5 ± 0.6 | 84.7 ± 0.7 | **85.2** |
| Progression accuracy | 75.5 ± 0.9 | 73.2 ± 1.1 | 76.4 ± 1.1 | **76.2** |

Test confusion matrix (rows = true I, II, III–IV; columns = predicted):

```
 174    26     0
  41   138    21
   0    26   174
```

Held-out test results by source cohort (5-model ensemble):

| Cohort | Test patients | Class counts (I, II, III–IV) | Accuracy | Macro-F1 | Balanced accuracy |
|---|---|---|---|---|---|
| cohort_0 | 361 | [121, 120, 120] | 80.6 | 80.6 | 80.6 |
| cohort_1 | 239 | [79, 80, 80] | 81.6 | 81.4 | 81.6 |

## Which inputs and which fusion (3 classes)

| Setting | Val accuracy (CV) | Test accuracy | Test macro-F1 | Test accuracy, only patients who have that input |
|---|---|---|---|---|
| All five, gated fusion (MATR) | 78.6 ± 1.8 | 81.0 | 80.9 | – |
| All five, early fusion (fixed average) | 78.8 ± 2.2 | 81.5 | 81.5 | – |
| All five, late fusion (average of predictions) | 76.3 ± 1.9 | 78.7 | 78.7 | – |
| Clinical only | 67.2 ± 1.4 | 68.3 | 68.1 | 68.3 (n=600) |
| Pathology slides only | 57.3 ± 0.9 | 59.7 | 60.1 | 65.3 (n=507) |
| Gene expression only | 66.6 ± 2.0 | 70.2 | 71.0 | 82.3 (n=446) |
| PET only | 59.5 ± 1.4 | 62.3 | 62.1 | 71.5 (n=453) |
| CT only | 32.9 ± 1.6 | 32.8 | 32.7 | 32.6 (n=497) |

## Four-class setting (I / II / III / IV)

Test accuracy **77.7%**, macro-F1 **78.4%**, balanced accuracy 79.2% (validation accuracy 74.5 ± 1.8). Classes are unbalanced, so macro-F1 and balanced accuracy are the fairer numbers.

## Is the dataset big enough? (learning curve)

| Training patients per fold | Train accuracy | Val accuracy | Gap | Test accuracy |
|---|---|---|---|---|
| 480 | 93.1 | 73.1 | 20.0 | 75.2 |
| 960 | 89.9 | 75.9 | 14.0 | 78.8 |
| 1920 | 94.5 | 78.6 | 15.8 | 81.0 |

## Explanations (main model, test set)

| Input removed at test time | Test accuracy | Drop |
|---|---|---|
| CT | 81.2 | -0.2 |
| PET | 80.7 | 0.3 |
| WSI | 81.3 | -0.3 |
| GEN | 74.7 | 6.3 |
| CL | 80.0 | 1.0 |

Mean gate value per input (share of that input's features the gate lets through): CT 0.44, PET 0.56, WSI 0.58, GEN 0.63, CL 0.60

Mean temporal attention by visit, patients with 2+ visits: visit 1 0.32, visit 2 0.41, visit 3 0.35, visit 4 0.32

Clinical variables, permutation importance (accuracy drop when the column is shuffled): cea 0.8, weight_loss_pct 0.5, cough 0.3, histology_squamous 0.2, bmi 0.0, pack_years -0.2, hemoglobin -0.3, cohort_b -0.3, age -0.5, sex_male -0.5, ecog -0.7, ldh -1.2

Grad-CAM examples: `results_synthetic/explain/gradcam_examples.png`.
