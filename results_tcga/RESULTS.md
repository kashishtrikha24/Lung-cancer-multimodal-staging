# MATR results on real data (real: TCGA)

> Held-out test patients were set aside before training and used once, at the end.
> Check the per-cohort table: when stage and source cohort are linked, overall accuracy can come from telling cohorts apart.

## Main model: MATR, all five inputs, gated fusion, 3 classes (I / II / III–IV)

Patients: 409 for 5-fold cross-validation, 103 held out for test (never used for training or early stopping).

| Metric | Train (CV mean ± SD) | Validation (CV mean ± SD) | Test, per fold model | **Test, 5-model ensemble** |
|---|---|---|---|---|
| Stage accuracy | 55.1 ± 15.0 | 42.3 ± 11.3 | 34.4 ± 6.0 | **37.9** |
| Stage macro-F1 | 50.0 ± 16.5 | 35.9 ± 13.0 | 27.1 ± 7.5 | **34.9** |
| Balanced accuracy | 55.9 ± 11.5 | 41.2 ± 7.7 | 31.8 ± 1.2 | **35.4** |
| Progression AUC | 66.2 ± 5.0 | 54.5 ± 4.7 | 56.3 ± 6.2 | **62.5** |
| Progression accuracy | 55.4 ± 4.0 | 49.3 ± 7.2 | 46.4 ± 5.3 | **47.8** |

Test confusion matrix (rows = true I, II, III–IV; columns = predicted):

```
  24    13    19
   9     9     7
  11     5     6
```

## Which inputs and which fusion (3 classes)

| Setting | Val accuracy (CV) | Test accuracy | Test macro-F1 | Test accuracy, only patients who have that input |
|---|---|---|---|---|
| All five, gated fusion (MATR) | 42.3 ± 11.3 | 37.9 | 34.9 | – |
| All five, early fusion (fixed average) | 49.2 ± 5.3 | 39.8 | 33.7 | – |
| All five, late fusion (average of predictions) | 42.6 ± 9.5 | 35.9 | 32.2 | – |
| Clinical only | 36.7 ± 7.9 | 35.9 | 29.9 | 35.9 (n=103) |
| Pathology slides only | 43.3 ± 11.7 | 36.9 | 31.5 | 37.2 (n=94) |
| Gene expression only | 45.7 ± 11.0 | 41.7 | 31.1 | 42.2 (n=102) |
| PET only | 28.3 ± 13.3 | 21.4 | 11.7 | 0.0 (n=2) |
| CT only | 42.6 ± 17.0 | 48.5 | 21.9 | 0.0 (n=7) |

## Four-class setting (I / II / III / IV)

Test accuracy **44.7%**, macro-F1 **22.8%**, balanced accuracy 24.2% (validation accuracy 46.0 ± 11.1). Classes are unbalanced, so macro-F1 and balanced accuracy are the fairer numbers.

## Is the dataset big enough? (learning curve)

| Training patients per fold | Train accuracy | Val accuracy | Gap | Test accuracy |
|---|---|---|---|---|
| 81 | 45.1 | 38.4 | 6.7 | 47.6 |
| 163 | 46.7 | 40.9 | 5.8 | 42.7 |
| 327 | 55.1 | 42.3 | 12.7 | 37.9 |

## Explanations (main model, test set)

| Input removed at test time | Test accuracy | Drop |
|---|---|---|
| CT | 43.7 | -5.8 |
| PET | 37.9 | 0.0 |
| WSI | 33.0 | 4.9 |
| GEN | 34.0 | 3.9 |
| CL | 35.0 | 2.9 |

Mean gate value per input (share of that input's features the gate lets through): CT 0.54, PET 0.52, WSI 0.50, GEN 0.54, CL 0.53

Mean temporal attention by visit, patients with 2+ visits: 

Clinical variables, permutation importance (accuracy drop when the column is shuffled): sex_male 1.0, pack_years 0.0, ecog 0.0, histology_squamous 0.0, age -1.0, ever_smoker -1.0

Grad-CAM examples: `results_tcga/explain/gradcam_examples.png`.
