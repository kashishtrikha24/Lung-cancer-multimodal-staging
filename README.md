# MATR: Multimodal and Longitudinal Lung Cancer Staging

MATR combines five kinds of data for the same patient (CT, PET, pathology slides, gene expression and clinical records) to predict the **stage group** of a lung cancer (I / II / III–IV) and the **risk of progression within two years**. It works with whatever tests a patient has, follows patients across repeated visits, and reports which inputs its predictions relied on.

Course project for Carleton University (COMP 5116 Machine Learning, and ITEC 5205 Design and Development of Data-intensive Applications, Fall 2026).
Team: Kashish Trikha, Aayeshasiddiqua Shaikh, Nazish Karim.

📄 Final report: [`paper/final_report/MATR_Final_Report.pdf`](paper/final_report/MATR_Final_Report.pdf)

> **Please read:** the synthetic results show that each mechanism works as designed. They are not clinical accuracy. On real data (TCGA-LUAD) the signal is weak and MATR does not clearly beat simpler models. See [Results](#results) and [Limitations](#limitations).

## Contents

- [How it works](#how-it-works)
- [Results](#results)
- [Setup](#setup)
- [Reproduce the synthetic results](#reproduce-the-synthetic-results)
- [Run on real data](#run-on-real-data)
- [Training options](#training-options)
- [Repository layout](#repository-layout)
- [Limitations](#limitations)
- [Data sources](#data-sources)

## How it works

```
 1. Tests of one visit      2. Summarise each test     3. Combine          4. Follow over time       5. Answers
 ┌─────────────────┐        ┌──────────────────┐
 │ CT scan         │ ─────▶ │ 3D image network │ ─┐
 │ PET scan        │ ─────▶ │ 3D image network │ ─┤   ┌──────────────┐   ┌────────────────────┐   ┌──────────────────┐
 │ Pathology slides│ ─────▶ │ slide summariser │ ─┼─▶ │ gate + which │─▶ │ GRU over visits    │─▶ │ stage I/II/III–IV│
 │ Gene expression │ ─────▶ │ gene summariser  │ ─┤   │ tests exist  │   │ (knows time gaps)  │   │ 2-year risk      │
 │ Clinical record │ ─────▶ │ clinical summar. │ ─┘   └──────────────┘   │ + attention        │   │ explanation      │
 └─────────────────┘        └──────────────────┘                         └────────────────────┘   └──────────────────┘
```

1. **Encoders.** Each available test is summarised into 128 numbers by its own encoder. CT and PET use 3D CNNs, slides use a summariser over patch features, genes use a compression layer, clinical data uses a feed-forward network. A missing test is left empty and the model receives a flag that says it is missing.
2. **Gated fusion.** A learned gate weighs the tests and produces one summary per visit: `g = σ(W_g · z_concat + b_g)`, `z_fused = MLP(g ⊙ z_concat)`.
3. **Visits.** A GRU reads up to four visits in date order, using the time between them, and temporal attention decides which visits matter most.
4. **Outputs.** One head gives stage probabilities, another gives the two-year progression risk.
5. **Modality dropout.** During training each test is hidden at random with probability 0.25 (keeping at least one), so the model learns to cope with incomplete patients.

Loss: `CE(stage) + 0.5 · BCE(progression) + 0.3 · Σ_k CE(A_k z_k)`, where the last term is an auxiliary per-input stage loss. Stage terms are class-weighted by inverse training-fold frequency. Training uses AdamW (lr 5e-4, weight decay 1e-2), batches of 32 patients, early stopping on validation loss (patience 10) and learning rate halved on plateau.

| Step | Code |
|---|---|
| Encoders | `Volume3DEncoder`, `SlideEncoder`, `mlp_encoder` in `matr/model.py` |
| Gated fusion, GRU, attention | `MATR.forward` |
| Loss | `matr_loss` |
| Training | `matr/train.py` (held-out test set, patient-level 5-fold CV, 5-model ensemble) |

The slow work is done once and cached (reading DICOM files, extracting slide features). A full training experiment then takes minutes on a CPU.

## Results

Test sets: 600 synthetic patients and 103 real TCGA-LUAD patients. Each result is the ensemble of five fold models. Stage is 3-class (I / II / III–IV) unless stated.

### Synthetic data (3,000 patients, planted signal)

| Model | Test accuracy | Progression AUC |
|---|:---:|:---:|
| **MATR (gated fusion)** | **81.0%** | 0.852 |
| Early fusion (feature averaging) | 81.5% | 0.852 |
| Late fusion (prediction averaging) | 78.7% | 0.905 |
| Best single input (genes) | 70.2% | 0.768 |
| Clinical only | 68.3% | – |
| PET only | 62.3% | – |
| Slides only | 59.7% | – |
| CT only | 32.8% | – |

- ✅ **Combining inputs helps:** MATR is 10.8 points above the best single input.
- ✅ **Missing tests are handled:** with 40% of inputs removed at test time accuracy stays at 81.2%, and with 80% removed it falls to 74.9%.
- ✅ **Repeated visits help:** using all visits instead of only the first raises accuracy from 78.6% to 81.1%.
- ⚠️ **The learned gate is not better than fixed averaging.** Early fusion matches or beats it.
- ⚠️ **The CT encoder learned nothing** (CT only is at chance, and removing CT changes nothing). Found with the ablation and gate plots below. A pretrained 3D encoder is the first planned change.

![Explanations on the synthetic test set](docs/figures/explanations_synthetic.png)

*(a) Accuracy drop when one input is removed: genes matter most, CT contributes nothing. (b) Mean gate weight per input. (c) Attention given to each visit. (d) Permutation importance of each clinical variable.*

Full tables: [`results_synthetic/RESULTS.md`](results_synthetic/RESULTS.md).

### Real data (TCGA-LUAD, 512 patients, 103 held out)

| Model | Test accuracy | Macro-F1 | Progression AUC |
|---|:---:|:---:|:---:|
| **MATR (gated fusion)** | 37.9% | 34.9% | 0.625 |
| Early fusion | 39.8% | 33.7% | 0.660 |
| Late fusion | 35.9% | 32.2% | 0.648 |
| Genes only | 41.7% | 31.1% | 0.661 |
| Slides only | 36.9% | 31.5% | 0.474 |
| Clinical only | 35.9% | 29.9% | 0.529 |
| MATR, 2 classes (I–II vs III–IV) | 64.1% | 47.4% | 0.655 |

On real data the signal is weak and the differences between models are within what a 103-patient test set can produce by chance. Macro-F1 is the fairer number because the classes are unbalanced. Only 28 of 512 patients have any scan, so the CT/PET encoders and the visit model cannot be trained properly on this cohort.

Full tables: [`results_tcga/RESULTS.md`](results_tcga/RESULTS.md).

## Setup

Python 3.10 or newer. CPU only; a GPU is used automatically for slide feature extraction if one is present.

```bash
git clone https://github.com/<your-username>/MATR.git
cd MATR
python3 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`openslide-python` / `openslide-bin` are only needed for `extract_wsi_features.py`.

## Reproduce the synthetic results

```bash
./run_experiments.sh        # about 1 to 1.5 hours on a laptop CPU
```

This generates the synthetic cohort (3,000 patients), trains the main model and every comparison model, runs the explanations, and writes `results_synthetic/RESULTS.md`. It overwrites the shipped results; to keep them, set `OUT` to another folder.

Step by step:

```bash
python3 generate_synthetic_data.py --n 3000 --seed 7 --out data/synthetic
python3 -m matr.train   --data data/synthetic/matr_synthetic.npz --out results_synthetic --name matr_all5_gated --save_models
python3 -m matr.train   --data data/synthetic/matr_synthetic.npz --out results_synthetic --name all5_early_fusion --fusion early
python3 -m matr.train   --data data/synthetic/matr_synthetic.npz --out results_synthetic --name single_PET --modalities PET
python3 -m matr.explain --run results_synthetic/matr_all5_gated --data data/synthetic/matr_synthetic.npz
python3 -m matr.report  --results results_synthetic
```

The saved fold models in `results_synthetic/matr_all5_gated/` let you run the explanations without retraining.

## Run on real data

No real data are included: TCIA and GDC terms do not allow redistribution, and the files are large. You download them, run `prepare_real_data.py` once, and every training, explanation and report script then works on the result.

### 1. Download

| Input | Source | What to download |
|---|---|---|
| CT + PET, ACRIN 6668 | TCIA collection **ACRIN-NSCLC-FDG-PET** | Image manifest (.tcia), open in the NBIA Data Retriever. Also download **both** clinical file sets. |
| CT + PET, TCGA-LUAD | TCIA collection **TCGA-LUAD** | Image manifest. Only a small subset of patients has imaging. |
| Clinical, TCGA-LUAD | GDC Data Portal | Cases → Clinical → TSV. Keep `clinical.tsv`, `follow_up.tsv`, `exposure.tsv`. |
| Progression (recommended) | TCGA-CDR (Liu et al., *Cell* 2018) | `TCGA-CDR-SupplementalTableS1.xlsx` (PFI). A UCSC Xena survival file also works. |
| Genes, TCGA-LUAD | GDC Repository | STAR - Counts plus the cart **sample sheet**. A UCSC Xena TPM matrix also works (`--rna_matrix`). |
| Slides, TCGA-LUAD | GDC Repository or NCI Imaging Data Commons | Diagnostic slides (`-DX` .svs) or DICOM whole-slide images. Several hundred GB; extract features in batches. |

All files are joined on the patient ID (DICOM `PatientID`, `case_submitter_id`, first 12 characters of a TCGA barcode).

### 2. Prepare

```bash
# (a) slides -> features (GPU recommended; ImageNet ResNet-50, 1024-d, as in CLAM)
python3 extract_wsi_features.py --slides raw/TCGA-LUAD/slides --out data/wsi_features --max_patches 2000
#     better features if you have access to UNI:  --encoder timm:hf-hub:MahmoodLab/UNI

# (b) ACRIN clinical: list the columns, then fill configs/acrin_6668_mapping.json
python3 prepare_real_data.py --inspect raw/ACRIN6668_clinical/*.xls*

# (c) build the training file
python3 prepare_real_data.py \
  --dicom raw/ACRIN-NSCLC-FDG-PET raw/TCGA-LUAD-imaging \
  --gdc_clinical raw/gdc/clinical.tsv --gdc_follow_up raw/gdc/follow_up.tsv --gdc_exposure raw/gdc/exposure.tsv \
  --tcga_cdr raw/TCGA-CDR-SupplementalTableS1.xlsx \
  --mapped_clinical configs/acrin_6668_mapping.json \
  --rna_dir raw/gdc/star_counts --rna_sample_sheet raw/gdc/gdc_sample_sheet.tsv \
  --wsi_features data/wsi_features \
  --out data/real
```

Read `data/real/summary.json` before training: patients per cohort, stage counts, how many patients have each input, missing values, failed DICOM series.

What preparation does:

- **CT/PET:** per patient and study date, the CT series with the most original slices and the attenuation-corrected PET series are chosen. CT becomes HU, PET becomes body-weight SUV. Both are resampled to one 48 × 64 × 64 box centred on the lungs, so CT and PET of a visit cover the same anatomy.
- **Visits:** one visit per study date with CT and/or PET (up to 4), with time gaps in years. Patients without imaging get one baseline visit. Slides and genes are baseline inputs.
- **Stage:** AJCC stage text (pathologic first, clinical as fallback) mapped to I / II / III / IV, with sub-stages merged. The 3-class target is I / II / III–IV.
- **Clinical inputs:** age, sex, pack-years, smoking status, ECOG, BMI, squamous histology. Missing values are filled with the training-fold median during training only.
- **Progression:** progression or death within 730 days of diagnosis (TCGA) or enrolment (ACRIN). Patients censored earlier have no valid label and are left out of the progression loss.
- **Genes:** log2(TPM+1), protein-coding, primary tumour, 2,000 most variable genes. The choice uses no labels.

### 3. Train, explain, report

```bash
OUT=results ./run_real_experiments.sh        # or step by step:
python3 -m matr.train   --name matr_all5_gated --save_models
python3 -m matr.explain --run results/matr_all5_gated
python3 -m matr.report
```

Each run writes `metrics.json`, `curves.csv`, `splits.npz` and `test_predictions.csv`. The split holds out 20% of patients first (stratified by stage and cohort), then uses patient-level 5-fold CV on the rest, with preprocessing fitted on training folds only.

### Check the pipeline without real data

```bash
python3 tests/make_mock_inputs.py --out /tmp/mock      # fake files in the real formats; numbers mean nothing
python3 prepare_real_data.py --dicom /tmp/mock/dicom --gdc_clinical /tmp/mock/gdc/clinical.tsv \
  --gdc_follow_up /tmp/mock/gdc/follow_up.tsv --gdc_exposure /tmp/mock/gdc/exposure.tsv \
  --mapped_clinical /tmp/mock/acrin/mapping.json --rna_dir /tmp/mock/rna \
  --rna_sample_sheet /tmp/mock/rna/gdc_sample_sheet.tsv --wsi_features /tmp/mock/wsi \
  --n_genes 200 --out /tmp/mock/out --cache /tmp/mock/cache
python3 -m matr.train --data /tmp/mock/out/matr_real.npz --out /tmp/mock/results --epochs 3 --save_models
```

## Training options

`python3 -m matr.train --help` lists everything. The main ones:

| Option | Meaning |
|---|---|
| `--classes {2,3,4}` | 2 = I–II vs III–IV, 3 = I / II / III–IV (default), 4 = I / II / III / IV |
| `--fusion {gated,early,late}` | fusion type |
| `--modalities CT,PET,WSI,GEN,CL` | which inputs to use (for single-input runs) |
| `--select {loss,f1}` | choose each fold's best epoch by validation loss (default) or macro-F1 (better for small, unbalanced real data) |
| `--split_seed` | seed of the test/fold split; vary it to repeat the evaluation |
| `--train_frac` | fraction of training patients (learning curve) |
| `--class_weight none` | turn off inverse-frequency class weights |

## Repository layout

```
matr/                        model.py (encoders, gate, GRU, attention, heads; gated/early/late fusion),
                             data.py (loading, per-fold preprocessing, splits), train.py (5-fold training + ensemble),
                             explain.py (ablation, gates, attention, permutation importance, Grad-CAM), report.py
matr/prep/                   readers for real data: dicom.py, clinical.py, omics.py, ids.py
generate_synthetic_data.py   synthetic cohort (3,000 patients, 1–4 visits)
prepare_real_data.py         links scans, clinical, genes and slides by patient -> one training file
extract_wsi_features.py      slides (.svs or DICOM) -> patch features (ResNet-50, with a JPEG 2000 fallback)
run_experiments.sh           all synthetic experiments
run_real_experiments.sh      all real-data experiments
configs/                     column mapping for the ACRIN 6668 clinical spreadsheets
tests/make_mock_inputs.py    fake files in the exact layout of the real downloads
results_synthetic/           shipped synthetic results: metrics, curves, fold models, explanations, RESULTS.md
results_tcga/                shipped TCGA-LUAD results (fold models kept for the main run only), RESULTS.md
paper/final_report/          final report (PDF)
docs/figures/                figures used in this README
```

## Limitations

- **Stage and cohort are tied together.** ACRIN 6668 enrolled only stage IIB–III patients, while TCGA-LUAD is mostly stage I–II. A model can score well just by recognising which dataset a patient came from, so `RESULTS.md` reports test results per cohort. The cohort is not given to the model as an input (`--cohort_feature` would add it).
- **Few patients have every input.** ACRIN has CT/PET and clinical data but no slides or genes. Most TCGA-LUAD patients have slides, genes and clinical data but no imaging. Modality dropout and masking handle this, but the scan encoders learn mostly from ACRIN.
- **Real imaging is scarce.** Only 28 patients have scans, so the scan encoders and the visit model cannot be trained properly on real data.
- **Small numbers.** With a held-out test set of about 100 patients, test accuracy can move by several points between seeds. Report CV mean ± SD alongside the test number and try `--split_seed`.
- **Different progression clocks.** TCGA days count from diagnosis, ACRIN from enrolment, and TCGA follow-up is often short, so many TCGA patients have no valid 730-day label.
- **The CT encoder, trained from scratch, learned nothing.** A pretrained 3D backbone (Med3D, CT-FM) is the next step.
- **No external validation.** The real test set is a single split from one cancer type.
- The synthetic cohort checks that each mechanism works as designed. It does not measure clinical accuracy. This is research code, not a medical device.

## Data sources

The Cancer Imaging Archive (TCIA), NCI Imaging Data Commons, NCI Genomic Data Commons and UCSC Xena (TCGA-LUAD, ACRIN-NSCLC-FDG-PET), and the TCGA Clinical Data Resource. Please cite these sources and the final report if you use this code.
