"""
FORMAT TEST ONLY. Writes small fake files laid out exactly like the real downloads
(TCIA DICOM folders, GDC clinical/follow-up/exposure TSVs, GDC STAR-count files + sample sheet,
slide-feature files, two ACRIN-style spreadsheets + mapping) so the whole real-data pipeline can be
run end to end in a few minutes:

  python3 tests/make_mock_inputs.py --out /tmp/mock
  python3 prepare_real_data.py --dicom /tmp/mock/dicom --gdc_clinical /tmp/mock/gdc/clinical.tsv \
      --gdc_follow_up /tmp/mock/gdc/follow_up.tsv --gdc_exposure /tmp/mock/gdc/exposure.tsv \
      --mapped_clinical /tmp/mock/acrin/mapping.json --rna_dir /tmp/mock/rna \
      --rna_sample_sheet /tmp/mock/rna/gdc_sample_sheet.tsv --wsi_features /tmp/mock/wsi --out /tmp/mock/out --cache /tmp/mock/cache

Nothing produced here is patient data and no number from it means anything.
"""
import argparse, os, uuid
import numpy as np
import pandas as pd
import pydicom
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

STAGES = ["Stage IA", "Stage IB", "Stage IIA", "Stage IIB", "Stage IIIA", "Stage IIIB", "Stage IV"]


def write_series(folder, pid, modality, date, study_uid, frame_uid, vol, spacing, origin, extra=None):
    os.makedirs(folder, exist_ok=True)
    series_uid = generate_uid()
    for k in range(vol.shape[0]):
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.2" if modality == "CT" else "1.2.840.10008.5.1.4.1.1.128"
        meta.MediaStorageSOPInstanceUID = generate_uid(); meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds = FileDataset(None, {}, file_meta=meta, preamble=b"\0" * 128)
        ds.SOPClassUID, ds.SOPInstanceUID = meta.MediaStorageSOPClassUID, meta.MediaStorageSOPInstanceUID
        ds.PatientID, ds.Modality, ds.StudyDate, ds.SeriesDate = pid, modality, date, date
        ds.StudyInstanceUID, ds.SeriesInstanceUID, ds.FrameOfReferenceUID = study_uid, series_uid, frame_uid
        ds.SeriesDescription = "CHEST CT" if modality == "CT" else "PET WB AC"
        ds.ImageType = ["ORIGINAL", "PRIMARY", "AXIAL"]
        ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        ds.ImagePositionPatient = [origin[0], origin[1], origin[2] - k * spacing[0]]   # head -> feet
        ds.PixelSpacing = [spacing[1], spacing[2]]; ds.SliceThickness = spacing[0]
        ds.Rows, ds.Columns = vol.shape[1:]
        ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 1
        sl = vol[k]
        if modality == "CT":
            ds.RescaleIntercept, ds.RescaleSlope = -1024, 1
            px = np.clip(sl + 1024, -32768, 32767)
        else:
            slope = max(float(sl.max()) / 30000, 1e-3)               # per-slice slope, like real scanners
            ds.RescaleIntercept, ds.RescaleSlope = 0, round(slope, 6)
            px = sl / slope
        ds.PixelData = np.round(px).astype(np.int16).tobytes()
        for key, v in (extra or {}).items():
            setattr(ds, key, v)
        ds.save_as(os.path.join(folder, f"1-{k+1:03d}.dcm"), enforce_file_format=True)
    return series_uid


def phantom(rng, shape, sp, stage, t_years, kind):
    """Thorax: body ellipse, two lungs, a tumour whose size grows with stage, nodes for N+."""
    D, H, W = shape
    z, y, x = np.meshgrid(np.arange(D) * sp[0], (np.arange(H) - H / 2) * sp[1], (np.arange(W) - W / 2) * sp[2], indexing="ij")
    body = (y / 120) ** 2 + (x / 170) ** 2 < 1
    lungs = (((x - 70) / 55) ** 2 + (y / 80) ** 2 + ((z - 120) / 110) ** 2 < 1) | (((x + 70) / 55) ** 2 + (y / 80) ** 2 + ((z - 120) / 110) ** 2 < 1)
    r = 6 + 6 * stage + 5 * t_years + rng.normal(0, 2)
    c = np.array([110 + rng.normal(0, 20), rng.normal(0, 20), 70 + rng.normal(0, 10)])
    tum = ((z - c[0]) ** 2 + (y - c[1]) ** 2 + (x - c[2]) ** 2) < r ** 2
    node = ((z - 110) ** 2 + (y + 10) ** 2 + x ** 2) < (4 + 4 * min(stage, 2)) ** 2
    if kind == "CT":
        v = np.where(body, 40.0, -1000.0); v[lungs] = -820; v[tum | node] = 35
        return v + rng.normal(0, 25, v.shape)
    v = np.where(body, 1.0, 0.0) * 5000; v[lungs] = 1500
    v[tum] = 5000 * (3 + 2.5 * stage); v[node & (stage >= 1)] = 5000 * 4
    if stage == 3:
        v[((z - 60) ** 2 + (y - 40) ** 2 + (x + 120) ** 2) < 15 ** 2] = 5000 * 8
    return np.clip(v + rng.normal(0, 600, v.shape), 0, None)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="/tmp/mock"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n_tcga", type=int, default=60); ap.add_argument("--n_acrin", type=int, default=30)
    a = ap.parse_args(); rng = np.random.default_rng(a.seed); O = a.out
    # ---------------- TCGA clinical (new dotted GDC columns in clinical.tsv, old ones in the other two)
    tc = [f"TCGA-{rng.choice(['05','38','44','55','MP'])}-{1000+i:04d}" for i in range(a.n_tcga)]
    st_t = rng.choice(len(STAGES), a.n_tcga, p=[.3, .2, .1, .12, .12, .06, .1])
    os.makedirs(f"{O}/gdc", exist_ok=True)
    rows = []
    for i, c in enumerate(tc):
        dead = rng.random() < 0.4
        rows.append({"cases.case_id": str(uuid.uuid4()), "cases.submitter_id": c, "project.project_id": "TCGA-LUAD",
                     "demographic.age_at_index": int(rng.normal(66, 9)), "demographic.gender": rng.choice(["male", "female"]),
                     "demographic.vital_status": "Dead" if dead else "Alive",
                     "demographic.days_to_death": int(rng.uniform(100, 2000)) if dead else "'--",
                     "diagnoses.ajcc_pathologic_stage": STAGES[st_t[i]] if rng.random() > 0.05 else "'--",
                     "diagnoses.days_to_last_follow_up": "'--" if dead else int(rng.uniform(100, 3000)),
                     "diagnoses.primary_diagnosis": "Adenocarcinoma, NOS"})
        rows.append(rows[-1] | {"treatments.treatment_type": "Radiation Therapy, NOS"})     # duplicate row per treatment, like GDC
    pd.DataFrame(rows).to_csv(f"{O}/gdc/clinical.tsv", sep="\t", index=False)
    fu = [{"case_submitter_id": c, "days_to_follow_up": int(rng.uniform(100, 2500)),
           "progression_or_recurrence": (p := rng.choice(["yes", "no", "'--"])), "days_to_progression": int(rng.uniform(50, 1500)) if p == "yes" else "'--"}
          for c in tc]
    pd.DataFrame(fu).to_csv(f"{O}/gdc/follow_up.tsv", sep="\t", index=False)
    pd.DataFrame([{"case_submitter_id": c, "pack_years_smoked": round(rng.gamma(2, 15), 1) if rng.random() > 0.3 else "'--",
                   "tobacco_smoking_status": rng.choice(["Lifelong Non-Smoker", "Current Smoker", "Current Reformed Smoker for > 15 yrs"])}
                  for c in tc]).to_csv(f"{O}/gdc/exposure.tsv", sep="\t", index=False)
    stage_num = lambda s: {"I": 0, "II": 1, "III": 2, "IV": 3}[s.split()[1].rstrip("AB")]
    # ---------------- RNA (STAR counts) for most TCGA cases
    genes = [f"ENSG{100000+g:08d}.1" for g in range(300)]
    signal = rng.normal(0, 1, 300) * (rng.random(300) < 0.1)
    sheet = []
    for i, c in enumerate(tc):
        if rng.random() < 0.15:
            continue
        fid = str(uuid.uuid4()); fn = f"{uuid.uuid4()}.rna_seq.augmented_star_gene_counts.tsv"
        os.makedirs(f"{O}/rna/{fid}", exist_ok=True)
        tpm = np.exp(rng.normal(2, 1.5, 300) + 0.6 * stage_num(STAGES[st_t[i]]) * signal)
        df = pd.DataFrame({"gene_id": genes, "gene_name": [f"G{g}" for g in range(300)],
                           "gene_type": ["protein_coding"] * 280 + ["lncRNA"] * 20, "unstranded": (tpm * 10).astype(int),
                           "tpm_unstranded": tpm.round(4)})
        head = pd.DataFrame({"gene_id": ["N_unmapped", "N_multimapping"], "unstranded": [100, 200]})
        with open(f"{O}/rna/{fid}/{fn}", "w") as fh:
            fh.write("# gene-model: GENCODE v36\n")
            pd.concat([head, df]).to_csv(fh, sep="\t", index=False)
        sheet.append({"File ID": fid, "File Name": fn, "Data Category": "Transcriptome Profiling", "Data Type": "Gene Expression Quantification",
                      "Project ID": "TCGA-LUAD", "Case ID": c, "Sample ID": c + "-01A", "Sample Type": "Primary Tumor"})
    pd.DataFrame(sheet).to_csv(f"{O}/rna/gdc_sample_sheet.tsv", sep="\t", index=False)
    # ---------------- slide features (1024-d patches), .npy and one .h5
    import h5py
    os.makedirs(f"{O}/wsi", exist_ok=True)
    proto = rng.normal(0, 1, 1024)
    for i, c in enumerate(tc):
        if rng.random() < 0.2:
            continue
        for s in range(rng.integers(1, 3)):
            f = rng.normal(0, 1, (rng.integers(50, 200), 1024)) + 0.4 * stage_num(STAGES[st_t[i]]) * proto
            name = f"{c}-01Z-00-DX{s+1}.{uuid.uuid4()}"
            if i == 0:
                with h5py.File(f"{O}/wsi/{name}.h5", "w") as h:
                    h["features"] = f.astype(np.float32)
            else:
                np.save(f"{O}/wsi/{name}.npy", f.astype(np.float16))
    # ---------------- ACRIN-style spreadsheets (two file sets, numeric case IDs) + mapping
    st_a = rng.choice([3, 4, 5], a.n_acrin, p=[.2, .45, .35])          # IIB / IIIA / IIIB, as in ACRIN 6668
    os.makedirs(f"{O}/acrin", exist_ok=True)
    ac = pd.DataFrame({"CaseNum": np.arange(1, a.n_acrin + 1), "AJCC_Stage": [STAGES[s] for s in st_a],
                       "AgeYrs": rng.normal(63, 9, a.n_acrin).round(), "Gender": rng.choice(["M", "F"], a.n_acrin),
                       "Histology": rng.choice(["Squamous cell carcinoma", "Adenocarcinoma", "NSCLC NOS"], a.n_acrin),
                       "Zubrod": rng.choice([0, 1], a.n_acrin)})
    out = pd.DataFrame({"CaseNum": np.arange(1, a.n_acrin + 1), "ProgYN": rng.choice(["Y", "N"], a.n_acrin),
                        "DaysToProg": rng.uniform(60, 1200, a.n_acrin).round(), "Status": rng.choice(["Dead", "Alive"], a.n_acrin),
                        "DaysToDeath": rng.uniform(200, 2000, a.n_acrin).round(), "LastContact": rng.uniform(300, 2500, a.n_acrin).round()})
    half = a.n_acrin // 2
    with pd.ExcelWriter(f"{O}/acrin/set1.xlsx") as w:
        ac.iloc[:half].to_excel(w, sheet_name="baseline", index=False); out.iloc[:half].to_excel(w, sheet_name="outcome", index=False)
    with pd.ExcelWriter(f"{O}/acrin/set2.xlsx") as w:
        ac.iloc[half:].to_excel(w, sheet_name="baseline", index=False); out.iloc[half:].to_excel(w, sheet_name="outcome", index=False)
    import json
    json.dump({"cohort_name": "ACRIN6668", "id_column": "CaseNum", "id_format": "ACRIN-NSCLC-FDG-PET-{:03d}",
               "files": [{"path": f"set{k}.xlsx", "sheet": sh} for k in (1, 2) for sh in ("baseline", "outcome")],
               "fields": {"stage": {"column": "AJCC_Stage", "type": "stage"}, "age": "AgeYrs",
                          "sex_male": {"column": "Gender", "map": {"M": 1, "F": 0}}, "pack_years": None,
                          "ecog": "Zubrod", "histology_squamous": {"column": "Histology", "contains": {"squam": 1}, "default": 0},
                          "progression_event": {"column": "ProgYN", "map": {"Y": 1, "N": 0}}, "progression_days": "DaysToProg",
                          "death_event": {"column": "Status", "map": {"DEAD": 1, "ALIVE": 0}}, "death_days": "DaysToDeath",
                          "followup_days": "LastContact"}}, open(f"{O}/acrin/mapping.json", "w"), indent=1)
    # ---------------- DICOM: ACRIN PET/CT at 2 visits; some TCGA cases with one CT (+ PET for a few)
    ct_shape, ct_sp = (50, 64, 64), (5.0, 6.0, 6.0)
    pet_shape, pet_sp = (60, 40, 40), (4.0, 10.0, 10.0)
    pet_tags = lambda: {"Units": "BQML", "PatientWeight": 75.0, "DecayCorrection": "START", "SeriesTime": "101500",
                        "CorrectedImage": ["ATTN", "DECY"],
                        "RadiopharmaceuticalInformationSequence": [Dataset()]}
    def add_pet(pid, date, k, stage, t, study, frame):
        tags = pet_tags()
        r = tags["RadiopharmaceuticalInformationSequence"][0]
        r.RadionuclideTotalDose, r.RadionuclideHalfLife, r.RadiopharmaceuticalStartTime = 3.7e8, 6586.2, "091500"
        v = phantom(rng, pet_shape, pet_sp, stage, t, "PT")
        write_series(f"{O}/dicom/{pid}/{date}-PETCT-{k}/2-PET AC", pid, "PT", date, study, frame, v, pet_sp, (-195, -195, 40), tags)
    def add_ct(pid, date, k, stage, t, study, frame):
        v = phantom(rng, ct_shape, ct_sp, stage, t, "CT")
        write_series(f"{O}/dicom/{pid}/{date}-PETCT-{k}/1-CT", pid, "CT", date, study, frame, v, ct_sp, (-189, -189, 10))
    for i in range(a.n_acrin):
        pid = f"ACRIN-NSCLC-FDG-PET-{i+1:03d}"
        for k, (date, t) in enumerate([("19600104", 0.0), ("19600420", 0.3)]):
            if k == 1 and rng.random() < 0.3:
                continue
            study, frame = generate_uid(), generate_uid()
            add_ct(pid, date, k, stage_num(STAGES[st_a[i]]), t, study, frame)
            add_pet(pid, date, k, stage_num(STAGES[st_a[i]]), t, study, frame)
    for i, c in enumerate(tc[:20]):
        study, frame = generate_uid(), generate_uid()
        add_ct(c, "20010612", 0, stage_num(STAGES[st_t[i]]), 0.0, study, frame)
        if i < 5:
            add_pet(c, "20010612", 0, stage_num(STAGES[st_t[i]]), 0.0, study, frame)
    open(f"{O}/dicom/README.txt", "w").write("mock NBIA layout\n")
    print("mock inputs written to", O)


if __name__ == "__main__":
    main()
