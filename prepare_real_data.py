"""
Build the MATR training file from REAL downloaded data.

Inputs (give whichever you have; every modality is optional except a stage label from some clinical table)
  --dicom DIR [DIR ...]      TCIA downloads (NBIA Data Retriever folders), e.g. ACRIN-NSCLC-FDG-PET and TCGA-LUAD
  --gdc_clinical clinical.tsv [--gdc_follow_up follow_up.tsv] [--gdc_exposure exposure.tsv] [--tcga_cdr TCGA-CDR.xlsx or Xena survival.tsv]
                             TCGA-LUAD clinical download from the GDC portal (+ optional TCGA-CDR for progression)
  --mapped_clinical MAP.json [MAP.json ...]
                             other clinical spreadsheets through a column mapping (ACRIN 6668: configs/acrin_6668_mapping.json)
  --rna_dir DIR --rna_sample_sheet gdc_sample_sheet.tsv      GDC STAR-count files, or
  --rna_matrix FILE                                          one expression matrix (e.g. UCSC Xena)
  --wsi_features DIR         per-slide feature files (extract_wsi_features.py, CLAM, ...)

Output (--out, default data/real)
  matr_real.npz     arrays in the layout matr/data.py reads (CT/PET stored packed, only scans that exist)
  patients.csv      one row per patient: cohort, stage, which inputs exist, progression label
  visits.csv        one row per visit: date offset, chosen CT and PET series UIDs
  summary.json      counts, availability, class balance, failed series

Inspect spreadsheets before writing a mapping:
  python3 prepare_real_data.py --inspect ACRIN_clinical_set1.xls ACRIN_clinical_set2.xls
"""
import argparse, json, os
import numpy as np
import pandas as pd

from matr.prep import clinical as C, dicom as D, omics as O


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inspect", nargs="+", help="print sheets/columns of clinical spreadsheets and exit")
    ap.add_argument("--dicom", nargs="*", default=[])
    ap.add_argument("--gdc_clinical"); ap.add_argument("--gdc_follow_up"); ap.add_argument("--gdc_exposure"); ap.add_argument("--tcga_cdr")
    ap.add_argument("--mapped_clinical", nargs="*", default=[])
    ap.add_argument("--rna_dir"); ap.add_argument("--rna_sample_sheet"); ap.add_argument("--rna_matrix")
    ap.add_argument("--rna_value", default="tpm_unstranded", help="column of the STAR-count files to use")
    ap.add_argument("--wsi_features")
    ap.add_argument("--n_genes", type=int, default=2000)
    ap.add_argument("--max_visits", type=int, default=4)
    ap.add_argument("--max_slides", type=int, default=4)
    ap.add_argument("--vol_shape", type=int, nargs=3, default=[48, 64, 64], help="D H W voxels")
    ap.add_argument("--vol_spacing", type=float, nargs=3, default=[6.0, 5.5, 5.5], help="mm per voxel (head-feet, A-P, R-L)")
    ap.add_argument("--min_slices", type=int, default=20)
    ap.add_argument("--horizon_days", type=int, default=730)
    ap.add_argument("--require_non_clinical", type=int, default=1,
                    help="1 = keep only patients with at least one of CT/PET/WSI/genes (default); 0 = keep clinical-only patients too")
    ap.add_argument("--cohort_feature", action="store_true",
                    help="add the cohort (source dataset) as a clinical input. Off by default: cohort is strongly tied to stage here")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--cache", default="data/cache")
    ap.add_argument("--out", default="data/real")
    a = ap.parse_args()

    if a.inspect:
        C.inspect(a.inspect); return
    os.makedirs(a.out, exist_ok=True)

    # ---------------- clinical (labels come from here)
    tabs = []
    if a.gdc_clinical:
        tabs.append(C.read_gdc(a.gdc_clinical, a.gdc_follow_up, a.gdc_exposure, a.tcga_cdr, a.horizon_days))
    for m in a.mapped_clinical:
        tabs.append(C.read_mapped(m, a.horizon_days))
    if not tabs:
        ap.error("need at least one clinical source (--gdc_clinical and/or --mapped_clinical) for the stage labels")
    clin = pd.concat(tabs)
    clin = clin[~clin.index.duplicated(keep="first")]
    print(f"[clinical] {len(clin)} patients, {clin['stage4'].notna().sum()} with a usable stage", flush=True)

    # ---------------- imaging
    visits, vols, suv_flags, errors = {}, {}, {}, {}
    if a.dicom:
        series = D.index_series(a.dicom, cache=os.path.join(a.cache, "dicom_index.pkl") if a.cache else None, workers=a.workers)
        visits = D.select_visits(series, a.min_slices)
        visits = {p: v[: a.max_visits] for p, v in visits.items() if p in clin.index}
        vols, suv_flags, errors = D.build_volumes(visits, tuple(a.vol_shape), tuple(a.vol_spacing),
                                                  os.path.join(a.cache, "volumes") if a.cache else None, a.workers)

    # ---------------- genes and slides
    genes = None
    if a.rna_matrix:
        genes = O.read_matrix(a.rna_matrix)
    elif a.rna_dir:
        genes = O.read_star_counts(a.rna_dir, a.rna_sample_sheet, a.rna_value)
    slides = O.read_slide_features(a.wsi_features, a.max_slides) if a.wsi_features else {}

    # ---------------- cohort of patients
    def has_img(p):
        return any((ct and ct["series_uid"] in vols) or (pet and pet["series_uid"] in vols) for _, ct, pet in visits.get(p, []))
    gene_ids = set(genes.index) if genes is not None else set()
    pids = []
    for p in clin.index[clin["stage4"].notna()]:
        other = has_img(p) or p in gene_ids or p in slides
        if other or not a.require_non_clinical:
            pids.append(p)
    pids = sorted(pids)
    N, T = len(pids), a.max_visits
    if N == 0:
        raise SystemExit("no patient has both a stage label and an input; check that the IDs match across sources")
    if genes is not None:
        genes = O.top_variable(genes.loc[genes.index.intersection(pids)], a.n_genes)

    feats = list(C.FEATURES)
    feats = [f for f in feats if clin.loc[pids, f].notna().any()]       # drop columns no patient has
    sources = sorted(clin.loc[pids, "source"].unique())
    if a.cohort_feature and len(sources) > 1:
        feats.append("cohort_" + sources[1].lower())

    y4 = clin.loc[pids, "stage4"].astype(int).values
    prog = clin.loc[pids, "prog_label"].astype(int).values
    prog_valid = clin.loc[pids, "prog_valid"].astype(bool).values
    cohort = np.array([sources.index(s) for s in clin.loc[pids, "source"]])

    visit_mask = np.zeros((N, T), bool); dt = np.zeros((N, T), np.float32); t_abs = np.zeros((N, T), np.float32)
    ct_index = -np.ones((N, T), np.int64); pet_index = -np.ones((N, T), np.int64)
    ct_list, pet_list, vrows = [], [], []
    for i, p in enumerate(pids):
        v = [(d, ct if ct and ct["series_uid"] in vols else None, pet if pet and pet["series_uid"] in vols else None)
             for d, ct, pet in visits.get(p, [])]
        v = [x for x in v if x[1] or x[2]]
        if not v:
            visit_mask[i, 0] = True                                  # no imaging: one baseline visit (clinical/WSI/genes)
            vrows.append({"patient_id": p, "visit": 1, "days_from_first": 0, "ct_series": "", "pet_series": ""})
            continue
        d0 = v[0][0]
        for t, (d, ct, pet) in enumerate(v):
            visit_mask[i, t] = True
            t_abs[i, t] = D.days_between(d0, d) / 365.25
            dt[i, t] = t_abs[i, t] - (t_abs[i, t - 1] if t else 0)
            if ct:
                ct_index[i, t] = len(ct_list); ct_list.append(vols[ct["series_uid"]])
            if pet:
                pet_index[i, t] = len(pet_list); pet_list.append(vols[pet["series_uid"]])
            vrows.append({"patient_id": p, "visit": t + 1, "days_from_first": D.days_between(d0, d),
                          "ct_series": ct["series_uid"] if ct else "", "pet_series": pet["series_uid"] if pet else "",
                          "pet_suv_from_tags": bool(suv_flags.get(pet["series_uid"], False)) if pet else ""})
    shape = tuple(a.vol_shape)
    ct_vols = np.stack(ct_list) if ct_list else np.zeros((0, *shape), np.uint8)
    pet_vols = np.stack(pet_list) if pet_list else np.zeros((0, *shape), np.uint8)

    clin_arr = np.full((N, T, len(feats)), np.nan, np.float32)        # NaN = missing; imputed per fold in training
    for j, f in enumerate(feats):
        if f.startswith("cohort_"):
            col = (cohort == 1).astype(np.float32)[:, None].repeat(T, 1)
        else:
            col = clin.loc[pids, f].astype(float).values[:, None].repeat(T, 1)
            if f == "age":
                col = col + t_abs
        clin_arr[..., j] = col
    clin_arr[~visit_mask] = 0

    gen_mask = np.array([genes is not None and p in genes.index for p in pids])
    n_genes = genes.shape[1] if genes is not None else 1
    gen = np.zeros((N, n_genes), np.float32)
    if genes is not None:
        gen[gen_mask] = genes.loc[[p for p in pids if p in genes.index]].values
    gene_names = np.array(list(genes.columns) if genes is not None else ["none"])

    d_wsi = next(iter(slides.values())).shape[1] if slides else 1
    wsi = np.zeros((N, a.max_slides, d_wsi), np.float16); wsi_n = np.zeros(N, np.int64)
    for i, p in enumerate(pids):
        if p in slides:
            e = slides[p]; wsi[i, : len(e)] = e; wsi_n[i] = len(e)
    wsi_mask = wsi_n > 0

    np.savez_compressed(os.path.join(a.out, "matr_real.npz"),
        y3=np.minimum(y4, 2), y4=y4, prog=prog, prog_valid=prog_valid, visit_mask=visit_mask, dt=dt, clin=clin_arr,
        clin_cols=np.array(feats), ct_vols=ct_vols, ct_index=ct_index, ct_mask=ct_index >= 0,
        pet_vols=pet_vols, pet_index=pet_index, pet_mask=pet_index >= 0,
        wsi=wsi, wsi_n=wsi_n, wsi_mask=wsi_mask, gen=gen, gen_mask=gen_mask, gene_names=gene_names,
        patient_id=np.array(pids), cohort=cohort, cohort_names=np.array(sources),
        dataset_name=np.array("real: " + " + ".join(sources)), synthetic=np.array(False))

    stages = np.array(["I", "II", "III", "IV"])
    pd.DataFrame({"patient_id": pids, "cohort": [sources[c] for c in cohort], "stage_4class": stages[y4],
                  "stage_3class": np.array(["I", "II", "III-IV"])[np.minimum(y4, 2)], "n_visits": visit_mask.sum(1),
                  "n_ct": (ct_index >= 0).sum(1), "n_pet": (pet_index >= 0).sum(1), "has_wsi": wsi_mask, "n_slides": wsi_n,
                  "has_genes": gen_mask, "progression_within_horizon": np.where(prog_valid, prog, -1)}
                 ).to_csv(os.path.join(a.out, "patients.csv"), index=False)
    pd.DataFrame(vrows).to_csv(os.path.join(a.out, "visits.csv"), index=False)
    by_cohort = {s: {"patients": int((cohort == k).sum()), "stage_4class_counts": np.bincount(y4[cohort == k], minlength=4).tolist()}
                 for k, s in enumerate(sources)}
    summary = {"patients": N, "visits": int(visit_mask.sum()), "cohorts": by_cohort,
               "stage_3class_counts": np.bincount(np.minimum(y4, 2), minlength=3).tolist(),
               "stage_4class_counts": np.bincount(y4, minlength=4).tolist(),
               "availability": {"CT_scans": int(len(ct_vols)), "PET_scans": int(len(pet_vols)),
                                "patients_with_CT": int((ct_index >= 0).any(1).sum()), "patients_with_PET": int((pet_index >= 0).any(1).sum()),
                                "patients_with_WSI": int(wsi_mask.sum()), "patients_with_genes": int(gen_mask.sum())},
               "clinical_columns": feats, "clinical_missing_fraction": {f: float(np.isnan(clin_arr[..., j][visit_mask]).mean()) for j, f in enumerate(feats)},
               "n_genes": int(gen.shape[1]), "wsi_feature_dim": int(d_wsi), "volume_shape": list(shape), "volume_spacing_mm": a.vol_spacing,
               "progression_horizon_days": a.horizon_days, "progression_valid": int(prog_valid.sum()),
               "progression_positive_rate": float(prog[prog_valid].mean()) if prog_valid.any() else None,
               "pet_without_suv_tags": int(sum(1 for v in suv_flags.values() if not v)),
               "failed_series": errors, "SYNTHETIC": False}
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "failed_series"}, indent=1))


if __name__ == "__main__":
    main()
