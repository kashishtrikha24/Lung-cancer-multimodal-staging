"""
Clinical tables -> one row per patient with the same standard columns for every cohort.

Standard columns
  stage4                0..3 for AJCC stage I..IV (NaN if unknown; sub-stages A/B are merged)
  age, sex_male, pack_years, ever_smoker, ecog, bmi, histology_squamous      (NaN when missing)
  prog_label, prog_valid   progression (or death) within `horizon` days of diagnosis / enrolment;
                           valid only if the event happened in the window or follow-up reached it

Readers
  read_gdc(...)      TCGA via the GDC portal "Clinical" download (clinical.tsv, follow_up.tsv, exposure.tsv);
                     handles both the old column names (case_submitter_id, ...) and the newer dotted ones
                     (cases.submitter_id, diagnoses.ajcc_pathologic_stage, ...). Optional TCGA-CDR table
                     (Liu et al., Cell 2018) gives the recommended progression-free interval (PFI).
  read_mapped(...)   any other spreadsheet(s), e.g. the two ACRIN 6668 clinical XLS file sets from TCIA,
                     through a small JSON file that says which column holds which field
                     (see configs/acrin_6668_mapping.json and `prepare_real_data.py --inspect`).
"""
import json, os, re
import numpy as np
import pandas as pd

from .ids import norm_id

FEATURES = ["age", "sex_male", "pack_years", "ever_smoker", "ecog", "bmi", "histology_squamous"]
NA = ["'--", "--", "not reported", "Not Reported", "unknown", "Unknown", "NA", "N/A", "", "[Not Available]",
      "[Not Applicable]", "[Unknown]", "[Not Evaluated]", "[Discrepancy]"]


def parse_stage(s):
    """'Stage IIIA' / 'IIB' / '3' / 'Stage IV' -> 0..3; anything else (0, occult, X, missing) -> NaN."""
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return np.nan
    t = re.sub(r"[^A-Z0-9]", "", str(s).upper().replace("STAGE", ""))
    if t.startswith("IS"):                                           # carcinoma in situ
        return np.nan
    m = re.match(r"^(IV|III|II|I)(?![IV])", t)
    if m:
        return {"I": 0, "II": 1, "III": 2, "IV": 3}[m.group(1)]
    m = re.match(r"^([1-4])", t)
    return float(int(m.group(1)) - 1) if m else np.nan


def progression_label(event, event_days, followup_days, horizon):
    """1 = progression/death within horizon; 0 = followed past horizon without one; invalid otherwise."""
    if event == 1 and pd.notna(event_days) and event_days <= horizon:
        return 1, True
    if (pd.notna(followup_days) and followup_days >= horizon) or (event == 1 and pd.notna(event_days) and event_days > horizon):
        return 0, True
    return 0, False


# ---------------------------------------------------------------- GDC / TCGA
def read_text_table(path, **kw):
    """Read a CSV/TSV whether or not a '.gz' file is really gzipped (browsers often unpack but keep the name)."""
    try:
        return pd.read_csv(path, compression="infer", **kw)
    except (OSError, EOFError, UnicodeDecodeError, pd.errors.ParserError):
        return pd.read_csv(path, compression=None, **kw)


def _read_tsv(path):
    df = read_text_table(path, sep="\t", dtype=str, na_values=NA, keep_default_na=True)
    for c in ("cases.submitter_id", "case_submitter_id", "submitter_id", "bcr_patient_barcode",
              "submitter_id.samples", "_PATIENT", "sampleID", "sample", "samples", "xena_sample"):   # GDC and UCSC Xena layouts
        if c in df.columns:
            df["_id"] = df[c].map(norm_id)
            return df
    raise ValueError(f"{path}: no case ID column (expected case_submitter_id or cases.submitter_id)")


def _field(df, *names, numeric=False):
    """First non-null value per row across every column whose name (or last dotted part) matches."""
    # GDC uses entity.field (diagnoses.ajcc_pathologic_stage); UCSC Xena uses field.entity (ajcc_pathologic_stage.diagnoses)
    cols = [c for c in df.columns if c in names or c.split(".")[-1] in names or c.split(".")[0] in names]
    if not cols:
        return pd.Series(np.nan, index=df.index)
    s = df[cols[0]]
    for c in cols[1:]:
        s = s.combine_first(df[c])
    return pd.to_numeric(s, errors="coerce") if numeric else s


def read_gdc(clinical_tsv, follow_up_tsv=None, exposure_tsv=None, cdr=None, horizon=730):
    frames = [_read_tsv(clinical_tsv)] + [_read_tsv(p) for p in (follow_up_tsv, exposure_tsv) if p]
    df = pd.concat(frames, ignore_index=True, sort=False)
    out = pd.DataFrame({"_id": df["_id"]})
    out["stage4"] = _field(df, "ajcc_pathologic_stage").map(parse_stage)
    out["stage4"] = out["stage4"].fillna(_field(df, "ajcc_clinical_stage").map(parse_stage))
    out["stage4"] = out["stage4"].fillna(_field(df, "tumor_stage", "pathologic_stage").map(parse_stage))   # older Xena names
    age = _field(df, "age_at_index", "age_at_initial_pathologic_diagnosis", numeric=True)
    out["age"] = age.fillna(_field(df, "age_at_diagnosis", numeric=True) / 365.25)
    sex = _field(df, "gender", "sex").str.lower()
    out["sex_male"] = sex.map({"male": 1.0, "female": 0.0})
    out["pack_years"] = _field(df, "pack_years_smoked", "number_pack_years_smoked", numeric=True)
    smk = _field(df, "tobacco_smoking_status", "tobacco_smoking_history").astype(str).str.lower().str.replace(r"\.0$", "", regex=True)
    out["ever_smoker"] = np.where(smk.str.contains("non-smoker|never|^1$|lifelong"), 0.0,
                                  np.where(smk.str.contains("smoker|reformed|^[2345]$"), 1.0, np.nan))
    out["ecog"] = _field(df, "ecog_performance_status", "eastern_cancer_oncology_group", numeric=True)
    out["bmi"] = _field(df, "bmi", numeric=True)
    hist = _field(df, "primary_diagnosis", "histological_type").astype(str).str.lower()
    out["histology_squamous"] = np.where(hist.str.contains("squamous"), 1.0, np.where(hist.isin(["nan", "none"]), np.nan, 0.0))
    # progression: progression/recurrence or death, days from diagnosis
    pr = _field(df, "progression_or_recurrence").astype(str).str.lower().eq("yes")
    pdays = _field(df, "days_to_progression", numeric=True).combine_first(_field(df, "days_to_recurrence", numeric=True))
    pdays = pdays.combine_first(_field(df, "days_to_new_tumor_event_after_initial_treatment", numeric=True))   # legacy TCGA
    out["_prog_days"] = np.where(pr | pdays.notna(), pdays, np.nan)
    dead = _field(df, "vital_status").astype(str).str.lower().isin(["dead", "deceased"])
    out["_death_days"] = np.where(dead, _field(df, "days_to_death", numeric=True), np.nan)
    out["_fu_days"] = _field(df, "days_to_last_follow_up", "days_to_last_followup", numeric=True).combine_first(_field(df, "days_to_follow_up", numeric=True))
    agg = {c: "first" for c in ["stage4"] + FEATURES}
    agg.update({"_prog_days": "min", "_death_days": "min", "_fu_days": "max"})
    p = out.dropna(subset=["_id"]).groupby("_id").agg(agg)
    lab = []
    for pid, r in p.iterrows():
        ev_days = np.nanmin([r["_prog_days"], r["_death_days"]]) if pd.notna(r["_prog_days"]) or pd.notna(r["_death_days"]) else np.nan
        ev = int(pd.notna(ev_days))
        fu = np.nanmax([r["_fu_days"], ev_days]) if pd.notna(r["_fu_days"]) or pd.notna(ev_days) else np.nan
        lab.append(progression_label(ev, ev_days, fu, horizon))
    p["prog_label"], p["prog_valid"] = [l for l, _ in lab], [v for _, v in lab]
    if cdr:                                                           # TCGA-CDR PFI overrides the GDC-derived label
        c = pd.read_excel(cdr) if cdr.endswith((".xlsx", ".xls")) else read_text_table(cdr, sep=None, engine="python")
        idc = next((k for k in ("bcr_patient_barcode", "_PATIENT", "sample") if k in c.columns), None)
        if idc is None or "PFI" not in c.columns:
            raise ValueError(f"{cdr}: expected a patient column (bcr_patient_barcode or _PATIENT) and PFI / PFI.time")
        c["_id"] = c[idc].map(norm_id)
        c = c.drop_duplicates("_id")
        c = c.set_index("_id")
        for pid in p.index.intersection(c.index):
            ev, t = pd.to_numeric(c.at[pid, "PFI"], errors="coerce"), pd.to_numeric(c.at[pid, "PFI.time"], errors="coerce")
            if pd.notna(ev) and pd.notna(t):
                p.at[pid, "prog_label"], p.at[pid, "prog_valid"] = progression_label(int(ev), t if ev == 1 else np.nan, t, horizon)
    p["source"] = "TCGA"
    return p[["stage4"] + FEATURES + ["prog_label", "prog_valid", "source"]]


# ---------------------------------------------------------------- mapped spreadsheets (ACRIN 6668 etc.)
def _load_table(path, sheet=None):
    if path.endswith((".xlsx", ".xls")):
        return pd.read_excel(path, sheet_name=sheet if sheet is not None else 0, dtype=str)
    return pd.read_csv(path, sep=None, engine="python", dtype=str)


def inspect(paths):
    """Print every sheet and column with a few example values, to fill in a mapping JSON."""
    for p in paths:
        sheets = pd.ExcelFile(p).sheet_names if p.endswith((".xlsx", ".xls")) else [None]
        for sh in sheets:
            df = _load_table(p, sh)
            print(f"\n=== {os.path.basename(p)}" + (f" / sheet '{sh}'" if sh else "") + f": {len(df)} rows")
            for c in df.columns:
                ex = df[c].dropna().astype(str).unique()[:4]
                print(f"  {c!r:40s} e.g. {', '.join(ex)}")


def _apply(spec, df):
    """Evaluate one field spec on a table. spec is a column name, or a dict with
    column + optional map / contains / scale, or date_column + baseline_date_column (-> days)."""
    if spec is None:
        return None
    if isinstance(spec, str):
        spec = {"column": spec}
    if "date_column" in spec:
        if spec["date_column"] not in df or spec["baseline_date_column"] not in df:
            return None
        d1 = pd.to_datetime(df[spec["date_column"]], errors="coerce")
        d0 = pd.to_datetime(df[spec["baseline_date_column"]], errors="coerce")
        return (d1 - d0).dt.days.astype(float)
    col = spec["column"]
    if col not in df:
        return None
    s = df[col]
    if "map" in spec:
        m = {str(k).strip().upper(): v for k, v in spec["map"].items()}
        return s.map(lambda v: m.get(str(v).strip().upper(), np.nan) if pd.notna(v) else np.nan).astype(float)
    if "contains" in spec:
        def f(v):
            if pd.isna(v):
                return np.nan
            for k, val in spec["contains"].items():
                if str(k).lower() in str(v).lower():
                    return val
            return spec.get("default", np.nan)
        return s.map(f).astype(float)
    if spec.get("type") == "stage":
        return s.map(parse_stage)
    return pd.to_numeric(s, errors="coerce") * float(spec.get("scale", 1.0))


def read_mapped(mapping_json, horizon=730):
    cfg = json.load(open(mapping_json))
    base = os.path.dirname(os.path.abspath(mapping_json))
    fields = cfg["fields"]
    parts, found = [], set()
    for f in cfg["files"]:
        path = f["path"] if os.path.isabs(f["path"]) else os.path.join(base, f["path"])
        df = _load_table(path, f.get("sheet"))
        idc = f.get("id_column", cfg.get("id_column"))
        if idc not in df:
            raise ValueError(f"{path}: id column {idc!r} not found; columns are {list(df.columns)[:30]} ...")
        fmt = f.get("id_format", cfg.get("id_format"))
        ids = df[idc].map(lambda v: (fmt.format(int(float(v))) if fmt and str(v).replace(".", "").isdigit() else v))
        part = pd.DataFrame({"_id": ids.map(norm_id)})
        for name, spec in fields.items():
            if name.startswith("_"):
                continue
            v = _apply(spec, df)
            if v is not None:
                part[name] = v.values; found.add(name)
        parts.append(part)
    missing = [k for k, v in fields.items() if v is not None and not k.startswith("_") and k not in found]
    if missing:
        print(f"[clinical] {os.path.basename(mapping_json)}: columns not found for {missing} (left empty)", flush=True)
    if "stage" not in found and "stage4" not in found:
        raise ValueError(f"{mapping_json}: the stage column was not found in any file; run --inspect and fix the mapping")
    df = pd.concat(parts, ignore_index=True, sort=False).dropna(subset=["_id"])
    p = df.groupby("_id").first()
    for c in ["stage4"] + FEATURES + ["progression_event", "progression_days", "death_event", "death_days", "followup_days"]:
        if c not in p:
            p[c] = np.nan
    if "stage" in p:
        p["stage4"] = p["stage"].combine_first(p["stage4"])
    lab = []
    for _, r in p.iterrows():
        cands = [d for e, d in ((r["progression_event"], r["progression_days"]), (r["death_event"], r["death_days"]))
                 if e == 1 and pd.notna(d)]
        ev_days = min(cands) if cands else np.nan
        lab.append(progression_label(int(bool(cands)), ev_days, r["followup_days"], horizon))
    p["prog_label"], p["prog_valid"] = [l for l, _ in lab], [v for _, v in lab]
    p["source"] = cfg.get("cohort_name", os.path.splitext(os.path.basename(mapping_json))[0])
    return p[["stage4"] + FEATURES + ["prog_label", "prog_valid", "source"]]
