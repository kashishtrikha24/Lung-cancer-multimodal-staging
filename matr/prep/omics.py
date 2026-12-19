"""
Gene expression and pathology-slide features.

Genes, either
  * GDC STAR-count files (*.rna_seq.augmented_star_gene_counts.tsv) + the GDC sample sheet, or
  * one matrix (genes x samples or samples x genes, e.g. a UCSC Xena TCGA-LUAD HTSeq/STAR TPM file).
  Values become log2(TPM + 1), protein-coding genes only (when the gene type is given), primary-tumour
  samples only, averaged per patient. The `n_genes` most variable genes are kept; that choice uses no
  labels, so it does not leak the stage into the test set.

Slides
  One feature file per slide (.npy / .pt / .h5) as written by extract_wsi_features.py, CLAM, or any
  other patch encoder: an [n_patches, d] array (mean-pooled here) or a [d] slide embedding.
  File names start with the slide barcode (TCGA-XX-XXXX-01Z-00-DX1...) so the patient is the first
  12 characters. Diagnostic (DX) slides are preferred; up to `max_slides` per patient are kept.
"""
import os, re
import numpy as np
import pandas as pd

from .ids import norm_id


# ---------------------------------------------------------------- genes
def _tumour_sample(barcode):
    """TCGA sample type code 01-09 = tumour; 01 = primary solid tumour."""
    m = re.match(r"^TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}-(\d{2})", str(barcode).upper())
    return m is None or 1 <= int(m.group(1)) <= 9


def read_star_counts(rna_dir, sample_sheet, value="tpm_unstranded"):
    ss = pd.read_csv(sample_sheet, sep="\t", dtype=str)
    ss = ss[ss["Sample Type"].astype(str).str.split(",").str[0].str.strip().eq("Primary Tumor")]
    f2case = {r["File Name"]: norm_id(str(r["Case ID"]).split(",")[0]) for _, r in ss.iterrows()}
    rows, names = {}, None
    for d, _, fs in os.walk(rna_dir):
        for f in fs:
            if f not in f2case:
                continue
            t = pd.read_csv(os.path.join(d, f), sep="\t", comment="#")
            t = t[~t["gene_id"].astype(str).str.startswith("N_")]
            if "gene_type" in t:
                t = t[t["gene_type"] == "protein_coding"]
            s = t.set_index("gene_id")[value].astype(float)
            names = t.set_index("gene_id")["gene_name"] if "gene_name" in t else None
            rows.setdefault(f2case[f], []).append(np.log2(s + 1))
    if not rows:
        raise ValueError(f"no STAR-count files from {sample_sheet} found under {rna_dir}")
    mat = pd.DataFrame({pid: pd.concat(v, axis=1).mean(1) for pid, v in rows.items()}).T
    if names is not None:
        mat.columns = [f"{names.get(g, g)}|{g}" for g in mat.columns]
    print(f"[genes] {mat.shape[0]} patients x {mat.shape[1]} genes from STAR counts", flush=True)
    return mat


def read_matrix(path):
    from .clinical import read_text_table
    t = read_text_table(path, sep="," if ".csv" in path else "\t", index_col=0)
    looks_sample = lambda xs: np.mean([bool(re.match(r"^TCGA-|^[A-Z]+-", str(x).upper())) for x in list(xs)[:50]]) > 0.5
    if looks_sample(t.columns) and not looks_sample(t.index):
        t = t.T                                                    # genes x samples -> samples x genes
    t = t[[_tumour_sample(s) for s in t.index]]
    t.index = [norm_id(s) for s in t.index]
    t = t.apply(pd.to_numeric, errors="coerce").groupby(level=0).mean()
    if np.nanmax(t.values) > 50:                                   # raw TPM/counts -> log2(x + 1)
        t = np.log2(t.clip(lower=0) + 1)
    print(f"[genes] {t.shape[0]} patients x {t.shape[1]} genes from {os.path.basename(path)}", flush=True)
    return t


def top_variable(mat, n):
    mat = mat.loc[:, mat.notna().all(0)]
    expressed = mat.columns[mat.mean(0) > 1.0] if (mat.mean(0) > 1.0).sum() >= n else mat.columns
    keep = mat[expressed].var(0).sort_values(ascending=False).index[:n]
    return mat[keep]


# ---------------------------------------------------------------- slides
def _load_feat(path):
    if path.endswith(".npy"):
        a = np.load(path)
    elif path.endswith(".pt"):
        import torch
        a = torch.load(path, map_location="cpu", weights_only=False)
        a = a["features"] if isinstance(a, dict) else a
        a = a.numpy() if hasattr(a, "numpy") else np.asarray(a)
    elif path.endswith((".h5", ".hdf5")):
        import h5py
        with h5py.File(path, "r") as h:
            a = h["features"][()] if "features" in h else h[list(h.keys())[0]][()]
    else:
        return None
    a = np.asarray(a, np.float32)
    return a.mean(0) if a.ndim == 2 else a.reshape(-1)


def read_slide_features(feat_dir, max_slides=4):
    per = {}
    for d, _, fs in os.walk(feat_dir):
        for f in sorted(fs):
            pid = norm_id(f)
            if not f.endswith((".npy", ".pt", ".h5", ".hdf5")) or pid is None or not _tumour_sample(f):
                continue
            per.setdefault(pid, []).append(os.path.join(d, f))
    out = {}
    for pid, paths in per.items():
        paths = sorted(paths, key=lambda p: ("-DX" not in os.path.basename(p).upper(), p))[:max_slides]
        embs = [e for e in (_load_feat(p) for p in paths) if e is not None]
        if embs:
            out[pid] = np.stack(embs)
    dims = {v.shape[1] for v in out.values()}
    if len(dims) > 1:
        raise ValueError(f"slide features have different sizes {dims}; use one encoder for every slide")
    print(f"[slides] {sum(len(v) for v in out.values())} slides from {len(out)} patients, d={dims.pop() if dims else 0}", flush=True)
    return out
