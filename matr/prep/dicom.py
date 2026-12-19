"""
CT and PET from TCIA DICOM downloads (NBIA Data Retriever folders) -> fixed-size uint8 volumes.

Steps
  1. index:   read every DICOM header (no pixels), group slices by SeriesInstanceUID
  2. select:  per patient and study date keep the best CT series and the best attenuation-corrected PET series
  3. load:    stack slices in patient coordinates, apply RescaleSlope/Intercept (CT -> HU, PET -> Bq/ml)
              and convert PET to body-weight SUV from the DICOM dose/time/weight tags
  4. resample one fixed physical box (default 48 x 64 x 64 voxels at 6 x 5.5 x 5.5 mm, about 29 x 35 x 35 cm)
              centred on the lungs found in the CT; PET from the same visit uses the same centre, so CT and
              PET of a visit cover the same anatomy
  5. scale:   CT window [-1000, 400] HU -> 0..255, PET SUV [0, 20] -> 0..255 (stored as uint8)
"""
import hashlib, os, pickle
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime

import numpy as np
import pydicom
from scipy import ndimage

from .ids import norm_id

SKIP_EXT = {".csv", ".json", ".txt", ".xml", ".xlsx", ".xls", ".zip", ".gz", ".tcia", ".npy", ".npz", ".pkl", ".md", ".png", ".jpg"}
CT_WINDOW = (-1000.0, 400.0)
SUV_MAX = 20.0


# ---------------------------------------------------------------- 1. index
def _header(path):
    try:
        ds = pydicom.dcmread(path, stop_before_pixels=True)
    except Exception:
        return None
    mod = str(getattr(ds, "Modality", ""))
    if mod not in ("CT", "PT"):
        return None
    if int(getattr(ds, "NumberOfFrames", 1) or 1) > 1:          # enhanced multi-frame objects are not handled
        return None
    ipp, iop, ps = getattr(ds, "ImagePositionPatient", None), getattr(ds, "ImageOrientationPatient", None), getattr(ds, "PixelSpacing", None)
    if ipp is None or iop is None or ps is None:
        return None
    return {"path": path, "patient": norm_id(getattr(ds, "PatientID", None)),
            "study_uid": str(getattr(ds, "StudyInstanceUID", "")), "series_uid": str(getattr(ds, "SeriesInstanceUID", "")),
            "study_date": str(getattr(ds, "StudyDate", "") or getattr(ds, "SeriesDate", "") or ""),
            "modality": mod, "desc": str(getattr(ds, "SeriesDescription", "")).upper(),
            "image_type": "\\".join(map(str, getattr(ds, "ImageType", []) or [])).upper(),
            "corrected": "\\".join(map(str, getattr(ds, "CorrectedImage", []) or [])).upper(),
            "frame_ref": str(getattr(ds, "FrameOfReferenceUID", "")),
            "ipp": tuple(float(v) for v in ipp), "iop": tuple(float(v) for v in iop),
            "shape": (int(ds.Rows), int(ds.Columns))}


def _files(roots):
    for root in roots:
        for d, _, fs in os.walk(root):
            for f in fs:
                if os.path.splitext(f)[1].lower() not in SKIP_EXT and not f.startswith("."):
                    yield os.path.join(d, f)


def index_series(roots, cache=None, workers=4):
    """Return {series_uid: dict(meta..., files=[...])} for every CT/PT series under the given folders."""
    if cache and os.path.exists(cache):
        return pickle.load(open(cache, "rb"))
    paths = list(_files(roots))
    print(f"[dicom] reading {len(paths)} file headers ...", flush=True)
    with ProcessPoolExecutor(workers) as ex:
        heads = [h for h in ex.map(_header, paths, chunksize=256) if h]
    series = {}
    for h in heads:
        s = series.setdefault(h["series_uid"], {k: h[k] for k in ("patient", "study_uid", "series_uid", "study_date", "modality",
                                                                   "desc", "image_type", "corrected", "frame_ref", "iop", "shape")} | {"slices": []})
        if h["shape"] == s["shape"] and np.allclose(h["iop"], s["iop"], atol=1e-3):
            s["slices"].append((h["ipp"], h["path"]))
    for s in series.values():                                    # one slice per position (drops repeated time frames)
        seen, keep = set(), []
        for ipp, p in s["slices"]:
            key = tuple(round(v, 2) for v in ipp)
            if key not in seen:
                seen.add(key); keep.append((ipp, p))
        s["slices"] = keep; s["n"] = len(keep)
    print(f"[dicom] {len(series)} CT/PT series from {len({s['patient'] for s in series.values()})} patients", flush=True)
    if cache:
        os.makedirs(os.path.dirname(cache) or ".", exist_ok=True)
        pickle.dump(series, open(cache, "wb"))
    return series


# ---------------------------------------------------------------- 2. select
def _ct_key(s):
    original = "ORIGINAL" in s["image_type"] and "SECONDARY" not in s["image_type"]
    return (original, "LOCALIZER" not in s["image_type"], s["n"])


def _pet_key(s):
    attn = "ATTN" in s["corrected"]
    nac = any(t in s["desc"] for t in ("NAC", "UNCORR", "NO AC", "NOAC", "NON AC", "NON-AC"))
    return (attn and not nac, not nac, "ORIGINAL" in s["image_type"], s["n"])


def select_visits(series, min_slices=20):
    """{patient: [(date, ct_series or None, pet_series or None), ...]} sorted by date."""
    groups = defaultdict(lambda: {"CT": [], "PT": []})
    for s in series.values():
        if s["n"] < min_slices or "LOCALIZER" in s["image_type"] or not s["patient"]:
            continue
        date = s["study_date"] or s["study_uid"]
        groups[(s["patient"], date)][s["modality"]].append(s)
    out = defaultdict(list)
    for (pid, date), g in groups.items():
        ct = max(g["CT"], key=_ct_key) if g["CT"] else None
        pet = max(g["PT"], key=_pet_key) if g["PT"] else None
        out[pid].append((date, ct, pet))
    return {p: sorted(v, key=lambda x: x[0]) for p, v in out.items()}


def days_between(d0, d1):
    try:
        return (datetime.strptime(d1[:8], "%Y%m%d") - datetime.strptime(d0[:8], "%Y%m%d")).days
    except Exception:
        return 0


# ---------------------------------------------------------------- 3. load
def load_series(s):
    """Return (volume float32 [k, rows, cols], geom) with intensities in HU (CT) or SUV (PET)."""
    xdir = np.array(s["iop"][:3]); ydir = np.array(s["iop"][3:]); n = np.cross(xdir, ydir)
    sl = sorted(s["slices"], key=lambda t: float(np.dot(t[0], n)))
    vol, first = [], None
    for ipp, p in sl:
        ds = pydicom.dcmread(p)
        first = first or ds
        a = ds.pixel_array.astype(np.float32) * float(getattr(ds, "RescaleSlope", 1) or 1) + float(getattr(ds, "RescaleIntercept", 0) or 0)
        vol.append(a)
    vol = np.stack(vol)
    suv_ok = True
    if s["modality"] == "PT":
        f = suv_factor(first)
        if f is None:                                            # no usable dose/weight/time: robust scaling instead
            suv_ok = False
            f = 5.0 / max(np.percentile(vol[vol > 0], 99.5) if (vol > 0).any() else 1.0, 1e-6)
        vol = vol * f
    ps = [float(v) for v in first.PixelSpacing]
    geom = {"ipp0": np.array(sl[0][0]), "pos": np.array([float(np.dot(t[0], n)) for t in sl]),
            "xdir": xdir, "ydir": ydir, "n": n, "row_sp": ps[0], "col_sp": ps[1]}
    return vol, geom, suv_ok


def _secs(t):
    """DICOM TM 'HHMMSS.ffffff' or DT 'YYYYMMDDHHMMSS.ffffff' -> seconds since midnight."""
    t = str(t).strip()
    if len(t.split(".")[0]) >= 14:
        t = t[8:]
    t = t.split("+")[0].split("-")[0]
    return int(t[0:2]) * 3600 + int(t[2:4] or 0) * 60 + float(t[4:] or 0)


def suv_factor(ds):
    """Multiplier from stored values to body-weight SUV, or None if the tags needed are missing."""
    units = str(getattr(ds, "Units", "")).upper()
    if units == "GML":
        return 1.0
    if (0x7053, 0x1000) in ds:                                   # Philips private SUV scale factor
        try:
            return float(ds[0x7053, 0x1000].value)
        except Exception:
            pass
    if units != "BQML":
        return None
    try:
        w = float(ds.PatientWeight)
        info = ds.RadiopharmaceuticalInformationSequence[0]
        dose, hl = float(info.RadionuclideTotalDose), float(info.RadionuclideHalfLife)
        start = info.get("RadiopharmaceuticalStartDateTime", None) or info.RadiopharmaceuticalStartTime
        scan = getattr(ds, "SeriesTime", None) or getattr(ds, "AcquisitionTime", None)
        decay = 1.0
        if str(getattr(ds, "DecayCorrection", "START")).upper() != "ADMIN":
            dt = _secs(scan) - _secs(start)
            if dt < 0:
                dt += 86400
            decay = 2 ** (-dt / hl)
        if w <= 0 or dose <= 0:
            return None
        return w * 1000.0 / (dose * decay)
    except Exception:
        return None


# ---------------------------------------------------------------- 4. centre + resample
def _to_patient(geom, k, i, j):
    """Fractional voxel index (slice k, row i, col j) -> patient coordinates (mm)."""
    pos = np.interp(k, np.arange(len(geom["pos"])), geom["pos"])
    base = geom["ipp0"] + (pos - geom["pos"][0]) * geom["n"]
    return base + j * geom["col_sp"] * geom["xdir"] + i * geom["row_sp"] * geom["ydir"]


def lung_centre(vol_hu, geom):
    """Centroid of the air inside the body (lungs); falls back to the body centroid."""
    v = vol_hu[:, ::2, ::2]
    air = v < -400
    lab, nl = ndimage.label(air)
    border = set(np.unique(np.concatenate([lab[:, 0, :].ravel(), lab[:, -1, :].ravel(), lab[:, :, 0].ravel(), lab[:, :, -1].ravel()])))
    sizes = ndimage.sum(air, lab, range(1, nl + 1)) if nl else []
    cand = [(sz, l) for l, sz in zip(range(1, nl + 1), sizes) if l not in border and sz > 500]
    if cand:
        keep = [l for _, l in sorted(cand, reverse=True)[:2]]
        k, i, j = np.argwhere(np.isin(lab, keep)).mean(0)
    else:
        body = v > -500
        if not body.any():
            k, i, j = (np.array(v.shape) - 1) / 2
        else:
            k, i, j = np.argwhere(body).mean(0)
    return _to_patient(geom, k, i * 2, j * 2)


def pet_centre_fallback(vol_suv, geom):
    """No CT at this visit: body centre in-plane; axially the lungs sit ~25 cm below the top of a whole-body scan."""
    body = vol_suv > 0.3
    k, i, j = np.argwhere(body).mean(0) if body.any() else (np.array(vol_suv.shape) - 1) / 2
    c = _to_patient(geom, k, i, j)
    zs = [_to_patient(geom, kk, 0, 0)[2] for kk in (0, len(geom["pos"]) - 1)]
    if max(zs) - min(zs) > 500:
        c[2] = max(zs) - 250.0
    return c


def resample(vol, geom, centre, shape, spacing, bg):
    """Sample a box of `shape` voxels at `spacing` mm around `centre` (patient mm).
    Axis 0 runs head->feet, axis 1 anterior->posterior, axis 2 patient right->left (radiological view)."""
    D, H, W = shape
    a = (np.arange(D) - (D - 1) / 2) * spacing[0]
    b = (np.arange(H) - (H - 1) / 2) * spacing[1]
    c = (np.arange(W) - (W - 1) / 2) * spacing[2]
    A, B, C = np.meshgrid(a, b, c, indexing="ij")
    P = np.stack([centre[0] + C, centre[1] + B, centre[2] - A], -1)          # x, y, z in mm
    rel = P - geom["ipp0"]
    j = rel @ geom["xdir"] / geom["col_sp"]
    i = rel @ geom["ydir"] / geom["row_sp"]
    s = P @ geom["n"]
    order = np.argsort(geom["pos"])
    k = np.interp(s, geom["pos"][order], order.astype(float), left=-10, right=len(order) + 10)
    return ndimage.map_coordinates(vol, [k, i, j], order=1, cval=bg, mode="constant").astype(np.float32)


def to_uint8(v, modality):
    lo, hi = CT_WINDOW if modality == "CT" else (0.0, SUV_MAX)
    return np.round((np.clip(v, lo, hi) - lo) / (hi - lo) * 255).astype(np.uint8)


# ---------------------------------------------------------------- jobs (run in worker processes)
def _cache_path(cache_dir, s, shape, spacing, centre):
    key = f"{s['series_uid']}|{shape}|{spacing}|{None if centre is None else np.round(centre, 1).tolist()}"
    return os.path.join(cache_dir, hashlib.md5(key.encode()).hexdigest() + ".npz") if cache_dir else None


def process_series(job):
    s, shape, spacing, centre, cache_dir = job
    cp = _cache_path(cache_dir, s, shape, spacing, centre)
    if cp and os.path.exists(cp):
        z = np.load(cp)
        return s["series_uid"], z["vol"], z["centre"], bool(z["suv_ok"]), None
    try:
        vol, geom, suv_ok = load_series(s)
        if centre is None:
            centre = lung_centre(vol, geom) if s["modality"] == "CT" else pet_centre_fallback(vol, geom)
        bg = CT_WINDOW[0] if s["modality"] == "CT" else 0.0
        out = to_uint8(resample(vol, geom, centre, shape, spacing, bg), s["modality"])
        if cp:
            np.savez_compressed(cp, vol=out, centre=centre, suv_ok=suv_ok)
        return s["series_uid"], out, np.asarray(centre), suv_ok, None
    except Exception as e:                                      # a broken series is skipped, not fatal
        return s["series_uid"], None, None, False, f"{type(e).__name__}: {e}"


def build_volumes(visits, shape, spacing, cache_dir=None, workers=4):
    """Process every selected CT first (to find the lung centre), then every PET using its visit's CT centre."""
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
    vols, centres, suv_flags, errors = {}, {}, {}, {}
    ct_jobs = [(ct, shape, spacing, None, cache_dir) for v in visits.values() for _, ct, _ in v if ct]
    with ProcessPoolExecutor(workers) as ex:
        for n, (uid, vol, c, ok, err) in enumerate(ex.map(process_series, ct_jobs), 1):
            if vol is None:
                errors[uid] = err
            else:
                vols[uid], centres[uid] = vol, c
            if n % 50 == 0:
                print(f"[dicom] CT {n}/{len(ct_jobs)}", flush=True)
        pet_jobs = []
        for v in visits.values():
            for _, ct, pet in v:
                if pet:
                    c = centres.get(ct["series_uid"]) if ct else None
                    pet_jobs.append((pet, shape, spacing, c, cache_dir))
        for n, (uid, vol, c, ok, err) in enumerate(ex.map(process_series, pet_jobs), 1):
            if vol is None:
                errors[uid] = err
            else:
                vols[uid], suv_flags[uid] = vol, ok
            if n % 50 == 0:
                print(f"[dicom] PET {n}/{len(pet_jobs)}", flush=True)
    print(f"[dicom] volumes: {len(vols)} ok, {len(errors)} failed", flush=True)
    return vols, suv_flags, errors
