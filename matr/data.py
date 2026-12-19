"""Loads a MATR dataset file (real: prepare_real_data.py, or synthetic: generate_synthetic_data.py)
and serves patient mini-batches.

Real files store CT/PET packed (only scans that exist, plus an index per patient and visit) and may have
missing clinical values (NaN). Missing values are filled with the TRAINING-fold median before standardising,
so nothing from validation or test patients leaks into preprocessing.
"""
import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold, KFold, train_test_split

MODALITIES = ["CT", "PET", "WSI", "GEN", "CL"]
SYNTHETIC_CLIN_COLS = ["age", "sex_male", "pack_years", "ecog", "weight_loss_pct", "cea", "ldh", "hemoglobin", "bmi", "cough",
                       "histology_squamous", "cohort_b"]


class MATRData:
    def __init__(self, path):
        z = np.load(path, allow_pickle=False)
        t = lambda k: torch.from_numpy(np.ascontiguousarray(z[k]))
        self.synthetic = bool(z["synthetic"]) if "synthetic" in z else True
        self.name = str(z["dataset_name"]) if "dataset_name" in z else "synthetic"
        self.y3 = t("y3").long(); self.y4 = t("y4").long(); self.y2 = (self.y4 >= 2).long()   # 2-class: I-II vs III-IV
        self.prog = t("prog").float(); self.prog_valid = t("prog_valid").bool()
        self.visit_mask = t("visit_mask").bool(); self.dt = t("dt").float()
        self.clin_raw = t("clin").float()
        self.clin_cols = [str(c) for c in z["clin_cols"]] if "clin_cols" in z else SYNTHETIC_CLIN_COLS
        self.N, self.T = self.visit_mask.shape
        if "ct_vols" in z:                                   # packed layout (real data)
            self.ct_vols, self.ct_index = t("ct_vols"), t("ct_index").long()
            self.pet_vols, self.pet_index = t("pet_vols"), t("pet_index").long()
        else:                                                # dense layout (synthetic)
            ct, pet = z["ct"], z["pet"]
            cm, pm = z["ct_mask"], z["pet_mask"]
            self.ct_index = torch.from_numpy(np.where(cm, np.cumsum(cm.ravel()).reshape(cm.shape) - 1, -1)).long()
            self.pet_index = torch.from_numpy(np.where(pm, np.cumsum(pm.ravel()).reshape(pm.shape) - 1, -1)).long()
            self.ct_vols, self.pet_vols = torch.from_numpy(ct[cm]), torch.from_numpy(pet[pm])
        self.vol_shape = tuple((self.ct_vols if len(self.ct_vols) else self.pet_vols).shape[1:]) if (len(self.ct_vols) or len(self.pet_vols)) else (16, 24, 24)
        self.ct_mask = self.ct_index >= 0; self.pet_mask = self.pet_index >= 0
        self.wsi = t("wsi").float(); self.wsi_n = t("wsi_n").long(); self.wsi_mask = t("wsi_mask").bool()
        self.gen_raw = t("gen").float(); self.gen_mask = t("gen_mask").bool()
        self.cohort = t("cohort").long() if "cohort" in z else torch.zeros(self.N, dtype=torch.long)
        self.cohort_names = ([str(c) for c in z["cohort_names"]] if "cohort_names" in z
                             else [f"cohort_{k}" for k in range(int(self.cohort.max()) + 1)])
        self.patient_id = [str(p) for p in z["patient_id"]] if "patient_id" in z else [f"SYN-{i:05d}" for i in range(self.N)]
        self.n_genes, self.n_clin, self.d_wsi = self.gen_raw.shape[1], self.clin_raw.shape[2], self.wsi.shape[2]
        self.clin = torch.nan_to_num(self.clin_raw); self.gen = self.gen_raw.clone()
        self.clin_stats = None

    def dims(self):
        return {"n_genes": self.n_genes, "n_clin": self.n_clin, "d_wsi": self.d_wsi}

    def fit_preprocessing(self, train_idx):
        """Impute (median) and standardise clinical and gene features with TRAINING patients only."""
        train_idx = torch.as_tensor(train_idx)
        vm = self.visit_mask[train_idx]
        c = self.clin_raw[train_idx][vm]
        med = torch.nanmedian(c, 0).values if len(c) else torch.zeros(self.n_clin)
        med = torch.nan_to_num(med)
        filled = torch.where(torch.isnan(self.clin_raw), med, self.clin_raw)
        cf = torch.where(torch.isnan(c), med, c)
        mu, sd = (cf.mean(0), cf.std(0).nan_to_num(1.0).clamp_min(1e-6)) if len(cf) > 1 else (med, torch.ones_like(med))
        self.clin = (filled - mu) / sd * self.visit_mask[..., None]
        g = self.gen_raw[train_idx][self.gen_mask[train_idx]]
        if len(g) > 1:
            gmu, gsd = g.mean(0), g.std(0).clamp_min(1e-6)
            self.gen = (self.gen_raw - gmu) / gsd * self.gen_mask[:, None]
        self.clin_stats = (mu, sd, med)

    def _vols(self, vols, index):
        B, T = index.shape
        out = torch.zeros(B, T, *self.vol_shape, dtype=torch.uint8)
        has = index >= 0
        if has.any():
            out[has] = vols[index[has]]
        return out

    def batch(self, idx, n_classes=3):
        idx = torch.as_tensor(idx)
        vm = self.visit_mask[idx]
        first = torch.zeros_like(vm); first[:, 0] = True         # WSI and genes are baseline (visit 1) measurements
        masks = torch.stack([
            self.ct_mask[idx], self.pet_mask[idx],
            first & self.wsi_mask[idx][:, None], first & self.gen_mask[idx][:, None], vm], -1).float()  # B,T,5
        return {
            "ct": self._vols(self.ct_vols, self.ct_index[idx]).float().div(255).unsqueeze(2),   # B,T,1,D,H,W
            "pet": self._vols(self.pet_vols, self.pet_index[idx]).float().div(255).unsqueeze(2),
            "wsi": self.wsi[idx], "wsi_n": self.wsi_n[idx],
            "gen": self.gen[idx], "clin": self.clin[idx], "dt": self.dt[idx],
            "masks": masks, "visit_mask": vm,
            "y": {2: self.y2, 3: self.y3, 4: self.y4}[n_classes][idx],
            "prog": self.prog[idx], "prog_valid": self.prog_valid[idx].float(),
        }


def make_splits(data, n_folds=5, test_size=0.2, seed=42):
    """Held-out test set + patient-level folds, stratified by 4-class stage and cohort when every group is
    big enough, otherwise by stage only, otherwise unstratified. Returns dev_idx, test_idx, [(train, val), ...]."""
    y = data.y4.numpy(); co = data.cohort.numpy()
    idx = np.arange(data.N)

    def strat(labels, n_needed):
        _, cnt = np.unique(labels, return_counts=True)
        return labels if cnt.min() >= n_needed else None

    key = np.array([f"{a}_{b}" for a, b in zip(y, co)])
    s = strat(key, 2 * n_folds)
    if s is None:
        s = strat(y, 2 * n_folds)
    dev_idx, test_idx = train_test_split(idx, test_size=test_size, stratify=s, random_state=seed)
    sd = s[dev_idx] if s is not None else None
    if sd is not None and np.unique(sd, return_counts=True)[1].min() >= n_folds:
        folds = list(StratifiedKFold(n_folds, shuffle=True, random_state=seed).split(dev_idx, sd))
    else:
        folds = list(KFold(n_folds, shuffle=True, random_state=seed).split(dev_idx))
    return dev_idx, test_idx, [(dev_idx[a], dev_idx[b]) for a, b in folds]
