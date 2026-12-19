"""
Synthetic multimodal lung-cancer dataset for MATR.

EVERYTHING PRODUCED BY THIS SCRIPT IS SYNTHETIC. No real patient data is used.
Accuracies measured on it show that the code learns a planted signal; they say
nothing about real clinical performance.

Each synthetic patient has a hidden stage (I, II, III, IV) and a hidden tumour
growth rate. Every modality is a noisy, partial view of those hidden factors,
so no single modality is enough and fusion helps:

  CT   3D volume (16x24x24): primary tumour size (T) and enlarged nodes (N)
  PET  3D volume (16x24x24): tumour uptake, nodal uptake, distant hot spot (M)
  WSI  1-4 slide embeddings (768-d), as a frozen slide encoder would produce
  GEN  2,000 gene-expression values (a scaled-down stand-in for 10,270)
  CL   12 clinical variables per visit

Patients have 1-4 visits with irregular time gaps. Modalities go missing at
realistic rates. Progression within 730 days depends on stage and growth rate;
about a quarter of patients have no valid follow-up label.

Usage:  python generate_synthetic_data.py --n 3000 --seed 7 --out data/synthetic
"""
import argparse, json, os
import numpy as np
import pandas as pd

D, H, W = 16, 24, 24
TMAX, SMAX, NGENES = 4, 4, 2000
CLIN_COLS = ["age", "sex_male", "pack_years", "ecog", "weight_loss_pct", "cea",
             "ldh", "hemoglobin", "bmi", "cough", "histology_squamous", "cohort_b"]


def ball(shape, c, r, sharp=1.5):
    zz, yy, xx = np.meshgrid(*[np.arange(s) for s in shape], indexing="ij")
    d = np.sqrt(((zz - c[0]) * 1.5) ** 2 + (yy - c[1]) ** 2 + (xx - c[2]) ** 2)
    return 1.0 / (1.0 + np.exp((d - r) * sharp))


def lung_background(rng):
    zz, yy, xx = np.meshgrid(np.arange(D), np.arange(H), np.arange(W), indexing="ij")
    left = ((zz - 8) / 7.5) ** 2 + ((yy - 12) / 9) ** 2 + ((xx - 7) / 5) ** 2 < 1
    right = ((zz - 8) / 7.5) ** 2 + ((yy - 12) / 9) ** 2 + ((xx - 17) / 5) ** 2 < 1
    body = np.full((D, H, W), 0.55)
    body[left | right] = 0.12
    return body, left | right


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="data/synthetic")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    N = a.n
    os.makedirs(a.out, exist_ok=True)

    # ---- hidden factors: balanced 3-class target (I, II, III-IV) ----
    per = N // 3
    stage4 = np.array([0] * per + [1] * per + [2] * (per // 2) + [3] * (per - per // 2))
    N = len(stage4)
    rng.shuffle(stage4)
    stage3 = np.minimum(stage4, 2)
    sev = stage4 + rng.normal(0, 0.3, N)          # continuous severity seen by modalities
    growth = rng.normal(0, 1, N)                     # hidden growth rate
    T = np.clip(np.round(0.8 * sev + rng.normal(0.8, 0.6, N)), 1, 4)       # tumour size class
    Nn = np.clip(np.round(0.75 * sev + rng.normal(-0.3, 0.6, N)), 0, 3)    # nodal burden
    M = (stage4 == 3) & (rng.random(N) < 0.8) | ((stage4 == 2) & (rng.random(N) < 0.08))
    cohort = (rng.random(N) < 0.4).astype(int)       # two "source cohorts" -> batch effect

    # ---- visits ----
    n_vis = rng.choice([1, 2, 3, 4], size=N, p=[0.35, 0.3, 0.2, 0.15])
    visit_mask = np.zeros((N, TMAX), bool)
    dt = np.zeros((N, TMAX), np.float32)              # years since previous visit
    for i in range(N):
        visit_mask[i, :n_vis[i]] = True
        dt[i, 1:n_vis[i]] = rng.uniform(0.15, 0.8, n_vis[i] - 1)
    t_abs = np.cumsum(dt, 1)

    # ---- availability (missing modalities) ----
    ct_mask = visit_mask & (rng.random((N, TMAX)) < 0.6)
    pet_mask = visit_mask & (rng.random((N, TMAX)) < 0.5)
    wsi_mask = rng.random(N) < 0.85                  # baseline only
    gen_mask = rng.random(N) < 0.75                  # baseline only

    # ---- CT and PET volumes ----
    ct = np.zeros((N, TMAX, D, H, W), np.uint8)
    pet = np.zeros((N, TMAX, D, H, W), np.uint8)
    for i in range(N):
        bg, lung = lung_background(rng)
        cand = np.argwhere(lung[3:13, 5:19, :])
        c = cand[rng.integers(len(cand))] + np.array([3, 5, 0])
        node_c = np.array([8 + rng.integers(-2, 3), 12 + rng.integers(-2, 3), 12])  # mediastinum
        met_c = np.array([rng.integers(3, 13), rng.integers(3, 21), rng.choice([2, 21])])
        for t in range(n_vis[i]):
            g = 1 + 0.25 * growth[i] * t_abs[i, t]    # growth over time
            r = max(0.8, (0.9 + 0.55 * T[i]) * g + rng.normal(0, 0.35))
            if ct_mask[i, t]:
                v = bg + 0.45 * ball((D, H, W), c, r)
                if Nn[i] > 0:
                    v += 0.35 * ball((D, H, W), node_c, 0.6 + 0.45 * Nn[i] + rng.normal(0, 0.3))
                v += rng.normal(0, 0.12, v.shape)
                ct[i, t] = np.clip(v * 255, 0, 255).astype(np.uint8)
            if pet_mask[i, t]:
                u = 0.05 + rng.normal(0, 0.05, (D, H, W))
                u += (0.25 + 0.12 * sev[i] + 0.08 * growth[i]) * ball((D, H, W), c, r * 0.8)
                if Nn[i] > 0:
                    u += (0.10 + 0.08 * Nn[i]) * ball((D, H, W), node_c, 1.2)
                if M[i]:
                    u += rng.uniform(0.25, 0.5) * ball((D, H, W), met_c, rng.uniform(1.0, 2.0))
                u += rng.normal(0, 0.06, u.shape)
                pet[i, t] = np.clip(u * 255, 0, 255).astype(np.uint8)

    # ---- WSI slide embeddings (frozen slide encoder output) ----
    proto = rng.normal(0, 1, (2, 768)) / np.sqrt(768) * 8      # grade and invasion directions
    wsi = np.zeros((N, SMAX, 768), np.float16)
    wsi_n = np.zeros(N, np.int64)
    for i in range(N):
        if not wsi_mask[i]:
            continue
        S = rng.integers(1, SMAX + 1); wsi_n[i] = S
        grade = 0.55 * sev[i] + rng.normal(0, 0.55)
        invasion = 0.45 * T[i] + 0.3 * Nn[i] + rng.normal(0, 0.6)
        base = grade * proto[0] + invasion * proto[1] + rng.normal(0, 1, 768)
        for s in range(S):
            wsi[i, s] = (base + rng.normal(0, 1.0, 768)).astype(np.float16)

    # ---- gene expression (2,000 genes, low-rank signal + batch effect) ----
    gen = rng.normal(0, 1, (N, NGENES)).astype(np.float32)
    load_stage = rng.normal(0, 1, NGENES) * (rng.random(NGENES) < 0.03)
    load_grow = rng.normal(0, 1, NGENES) * (rng.random(NGENES) < 0.03)
    batch = rng.normal(0, 0.6, NGENES)
    gen += 0.42 * (sev - 1.5)[:, None] * load_stage + 0.55 * growth[:, None] * load_grow
    gen += cohort[:, None] * batch
    gen[~gen_mask] = 0

    # ---- clinical, per visit ----
    clin = np.zeros((N, TMAX, len(CLIN_COLS)), np.float32)
    age = rng.normal(66, 9, N); male = rng.random(N) < 0.55
    pack = np.clip(rng.gamma(2, 15, N), 0, 150); hist = rng.random(N) < 0.35
    bmi = rng.normal(26, 4, N)
    for t in range(TMAX):
        p = sev + 0.2 * growth * t_abs[:, t]
        clin[:, t] = np.stack([
            age + t_abs[:, t], male, pack,
            np.clip(np.round(0.35 * p + rng.normal(0.3, 0.8, N)), 0, 4),
            np.clip(1.6 * p + rng.normal(0, 3.5, N), 0, None),
            np.exp(0.9 + 0.25 * p + 0.6 * M + rng.normal(0, 0.6, N)),
            180 + 15 * p + 50 * M + rng.normal(0, 40, N),
            13.8 - 0.25 * p + rng.normal(0, 1.2, N),
            bmi - 0.4 * p * t_abs[:, t],
            rng.random(N) < (0.3 + 0.08 * p),
            hist, cohort], 1)
    clin[~visit_mask] = 0

    # ---- progression within 730 days of last visit ----
    logit = 1.1 * (sev - 1.5) + 1.6 * growth + rng.normal(0, 0.7, N)
    prog = (logit > np.median(logit)).astype(np.int64)
    prog_valid = rng.random(N) < 0.75

    np.savez_compressed(os.path.join(a.out, "matr_synthetic.npz"),
        y3=stage3, y4=stage4, prog=prog, prog_valid=prog_valid,
        visit_mask=visit_mask, dt=dt, clin=clin,
        ct=ct, ct_mask=ct_mask, pet=pet, pet_mask=pet_mask,
        wsi=wsi, wsi_n=wsi_n, wsi_mask=wsi_mask, gen=gen, gen_mask=gen_mask, cohort=cohort)

    # human-readable tables
    rows = []
    for i in range(N):
        for t in range(n_vis[i]):
            rows.append({"patient_id": f"SYN-{i:05d}", "visit": t + 1, "years_since_prev": round(float(dt[i, t]), 3),
                         **{c: round(float(clin[i, t, j]), 3) for j, c in enumerate(CLIN_COLS)},
                         "has_ct": bool(ct_mask[i, t]), "has_pet": bool(pet_mask[i, t])})
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "clinical_visits.csv"), index=False)
    pd.DataFrame({"patient_id": [f"SYN-{i:05d}" for i in range(N)], "stage_4class": np.array(["I", "II", "III", "IV"])[stage4],
                  "stage_3class": np.array(["I", "II", "III-IV"])[stage3], "n_visits": n_vis,
                  "has_wsi": wsi_mask, "n_slides": wsi_n, "has_genes": gen_mask,
                  "progression_730d": np.where(prog_valid, prog, -1)}).to_csv(os.path.join(a.out, "patients.csv"), index=False)
    summary = {"patients": int(N), "visits": int(visit_mask.sum()),
               "stage_3class_counts": np.bincount(stage3).tolist(), "stage_4class_counts": np.bincount(stage4).tolist(),
               "availability": {"CT_visits": float(ct_mask.sum() / visit_mask.sum()), "PET_visits": float(pet_mask.sum() / visit_mask.sum()),
                                "WSI_patients": float(wsi_mask.mean()), "GENES_patients": float(gen_mask.mean()), "CLINICAL": 1.0},
               "progression_valid": float(prog_valid.mean()), "progression_positive_rate": float(prog[prog_valid].mean()),
               "seed": a.seed, "SYNTHETIC": True}
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
