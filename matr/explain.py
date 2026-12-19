"""
Explanations for the trained MATR fold models on the held-out test set (real or synthetic data):
  - input ablation: test accuracy when each modality is removed (mask set to 0)
  - mean gate value per modality block (how much of each input the gate passes)
  - temporal attention alpha_t by visit
  - clinical-variable importance by permutation (a model-agnostic stand-in for SHAP)
  - Grad-CAM on the last 3D CNN block of the CT and PET encoders (saved as PNG)
"""
import argparse, json, os
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score

from .data import MATRData, MODALITIES
from .model import MATR

def load_models(run_dir, data):
    """Load the fold models and rebuild each fold's preprocessing from the splits train.py saved."""
    sp = np.load(os.path.join(run_dir, "splits.npz"))
    ms, f = [], 0
    while os.path.exists(os.path.join(run_dir, f"model_fold{f}.pt")):
        data.fit_preprocessing(sp[f"train_{f}"])
        ck = torch.load(os.path.join(run_dir, f"model_fold{f}.pt"), weights_only=False)
        m = MATR(**ck["model_kwargs"]); m.load_state_dict(ck["state_dict"]); m.eval()
        ms.append((m, (data.clin.clone(), data.gen.clone())))
        f += 1
    if not ms:
        raise SystemExit(f"no model_fold*.pt in {run_dir}; train with --save_models first")
    return ms, ck["model_kwargs"]["n_classes"]


def predict(models, data, idx, force_mask=None, clin_override=None, n_classes=3):
    P, G, A = [], [], []
    for m, (clin, gen) in models:
        data.clin, data.gen = clin.clone(), gen
        if clin_override is not None:
            data.clin[idx] = clin_override(data.clin[idx].clone())
        with torch.no_grad():
            b = data.batch(idx, n_classes)
            out = m(b, force_mask=force_mask)
        P.append(out["logits"].softmax(-1)); G.append(out["gate"]); A.append(out["alpha"])
    return torch.stack(P).mean(0).numpy(), torch.stack(G).mean(0), torch.stack(A).mean(0), b


def gradcam(model, b, i, k, t=0):
    """Grad-CAM for patient i, visit t, modality k (0=CT, 1=PET)."""
    enc = model.enc_ct if k == 0 else model.enc_pet
    x = (b["ct"] if k == 0 else b["pet"])[i, t:t + 1].clone()
    model.zero_grad()
    with torch.enable_grad():
        z = enc(x)
        cls = b["y"][i].item()
        score = model.aux[k](z)[0, cls]          # A_k head: stage score from this modality
        maps = enc.last_maps
        score.backward()
    w = maps.grad.mean(dim=(2, 3, 4), keepdim=True)
    cam = torch.relu((w * maps).sum(1))[0].detach()
    cam = torch.nn.functional.interpolate(cam[None, None], size=x.shape[-3:], mode="trilinear")[0, 0]
    return x[0, 0].numpy(), (cam / cam.max().clamp_min(1e-8)).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="results/matr_all5_gated")
    ap.add_argument("--data", default="data/real/matr_real.npz")
    ap.add_argument("--out", default=None, help="default: <results dir>/explain")
    a = ap.parse_args()
    run_dir = a.run
    out_dir = a.out or os.path.join(os.path.dirname(os.path.normpath(run_dir)), "explain")
    os.makedirs(out_dir, exist_ok=True)
    data = MATRData(a.data)
    test_idx = np.load(os.path.join(run_dir, "splits.npz"))["test_idx"]
    models, C = load_models(run_dir, data)
    y = {2: data.y2, 3: data.y3, 4: data.y4}[C].numpy()[test_idx]
    pr = lambda **kw: predict(models, data, test_idx, n_classes=C, **kw)
    P, G, A, b = pr()
    base = accuracy_score(y, P.argmax(1))
    res = {"dataset": data.name, "SYNTHETIC_DATA": data.synthetic, "n_test": int(len(test_idx)), "test_accuracy_all_inputs": base,
           "ablation": {}, "mean_gate": {}, "attention_by_visit": {}, "clinical_permutation_importance": {}}
    for k, name in enumerate(MODALITIES):
        fm = torch.ones(5); fm[k] = 0
        Pk, _, _, _ = pr(force_mask=fm)
        res["ablation"][f"without_{name}"] = {"accuracy": accuracy_score(y, Pk.argmax(1)), "drop": base - accuracy_score(y, Pk.argmax(1))}
    d = 128; vm = b["visit_mask"]
    if G is not None:
        for k, name in enumerate(MODALITIES):
            present = b["masks"][..., k].bool() & vm
            if present.any():
                gk = G[..., k * d:(k + 1) * d].mean(-1)
                res["mean_gate"][name] = float(gk[present].mean())
    multi = vm.sum(1) > 1
    for t in range(vm.shape[1]):
        sel = multi & vm[:, t]
        if sel.any():
            res["attention_by_visit"][f"visit_{t+1}"] = float(A[sel, t].mean())
    rng = np.random.default_rng(0)
    for j, c in enumerate(data.clin_cols):
        def perm(x, j=j):
            x[..., j] = x[torch.as_tensor(rng.permutation(len(x))), :, j]; return x
        Pj, _, _, _ = pr(clin_override=perm)
        res["clinical_permutation_importance"][c] = base - accuracy_score(y, Pj.argmax(1))
    json.dump(res, open(os.path.join(out_dir, "explanations.json"), "w"), indent=1)

    # Grad-CAM figure: one test patient per class that has CT and PET at the same visit
    m0, (clin0, gen0) = models[0]
    data.clin, data.gen = clin0.clone(), gen0
    b = data.batch(test_idx, C)
    names = {2: ["I-II", "III-IV"], 3: ["I", "II", "III-IV"], 4: ["I", "II", "III", "IV"]}[C]
    picks = []
    for cls in range(C):
        for i in np.where(y == cls)[0]:
            ts = np.where((b["masks"][i, :, 0] > 0) & (b["masks"][i, :, 1] > 0))[0]
            if len(ts):
                picks.append((int(i), int(ts[0]), cls)); break
    if picks:
        from scipy.ndimage import gaussian_filter
        up = lambda a, f=10: np.kron(a, np.ones((f, f)))          # sharp voxels instead of viewer smoothing
        fig, ax = plt.subplots(len(picks), 4, figsize=(8, 2.1 * len(picks)), squeeze=False)
        for r, (i, t, cls) in enumerate(picks):
            pet = b["pet"][i, t, 0].numpy()
            z = int(np.unravel_index(np.argmax(gaussian_filter(pet, 1.0)), pet.shape)[0])   # axial slice through the tumour
            for k in (0, 1):
                vol, cam = gradcam(m0, b, i, k, t)
                c = cam[z] / max(cam[z].max(), 1e-6)
                cmap, vmax = ("gray", 1.0) if k == 0 else ("magma", 0.8)
                ax[r, 2 * k].imshow(up(vol[z]), cmap=cmap, vmin=0, vmax=vmax, interpolation="nearest")
                ax[r, 2 * k].set_title(f"{['CT','PET'][k]} (axial), stage {names[cls]}", fontsize=9)
                ax[r, 2 * k + 1].imshow(up(vol[z]), cmap="gray", vmin=0, vmax=vmax, interpolation="nearest")
                ax[r, 2 * k + 1].imshow(up(c), cmap="jet", alpha=0.45, vmin=0, vmax=1, interpolation="nearest")
                ax[r, 2 * k + 1].set_title("Grad-CAM", fontsize=9)
        for a_ in ax.flat: a_.axis("off")
        fig.suptitle(f"Grad-CAM on CT and PET, held-out test patients ({data.name})")
        fig.tight_layout(); fig.savefig(os.path.join(out_dir, "gradcam_examples.png"), dpi=200)
    else:
        print("no test patient has CT and PET at the same visit; Grad-CAM figure skipped")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
