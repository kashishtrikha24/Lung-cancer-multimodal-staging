"""
Algorithm 1 (MATR training) on a real (prepare_real_data.py) or synthetic dataset file.

  1: hold out 20% of patients as a test set (stratified by stage and cohort); split the rest into
     5 patient-level folds; preprocessing is fitted on training folds only
  2: for each fold, epoch and mini-batch of patients do
  3:   z_k <- W_k GAP(E_k(X_k)) for every available modality
  4:   m_k <- m_k * b_k, b_k ~ Bernoulli(1-p)               (modality dropout)
  5:   z_fused <- MLP(g * z_concat), g = sigma(W_g z_concat + b_g)
  6:   h_t <- GRU([z_fused || dt], h_{t-1});  c <- sum_t alpha_t h_t
  7:   compute L(theta); theta <- theta - eta grad L
  8: early-stop on validation loss; evaluate on the held-out test set
  9: report mean +/- SD over folds and the 5-model ensemble on test
"""
import argparse, json, os, time
import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix, balanced_accuracy_score

from .data import MATRData, MODALITIES, make_splits
from .model import MATR, matr_loss


def run_epoch(model, data, idx, opt=None, n_classes=3, bs=32, rng=None, force_mask=None, class_weight=None):
    train = opt is not None
    model.train(train)
    order = rng.permutation(idx) if train else np.asarray(idx)
    tot, n, P, Y, PP, PY, PV = 0.0, 0, [], [], [], [], []
    for s in range(0, len(order), bs):
        b = data.batch(order[s:s + bs], n_classes)
        with torch.set_grad_enabled(train):
            out = model(b, train_dropout=train, force_mask=force_mask)
            loss, _ = matr_loss(out, b, class_weight=class_weight)
            if train:
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
        tot += loss.item() * len(b["y"]); n += len(b["y"])
        P.append(out["logits"].softmax(-1).detach()); Y.append(b["y"])
        PP.append(torch.sigmoid(out["prog_logit"]).detach()); PY.append(b["prog"]); PV.append(b["prog_valid"])
    P, Y = torch.cat(P).numpy(), torch.cat(Y).numpy()
    PP, PY, PV = torch.cat(PP).numpy(), torch.cat(PY).numpy(), torch.cat(PV).numpy().astype(bool)
    return tot / n, P, Y, (PP, PY, PV)


def metrics(P, Y, prog=None):
    pred = P.argmax(1)
    m = {"n": len(Y), "accuracy": accuracy_score(Y, pred), "macro_f1": f1_score(Y, pred, average="macro", zero_division=0),
         "balanced_accuracy": balanced_accuracy_score(Y, pred)}
    if prog is not None:
        PP, PY, PV = prog
        if PV.sum() > 0 and len(set(PY[PV])) > 1:
            m["progression_auc"] = roc_auc_score(PY[PV], PP[PV])
            m["progression_accuracy"] = accuracy_score(PY[PV], PP[PV] >= 0.5)
    return {k: float(v) for k, v in m.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/real/matr_real.npz")
    ap.add_argument("--name", default="matr_all5_gated")
    ap.add_argument("--modalities", default="CT,PET,WSI,GEN,CL")
    ap.add_argument("--fusion", default="gated", choices=["gated", "early", "late"])
    ap.add_argument("--classes", type=int, default=3, choices=[2, 3, 4],
                    help="2 = early (I-II) vs advanced (III-IV); 3 = I / II / III-IV; 4 = I / II / III / IV")
    ap.add_argument("--select", default="loss", choices=["loss", "f1"],
                    help="pick each fold's best epoch by validation loss (default) or validation macro-F1 (recommended for small, unbalanced real data)")
    ap.add_argument("--split_seed", type=int, default=42, help="seed of the test/fold split; vary it to repeat the evaluation")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--p_drop", type=float, default=0.25)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--train_frac", type=float, default=1.0, help="use a fraction of the training folds (learning curve)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--test_size", type=float, default=0.2)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--class_weight", default="balanced", choices=["balanced", "none"],
                    help="balanced = weight stage classes by inverse training-fold frequency (real cohorts are unbalanced)")
    ap.add_argument("--save_models", action="store_true")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    torch.manual_seed(a.seed); torch.set_num_threads(os.cpu_count())
    rng = np.random.default_rng(a.seed)
    out_dir = os.path.join(a.out, a.name); os.makedirs(out_dir, exist_ok=True)

    data = MATRData(a.data)
    y = {2: data.y2, 3: data.y3, 4: data.y4}[a.classes].numpy()
    dev_idx, test_idx, splits = make_splits(data, a.folds, a.test_size, a.split_seed)
    np.savez(os.path.join(out_dir, "splits.npz"), dev_idx=dev_idx, test_idx=test_idx,
             **{f"train_{f}": tr for f, (tr, _) in enumerate(splits)}, **{f"val_{f}": va for f, (_, va) in enumerate(splits)})
    mods = [MODALITIES.index(m) for m in a.modalities.split(",")]
    print(f"[{a.name}] data: {data.name} | {data.N} patients, dev {len(dev_idx)}, test {len(test_idx)} | "
          f"class counts {np.bincount(y, minlength=a.classes).tolist()} | dims {data.dims()} | volumes {data.vol_shape}", flush=True)

    fold_rows, curves, test_probs = [], [], []
    t0 = time.time()
    for f, (tr, va) in enumerate(splits):
        if a.train_frac < 1:
            tr = rng.choice(tr, int(len(tr) * a.train_frac), replace=False)
        data.fit_preprocessing(tr)
        cw = None
        if a.class_weight == "balanced":
            cnt = np.bincount(y[tr], minlength=a.classes).astype(float)
            cw = torch.tensor(np.where(cnt > 0, cnt.sum() / (a.classes * np.maximum(cnt, 1)), 0.0), dtype=torch.float32)
        model = MATR(n_classes=a.classes, modalities=mods, fusion=a.fusion, p_drop_modality=a.p_drop,
                     vol_shape=data.vol_shape, **data.dims())
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
        best, best_state, wait = (1e9, None, 0) if a.select == "loss" else ((-1.0, -1e9), None, 0)
        for ep in range(1, a.epochs + 1):
            trl, _, _, _ = run_epoch(model, data, tr, opt, a.classes, a.batch_size, rng=rng, class_weight=cw)
            # evaluation-mode pass over training patients, for honest train-vs-val curves
            trl_eval, Ptr, Ytr, _ = run_epoch(model, data, tr, None, a.classes, a.batch_size, class_weight=cw)
            val, Pva, Yva, prv = run_epoch(model, data, va, None, a.classes, a.batch_size, class_weight=cw)
            sched.step(val)
            curves.append({"fold": f, "epoch": ep, "train_loss": trl_eval, "val_loss": val,
                           "train_acc": metrics(Ptr, Ytr)["accuracy"], "val_acc": metrics(Pva, Yva)["accuracy"]})
            if a.select == "f1":
                score = (metrics(Pva, Yva)["macro_f1"], -val)          # best macro-F1; ties broken by lower loss
                improved = score > best
            else:
                score, improved = val, val < best - 1e-4
            if improved:
                best, wait = score, 0
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                wait += 1
                if wait >= a.patience:
                    break
        model.load_state_dict(best_state)
        _, Ptr, Ytr, prtr = run_epoch(model, data, tr, None, a.classes, a.batch_size)
        _, Pva, Yva, prva = run_epoch(model, data, va, None, a.classes, a.batch_size)
        _, Pte, Yte, prte = run_epoch(model, data, test_idx, None, a.classes, a.batch_size)
        test_probs.append((Pte, prte))
        row = {"fold": f, "epochs_run": ep, "train": metrics(Ptr, Ytr, prtr), "val": metrics(Pva, Yva, prva), "test": metrics(Pte, Yte, prte)}
        fold_rows.append(row)
        print(f"[{a.name}] fold {f}: ep={ep} train acc={row['train']['accuracy']:.3f} val acc={row['val']['accuracy']:.3f} "
              f"test acc={row['test']['accuracy']:.3f} F1={row['test']['macro_f1']:.3f}  ({time.time()-t0:.0f}s)", flush=True)
        if a.save_models:
            torch.save({"state_dict": best_state, "clin_stats": data.clin_stats, "args": vars(a),
                        "model_kwargs": {"n_classes": a.classes, "modalities": mods, "fusion": a.fusion,
                                         "vol_shape": data.vol_shape, **data.dims()}}, os.path.join(out_dir, f"model_fold{f}.pt"))

    # ensemble of the 5 fold models on the held-out test set
    Pens = np.mean([p for p, _ in test_probs], 0)
    PPens = np.mean([pp[0] for _, pp in test_probs], 0)
    _, PY, PV = test_probs[0][1]
    ens = metrics(Pens, y[test_idx], (PPens, PY, PV))
    cm = confusion_matrix(y[test_idx], Pens.argmax(1)).tolist()
    # for single-input runs, also score only the test patients who actually have that input
    has_sub = None
    if len(mods) == 1:
        tb = data.batch(test_idx, a.classes)
        has = (tb["masks"][..., mods[0]].sum(1) > 0).numpy()
        has_sub = {"n_patients": int(has.sum()), **metrics(Pens[has], y[test_idx][has])}

    # held-out test results per source cohort: a model can look good overall just by telling cohorts apart
    co = data.cohort.numpy()[test_idx]
    by_cohort = {}
    if len(data.cohort_names) > 1:
        for k, cname in enumerate(data.cohort_names):
            sel = co == k
            if sel.sum():
                by_cohort[cname] = {**metrics(Pens[sel], y[test_idx][sel]),
                                    "class_counts": np.bincount(y[test_idx][sel], minlength=a.classes).tolist()}
    pd_pred = {"patient_id": [data.patient_id[i] for i in test_idx], "cohort": [data.cohort_names[c] for c in co],
               "true": y[test_idx], "pred": Pens.argmax(1), **{f"p_class{c}": Pens[:, c] for c in range(a.classes)},
               "p_progression": PPens, "progression_label": np.where(PV, PY, -1)}

    def agg(split, key):
        v = [r[split][key] for r in fold_rows if key in r[split]]
        return {"mean": float(np.mean(v)) if v else float("nan"), "sd": float(np.std(v)) if v else float("nan")}
    keys = ["accuracy", "macro_f1", "balanced_accuracy", "progression_auc", "progression_accuracy"]
    summary = {"name": a.name, "dataset": data.name, "SYNTHETIC_DATA": data.synthetic, "modalities": a.modalities, "fusion": a.fusion, "classes": a.classes,
               "n_dev": int(len(dev_idx)), "n_test": int(len(test_idx)), "train_frac": a.train_frac,
               "cv": {s: {k: agg(s, k) for k in keys} for s in ["train", "val", "test"]},
               "test_ensemble": ens, "test_ensemble_patients_with_input": has_sub, "test_confusion_matrix": cm,
               "test_ensemble_by_cohort": by_cohort, "folds": fold_rows,
               "seconds": round(time.time() - t0, 1)}
    json.dump(summary, open(os.path.join(out_dir, "metrics.json"), "w"), indent=1)
    import pandas as pd
    pd.DataFrame(curves).to_csv(os.path.join(out_dir, "curves.csv"), index=False)
    pd.DataFrame(pd_pred).to_csv(os.path.join(out_dir, "test_predictions.csv"), index=False)
    np.save(os.path.join(out_dir, "test_idx.npy"), test_idx)
    print(f"[{a.name}] CV val acc {summary['cv']['val']['accuracy']['mean']:.3f}±{summary['cv']['val']['accuracy']['sd']:.3f} | "
          f"test ensemble acc {ens['accuracy']:.3f} macro-F1 {ens['macro_f1']:.3f} prog AUC {ens.get('progression_auc', float('nan')):.3f}")


if __name__ == "__main__":
    main()
