"""Collects every run in results/ into results/RESULTS.md and draws the figures."""
import argparse, glob, json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "results"


def load(name):
    p = os.path.join(R, name, "metrics.json")
    return json.load(open(p)) if os.path.exists(p) else None


def fmt(d):
    return "–" if d is None or np.isnan(d["mean"]) else f"{d['mean']*100:.1f} ± {d['sd']*100:.1f}"


def main():
    global R
    ap = argparse.ArgumentParser(); ap.add_argument("--results", default="results"); R = ap.parse_args().results
    main_m = load("matr_all5_gated")
    synthetic = bool(main_m and main_m.get("SYNTHETIC_DATA", True))
    dname = main_m.get("dataset", "synthetic") if main_m else "?"
    DL = "synthetic data" if synthetic else "real data"
    if synthetic:
        lines = ["# MATR results on SYNTHETIC data", "",
                 "> All numbers below come from a synthetic dataset made by `generate_synthetic_data.py`.",
                 "> They show that the code learns the signal planted in that data. They are **not** results on real patients.", ""]
    else:
        lines = [f"# MATR results on real data ({dname})", "",
                 "> Held-out test patients were set aside before training and used once, at the end.",
                 "> Check the per-cohort table: when stage and source cohort are linked, overall accuracy can come from telling cohorts apart.", ""]
    if main_m:
        e = main_m["test_ensemble"]; cv = main_m["cv"]
        lines += ["## Main model: MATR, all five inputs, gated fusion, 3 classes (I / II / III–IV)", "",
                  f"Patients: {main_m['n_dev']} for 5-fold cross-validation, {main_m['n_test']} held out for test (never used for training or early stopping).", "",
                  "| Metric | Train (CV mean ± SD) | Validation (CV mean ± SD) | Test, per fold model | **Test, 5-model ensemble** |", "|---|---|---|---|---|"]
        for k, lab in [("accuracy", "Stage accuracy"), ("macro_f1", "Stage macro-F1"), ("balanced_accuracy", "Balanced accuracy"),
                       ("progression_auc", "Progression AUC"), ("progression_accuracy", "Progression accuracy")]:
            if k not in e:
                lines.append(f"| {lab} | – | – | – | not available (too few valid labels in test) |"); continue
            lines.append(f"| {lab} | {fmt(cv['train'][k])} | {fmt(cv['val'][k])} | {fmt(cv['test'][k])} | **{e[k]*100:.1f}** |")
        lines += ["", "Test confusion matrix (rows = true I, II, III–IV; columns = predicted):", "", "```"]
        lines += ["  ".join(f"{v:4d}" for v in row) for row in main_m["test_confusion_matrix"]] + ["```", ""]
        bc = main_m.get("test_ensemble_by_cohort") or {}
        if bc:
            lines += ["Held-out test results by source cohort (5-model ensemble):", "",
                      "| Cohort | Test patients | Class counts (I, II, III–IV) | Accuracy | Macro-F1 | Balanced accuracy |", "|---|---|---|---|---|---|"]
            lines += [f"| {k} | {int(v['n'])} | {v['class_counts']} | {v['accuracy']*100:.1f} | {v['macro_f1']*100:.1f} | {v['balanced_accuracy']*100:.1f} |"
                      for k, v in bc.items()] + [""]

    rows = []
    for name, lab in [("matr_all5_gated", "All five, gated fusion (MATR)"), ("all5_early_fusion", "All five, early fusion (fixed average)"),
                      ("all5_late_fusion", "All five, late fusion (average of predictions)"),
                      ("single_CL", "Clinical only"), ("single_WSI", "Pathology slides only"), ("single_GEN", "Gene expression only"),
                      ("single_PET", "PET only"), ("single_CT", "CT only")]:
        m = load(name)
        if not m: continue
        sub = m.get("test_ensemble_patients_with_input")
        rows.append((lab, m["cv"]["val"]["accuracy"], m["test_ensemble"]["accuracy"], m["test_ensemble"]["macro_f1"],
                     f"{sub['accuracy']*100:.1f} (n={sub['n_patients']})" if sub else "–"))
    if rows:
        lines += ["## Which inputs and which fusion (3 classes)", "",
                  "| Setting | Val accuracy (CV) | Test accuracy | Test macro-F1 | Test accuracy, only patients who have that input |", "|---|---|---|---|---|"]
        lines += [f"| {r[0]} | {fmt(r[1])} | {r[2]*100:.1f} | {r[3]*100:.1f} | {r[4]} |" for r in rows] + [""]
        fig, ax = plt.subplots(figsize=(8, 4.2))
        labs = [r[0] for r in rows][::-1]; vals = [r[2] * 100 for r in rows][::-1]
        cols = ["#136F8F" if "MATR" in l else "#B5B5B5" for l in labs]
        ax.barh(labs, vals, color=cols)
        for i, v in enumerate(vals): ax.text(v + 0.5, i, f"{v:.1f}", va="center", fontsize=9)
        ax.axvline(100 / 3, ls="--", c="k", lw=0.8); ax.text(100 / 3 + 0.5, -0.6, "chance (balanced)", fontsize=8)
        ax.set_xlim(0, 100); ax.set_xlabel(f"Test accuracy, % ({DL})")
        ax.set_title(f"Stage I / II / III–IV on held-out test patients ({DL})")
        fig.tight_layout(); fig.savefig(os.path.join(R, "comparison.png"), dpi=140)

    m4 = load("matr_all5_gated_4class")
    if m4:
        e = m4["test_ensemble"]
        lines += ["## Four-class setting (I / II / III / IV)", "",
                  f"Test accuracy **{e['accuracy']*100:.1f}%**, macro-F1 **{e['macro_f1']*100:.1f}%**, balanced accuracy {e['balanced_accuracy']*100:.1f}% "
                  f"(validation accuracy {fmt(m4['cv']['val']['accuracy'])}). Classes are unbalanced, so macro-F1 and balanced accuracy are the fairer numbers.", ""]

    lc = []
    for f, name in [(0.25, "learning_curve_0.25"), (0.5, "learning_curve_0.5"), (1.0, "matr_all5_gated")]:
        m = load(name)
        if m: lc.append((f, m))
    if len(lc) > 1:
        lines += ["## Is the dataset big enough? (learning curve)", "",
                  "| Training patients per fold | Train accuracy | Val accuracy | Gap | Test accuracy |", "|---|---|---|---|---|"]
        n_train = lambda f, m: int(m["n_dev"] * 0.8 * f)
        for f, m in lc:
            tr, va = m["cv"]["train"]["accuracy"]["mean"], m["cv"]["val"]["accuracy"]["mean"]
            lines.append(f"| {n_train(f, m)} | {tr*100:.1f} | {va*100:.1f} | {(tr-va)*100:.1f} | {m['test_ensemble']['accuracy']*100:.1f} |")
        lines.append("")
        fig, ax = plt.subplots(figsize=(5.5, 3.8))
        xs = [n_train(f, m) for f, m in lc]
        ax.plot(xs, [m["cv"]["train"]["accuracy"]["mean"] * 100 for _, m in lc], "o-", label="train")
        ax.plot(xs, [m["cv"]["val"]["accuracy"]["mean"] * 100 for _, m in lc], "o-", label="validation")
        ax.plot(xs, [m["test_ensemble"]["accuracy"] * 100 for _, m in lc], "s--", label="held-out test")
        ax.set_xlabel("training patients per fold"); ax.set_ylabel("accuracy, %"); ax.legend(); ax.grid(alpha=0.3)
        ax.set_title(f"Learning curve ({DL})"); fig.tight_layout(); fig.savefig(os.path.join(R, "learning_curve.png"), dpi=140)

    c = pd.read_csv(os.path.join(R, "matr_all5_gated", "curves.csv"))
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for f, g in c.groupby("fold"):
        ax[0].plot(g.epoch, g.train_loss, c="C0", alpha=0.6, label="train" if f == 0 else None)
        ax[0].plot(g.epoch, g.val_loss, c="C1", alpha=0.6, label="validation" if f == 0 else None)
        ax[1].plot(g.epoch, g.train_acc * 100, c="C0", alpha=0.6, label="train" if f == 0 else None)
        ax[1].plot(g.epoch, g.val_acc * 100, c="C1", alpha=0.6, label="validation" if f == 0 else None)
    best = [json.load(open(os.path.join(R, "matr_all5_gated", "metrics.json")))]
    ax[0].set_title("Loss per epoch (5 folds)"); ax[1].set_title("Stage accuracy per epoch (5 folds)")
    for a in ax: a.set_xlabel("epoch"); a.legend(); a.grid(alpha=0.3)
    fig.suptitle(f"MATR training curves on {DL} (early stopping keeps the best validation epoch)", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(R, "training_curves.png"), dpi=140)

    ex = os.path.join(R, "explain", "explanations.json")
    if os.path.exists(ex):
        x = json.load(open(ex))
        lines += ["## Explanations (main model, test set)", "",
                  "| Input removed at test time | Test accuracy | Drop |", "|---|---|---|"]
        lines += [f"| {k.replace('without_', '')} | {v['accuracy']*100:.1f} | {v['drop']*100:.1f} |" for k, v in x["ablation"].items()]
        lines += ["", "Mean gate value per input (share of that input's features the gate lets through): " +
                  ", ".join(f"{k} {v:.2f}" for k, v in x["mean_gate"].items()), "",
                  "Mean temporal attention by visit, patients with 2+ visits: " + ", ".join(f"{k.replace('_', ' ')} {v:.2f}" for k, v in x["attention_by_visit"].items()), "",
                  "Clinical variables, permutation importance (accuracy drop when the column is shuffled): " +
                  ", ".join(f"{k} {v*100:.1f}" for k, v in sorted(x["clinical_permutation_importance"].items(), key=lambda kv: -kv[1])), "",
                  f"Grad-CAM examples: `{R}/explain/gradcam_examples.png`.", ""]
    open(os.path.join(R, "RESULTS.md"), "w").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
