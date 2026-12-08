"""Question 2 - Classification algorithms and error analysis.

Run from the project root, AFTER q1_data_preparation.py:
    python src/q2_classification.py
Uses the fixed split in results/splits.csv. Only the training partition is
used for tuning and threshold choice; the validation partition is used for
evaluation and error analysis. The test partition is NOT touched here.
Runtime on a 2-core CPU: about 8-10 minutes (k-NN grid dominates).
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score,
                             confusion_matrix, f1_score,
                             precision_recall_curve,
                             precision_recall_fscore_support, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_val_predict, cross_validate)
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.impute import SimpleImputer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CATEGORICAL, FEATURES, FIGURES, NUMERIC, PALETTE, RESULTS,
                    SEED, TABLES, CAPITAL, NBRepresentation,
                    _categorical_branch,
                    build_preprocessor, get_xy, latex_escape,
                    load_split_frames, setup_matplotlib, to_latex_table)

warnings.filterwarnings("ignore", category=UserWarning)     # KBins bin merges
warnings.filterwarnings("ignore", category=FutureWarning)
plt = setup_matplotlib()
T0 = time.time()
S: dict = {}
TIMES: dict = {}
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
import os  # noqa: E402
FAST = os.environ.get("Q2_FAST") == "1"   # debugging only: smaller k-NN grid
SCORING = {"ap": "average_precision", "roc_auc": "roc_auc",
           "f1_macro": "f1_macro", "accuracy": "accuracy"}
THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.01), 2)
CLASSES = ["<=50K", ">50K"]
COLORS = {"Logistic regression": PALETTE["blue"],
          "Categorical NB": PALETTE["orange"],
          "k-NN": PALETTE["aqua"], "Dummy (majority)": PALETTE["grey"]}

def plot_hyperparameters(grids, a_best):
    """CV PR-AUC across the grids (re-drawable from the saved grid CSVs)."""
    from matplotlib.ticker import NullFormatter
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 3.1),
                           gridspec_kw={"wspace": 0.42})
    g = grids["Logistic regression"].copy()
    g["cw"] = g.param_clf__class_weight.fillna("None").astype(str)
    for cw, col, lab in [("None", PALETTE["blue"], "class_weight=None"),
                         ("balanced", PALETTE["orange"], "class_weight=balanced")]:
        sub = g[g.cw == cw].sort_values("param_clf__C")
        ax[0].errorbar(sub.param_clf__C.astype(float), sub.mean_test_ap,
                       yerr=sub.std_test_ap, color=col, lw=2, marker="o", ms=4,
                       capsize=2, label=lab)
    ax[0].set_xscale("log"); ax[0].set_xlabel("C (inverse regularisation)")
    ax[0].set_title("Logistic regression"); ax[0].set_ylabel("CV PR-AUC")
    g = grids["Categorical NB"]
    ga = g[g.param_clf__alpha.astype(float) == a_best]
    for (cap, st, mf), col, lab in [
            (("binned", "uniform", None), PALETTE["blue"], "all binned, uniform"),
            (("binned", "quantile", None), PALETTE["orange"], "all binned, quantile"),
            (("exact", "quantile", 1), PALETTE["aqua"], "capital exact,\nothers quantile")]:
        sub = ga[(ga.param_pre__capital == cap) & (ga.param_pre__strategy == st)]
        if mf is not None:
            sub = sub[sub.param_pre__cap_min_frequency.astype(float) == mf]
        sub = sub.sort_values("param_pre__n_bins")
        ax[1].plot(sub.param_pre__n_bins.astype(int), sub.mean_test_ap,
                   color=col, lw=2, marker="o", ms=4, label=lab)
    ax[1].set_xscale("log")
    ax[1].set_xticks([5, 10, 20, 40, 80], ["5", "10", "20", "40", "80"])
    ax[1].xaxis.set_minor_formatter(NullFormatter())
    ax[1].set_xlabel("number of bins")
    ax[1].set_title(f"Categorical NB (alpha={a_best:g})")
    g = grids["k-NN"]
    for rep, col in [("standardised", PALETTE["blue"]),
                     ("raw units", PALETTE["orange"])]:
        for w, ls in [("uniform", "-"), ("distance", "--")]:
            sub = g[(g.param_pre == rep) & (g.param_clf__weights == w)
                    ].sort_values("param_clf__n_neighbors")
            ax[2].plot(sub.param_clf__n_neighbors.astype(int),
                       sub.mean_test_ap, color=col, ls=ls, lw=2, marker="o",
                       ms=4, label=f"{rep}, {w}")
    ax[2].set_xscale("log"); ax[2].set_xlabel("k (neighbours)")
    ax[2].set_xticks([5, 15, 35, 75, 151], ["5", "15", "35", "75", "151"])
    ax[2].xaxis.set_minor_formatter(NullFormatter())
    ax[2].set_title("k-NN")
    for a in ax:   # legends below each panel, never over the data
        a.legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.27),
                 ncol=1, handlelength=2.2)
    savefig(fig, "q2_hyperparameters")




fr = load_split_frames()
X_tr, y_tr = get_xy(fr["train"])
X_va, y_va = get_xy(fr["val"])
S["n_train"], S["n_val"] = len(y_tr), len(y_va)
S["val_pos"] = int(y_va.sum())


def save_tex(df, name, colspec, escape_cols=()):
    df.to_csv(TABLES / f"{name}.csv", index=False)
    d = df.copy()
    for c in escape_cols:
        d[c] = d[c].map(latex_escape)
    d.columns = [latex_escape(c) if "$" not in c else c for c in d.columns]
    to_latex_table(d, TABLES / f"{name}.tex", colspec=colspec, escape=False)


def savefig(fig, name):
    fig.savefig(FIGURES / f"{name}.pdf")
    fig.savefig(FIGURES / f"{name}.png")
    plt.close(fig)


if "--figures-only" in sys.argv:          # redraw from saved CSVs, no fitting
    grids = {"Logistic regression": pd.read_csv(TABLES / "q2_grid_Logistic.csv"),
             "Categorical NB": pd.read_csv(TABLES / "q2_grid_Categorical.csv"),
             "k-NN": pd.read_csv(TABLES / "q2_grid_k-NN.csv")}
    S0 = json.loads((RESULTS / "q2_summary.json").read_text())
    plot_hyperparameters(grids, S0["best_Categorical NB"]["params"]["clf__alpha"])
    sys.exit(0)


# ============================================================================
# (a)+(b) Models, representations and hyperparameter search
#   Same protocol for every candidate: 5-fold stratified CV (seed 42) on the
#   training partition, selection by CV PR-AUC (average precision).
# ============================================================================
t = time.time()
searches = {
    "Logistic regression": (
        Pipeline([("pre", build_preprocessor("scaled")),
                  ("clf", LogisticRegression(max_iter=5000))]),
        {"clf__C": [0.001, 0.01, 0.1, 1, 10, 100],
         "clf__class_weight": [None, "balanced"]}),
    "Categorical NB": (
        Pipeline([("pre", NBRepresentation()), ("clf", CategoricalNB())]),
        [{"pre__capital": ["binned"], "pre__strategy": ["uniform", "quantile"],
          "pre__n_bins": [5, 10, 20, 40, 80],
          "clf__alpha": [0.0001, 0.001, 0.01, 0.1, 1]},
         {"pre__capital": ["exact"], "pre__strategy": ["quantile"],
          "pre__n_bins": [5, 10, 20, 40, 80], "pre__cap_min_frequency": [1, 5, 20],
          "clf__alpha": [0.0001, 0.001, 0.01, 0.1, 1]}]),
    "k-NN": (
        Pipeline([("pre", build_preprocessor("scaled")),
                  ("clf", KNeighborsClassifier())]),
        {"pre": [build_preprocessor("scaled"), build_preprocessor("tree")],
         "clf__n_neighbors": ([15, 35] if FAST else [5, 15, 35, 75, 151]),
         "clf__weights": ["uniform", "distance"]}),
}
best, grids = {}, {}
for name, (pipe, grid) in searches.items():
    t1 = time.time()
    gs = GridSearchCV(pipe, grid, cv=CV, scoring=SCORING, refit="ap",
                      n_jobs=2, return_train_score=False)
    gs.fit(X_tr, y_tr)
    res = pd.DataFrame(gs.cv_results_)
    if name == "k-NN":
        res["param_pre"] = res["param_pre"].map(
            lambda p: "standardised" if isinstance(p.transformers[0][1], Pipeline)
            else "raw units")
    res.drop(columns=["params"]).to_csv(TABLES / f"q2_grid_{name.split()[0]}.csv",
                                        index=False)
    grids[name] = res
    best[name] = gs.best_estimator_
    i = gs.best_index_
    S[f"best_{name}"] = {
        "params": {k: (v if not hasattr(v, "transformers") else
                       res.loc[i, "param_pre"]) for k, v in gs.best_params_.items()},
        "cv_ap": float(res.loc[i, "mean_test_ap"]),
        "cv_ap_sd": float(res.loc[i, "std_test_ap"]),
        "cv_roc_auc": float(res.loc[i, "mean_test_roc_auc"]),
        "cv_f1_macro": float(res.loc[i, "mean_test_f1_macro"]),
        "cv_accuracy": float(res.loc[i, "mean_test_accuracy"]),
        "n_configs": int(len(res)), "search_time_s": time.time() - t1}
    print(name, S[f"best_{name}"], flush=True)

# Dummy and a GaussianNB reference evaluated with the identical protocol
for name, est in [("Dummy (majority)",
                   DummyClassifier(strategy="most_frequent")),
                  ("Gaussian NB (one-hot, reference)",   # needs dense input
                   Pipeline([("pre", ColumnTransformer(
                       build_preprocessor("scaled").transformers,
                       sparse_threshold=0)), ("clf", GaussianNB())]))]:
    cvr = cross_validate(est, X_tr, y_tr, cv=CV, scoring=SCORING)
    S[f"best_{name}"] = {
        "params": {}, "cv_ap": float(cvr["test_ap"].mean()),
        "cv_ap_sd": float(cvr["test_ap"].std()),
        "cv_roc_auc": float(cvr["test_roc_auc"].mean()),
        "cv_f1_macro": float(cvr["test_f1_macro"].mean()),
        "cv_accuracy": float(cvr["test_accuracy"].mean()), "n_configs": 1}
    if name.startswith("Dummy"):
        best[name] = clone(est).fit(X_tr, y_tr)
TIMES["search"] = time.time() - t

# ---- sensitivity figure (CV PR-AUC vs hyperparameters)
plot_hyperparameters(grids, S["best_Categorical NB"]["params"]["clf__alpha"])

# ============================================================================
# Decision threshold: chosen on out-of-fold training predictions only
# ============================================================================
t = time.time()
MODELS = ["Logistic regression", "Categorical NB", "k-NN"]
thr, oof = {}, {}
for name in MODELS:
    p = cross_val_predict(clone(best[name]), X_tr, y_tr, cv=CV,
                          method="predict_proba", n_jobs=2)[:, 1]
    oof[name] = p
    f1s = [f1_score(y_tr, (p >= th).astype(int), average="macro")
           for th in THRESHOLDS]
    thr[name] = float(THRESHOLDS[int(np.argmax(f1s))])
    S[f"thr_{name}"] = {"t": thr[name], "oof_f1_at_t": float(max(f1s)),
                        "oof_f1_at_05": float(f1s[list(THRESHOLDS).index(0.5)])}
thr["Dummy (majority)"] = 0.5
TIMES["threshold"] = time.time() - t

# ============================================================================
# (c) Validation metrics
# ============================================================================
t = time.time()
ALL = ["Dummy (majority)"] + MODELS
proba = {n: best[n].predict_proba(X_va)[:, 1] for n in ALL}


def metrics(y, p, th):
    yhat = (p >= th).astype(int)
    pr, rc, f1, sup = precision_recall_fscore_support(y, yhat, labels=[0, 1],
                                                      zero_division=0)
    return {"accuracy": accuracy_score(y, yhat),
            "f1_macro": f1_score(y, yhat, average="macro", zero_division=0),
            "roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "precision": pr.tolist(), "recall": rc.tolist(), "f1": f1.tolist(),
            "support": sup.tolist(),
            "cm": confusion_matrix(y, yhat, labels=[0, 1]).tolist()}


VAL = {}
for n in ALL:
    for th in sorted({0.5, thr[n]}):
        VAL[(n, th)] = metrics(y_va, proba[n], th)
S["val"] = {f"{n}@{th}": v for (n, th), v in VAL.items()}

rows, prow = [], []
for (n, th), m in VAL.items():
    rows.append({"Model": n, "$t$": f"{th:.2f}",
                 "Accuracy": f"{m['accuracy']:.4f}",
                 "Macro-F1": f"{m['f1_macro']:.4f}",
                 "ROC-AUC": f"{m['roc_auc']:.4f}", "PR-AUC": f"{m['pr_auc']:.4f}"})
    for k, c in enumerate(CLASSES):
        prow.append({"Model": n, "$t$": f"{th:.2f}", "Class": c,
                     "Precision": f"{m['precision'][k]:.3f}",
                     "Recall": f"{m['recall'][k]:.3f}",
                     "F1": f"{m['f1'][k]:.3f}", "Support": m["support"][k]})
save_tex(pd.DataFrame(rows), "q2_val_metrics", "lccccc", ["Model"])
save_tex(pd.DataFrame(prow), "q2_val_perclass", "lclcccr", ["Model", "Class"])

cvrows = []
for n in ALL + ["Gaussian NB (one-hot, reference)"]:
    b = S[f"best_{n}"]
    prm = ", ".join(f"{k.split('__')[-1]}={v}" for k, v in b["params"].items())
    prm = prm.replace("pre=", "repr.=").replace("strategy=", "bins=")
    cvrows.append({"Model": n, "Selected hyperparameters": prm or "--",
                   "Configs": b["n_configs"],
                   "CV PR-AUC": f"{b['cv_ap']:.4f} $\\pm$ {b['cv_ap_sd']:.4f}",
                   "CV ROC-AUC": f"{b['cv_roc_auc']:.4f}",
                   "CV Macro-F1": f"{b['cv_f1_macro']:.4f}",
                   "$t^*$": f"{thr[n]:.2f}" if n in thr else "--"})
save_tex(pd.DataFrame(cvrows), "q2_cv_best", r">{\raggedright\arraybackslash}p{2.2cm}>{\raggedright\arraybackslash}p{3.7cm}rcccc",
         ["Model", "Selected hyperparameters"])

# ---- bootstrap CIs on validation (1000 resamples, stratified by nothing)
rng = np.random.default_rng(SEED)
B = 1000
boot_idx = [rng.integers(0, len(y_va), len(y_va)) for _ in range(B)]
ci_rows = []
bs = {}
for n in MODELS:
    vals = {"pr_auc": [], "roc_auc": [], "f1_macro": []}
    for ix in boot_idx:
        yy, pp = y_va[ix], proba[n][ix]
        vals["pr_auc"].append(average_precision_score(yy, pp))
        vals["roc_auc"].append(roc_auc_score(yy, pp))
        vals["f1_macro"].append(f1_score(yy, (pp >= thr[n]).astype(int),
                                         average="macro"))
    bs[n] = {k: np.array(v) for k, v in vals.items()}
    ci_rows.append({"Model": n, **{
        lab: f"{VAL[(n, thr[n])][k]:.4f} [{np.percentile(v, 2.5):.4f}, "
             f"{np.percentile(v, 97.5):.4f}]"
        for k, lab, v in [("pr_auc", "PR-AUC", bs[n]["pr_auc"]),
                          ("roc_auc", "ROC-AUC", bs[n]["roc_auc"]),
                          ("f1_macro", "Macro-F1 at $t^*$", bs[n]["f1_macro"])]}})
# paired differences vs. the best model by CV PR-AUC
FINAL = max(MODELS, key=lambda n: S[f"best_{n}"]["cv_ap"])
S["final_model"] = FINAL
S["paired_diff"] = {}
for n in MODELS:
    if n == FINAL:
        continue
    d = bs[FINAL]["pr_auc"] - bs[n]["pr_auc"]
    d2 = bs[FINAL]["f1_macro"] - bs[n]["f1_macro"]
    S["paired_diff"][n] = {
        "pr_auc": [float(d.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
        "f1_macro": [float(d2.mean()), float(np.percentile(d2, 2.5)), float(np.percentile(d2, 97.5))]}
save_tex(pd.DataFrame(ci_rows), "q2_val_ci", "lccc", ["Model"])

# ---- figures: confusion matrices (t*) and ROC / PR curves
fig, ax = plt.subplots(1, 4, figsize=(7.4, 2.15), gridspec_kw={"wspace": 0.5})
for a, n in zip(ax, ALL):
    cm = np.array(VAL[(n, thr[n])]["cm"])
    a.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            frac = cm[i, j] / cm[i].sum()
            a.text(j, i, f"{cm[i, j]:,}\n({100 * frac:.1f}%)", ha="center",
                   va="center", fontsize=7,
                   color="white" if frac > 0.6 else PALETTE["text"])
    a.set_xticks([0, 1], CLASSES, fontsize=7); a.set_yticks([0, 1], CLASSES, fontsize=7)
    a.set_title(f"{n.replace(' (majority)', '')}\n$t$={thr[n]:.2f}", fontsize=8)
    a.set_xlabel("predicted", fontsize=7); a.grid(False)
ax[0].set_ylabel("true", fontsize=7)
savefig(fig, "q2_confusion")

fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.9), gridspec_kw={"wspace": 0.3})
for n in ALL:
    fpr, tpr, _ = roc_curve(y_va, proba[n])
    pr, rc, _ = precision_recall_curve(y_va, proba[n])
    ls = ":" if n.startswith("Dummy") else "-"
    m = VAL[(n, thr[n])]
    ax[0].plot(fpr, tpr, color=COLORS[n], lw=2, ls=ls,
               label=f"{n} ({m['roc_auc']:.3f})")
    ax[1].plot(rc, pr, color=COLORS[n], lw=2, ls=ls,
               label=f"{n} ({m['pr_auc']:.3f})")
ax[0].set_xlabel("false-positive rate"); ax[0].set_ylabel("true-positive rate")
ax[0].set_title("ROC (validation)"); ax[0].legend(fontsize=6.5, loc="lower right")
ax[1].set_xlabel("recall (>50K)"); ax[1].set_ylabel("precision (>50K)")
ax[1].set_title("Precision-recall (validation)")
ax[1].legend(fontsize=6.5, loc="lower left")
ax[1].set_ylim(0, 1.02)
savefig(fig, "q2_roc_pr")
TIMES["validation"] = time.time() - t

# ---- why exact capital amounts help NB: class purity per amount (TRAIN)
d_cg = pd.DataFrame({"cg": X_tr["capital-gain"].to_numpy(), "y": y_tr})
amt = d_cg[d_cg.cg > 0].groupby("cg")["y"].agg(["mean", "count"])
a5 = amt[amt["count"] >= 5]
pure = a5[(a5["mean"] >= 0.95) | (a5["mean"] <= 0.05)]
S["capital_purity"] = {
    "distinct_nonzero": int(len(amt)), "rows_nonzero": int(amt["count"].sum()),
    "amounts_ge5": int(len(a5)), "pure_amounts": int(len(pure)),
    "rows_in_pure": int(pure["count"].sum()), "rows_ge5": int(a5["count"].sum()),
    "examples": {str(k): [float(a5.loc[k, "mean"]), int(a5.loc[k, "count"])]
                 for k in [3103, 3137, 5013, 5178, 6849, 7298] if k in a5.index}}
fig, ax = plt.subplots(figsize=(7.0, 2.3))
ax.scatter(a5.index, a5["mean"], s=8 + 1.2 * np.sqrt(a5["count"]) * 6,
           color=PALETTE["blue"], alpha=0.75, edgecolor="white", linewidth=0.6)
ax.set_xscale("log"); ax.set_xlabel("capital-gain amount (log scale)")
ax.set_ylabel("share >50K"); ax.set_ylim(-0.1, 1.12)
ax.set_title("Training rows: share of >50K per exact capital-gain amount "
             "(amounts with >=5 rows; marker area ~ rows)")
for k, dx, dy, ha in [(3103, -8, 0, "right"), (3137, -4, 9, "right"),
                      (5013, 4, 9, "left"), (5178, 8, -9, "left")]:
    if k in a5.index:
        ax.annotate(f"{k}: {100 * a5.loc[k, 'mean']:.0f}%",
                    (k, a5.loc[k, "mean"]), xytext=(dx, dy),
                    textcoords="offset points", ha=ha, va="center",
                    fontsize=7, color=PALETTE["text"],
                    arrowprops=dict(arrowstyle="-", color=PALETTE["text2"],
                                    lw=0.6))
savefig(fig, "q2_capital_purity")

# ============================================================================
# (d) Class imbalance: class-wise errors + controlled interventions
#   Everything is fitted on TRAINING rows only; validation only evaluates.
# ============================================================================
t = time.time()
imb_rows = []


def resample(y, mode, seed):
    rs = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    if mode == "under":
        neg = rs.choice(neg, len(pos), replace=False)
    else:
        pos = np.r_[pos, rs.choice(pos, len(neg) - len(pos), replace=True)]
    return np.r_[pos, neg]


def eval_row(model, intervention, p, th):
    m = metrics(y_va, p, th)
    return {"model": model, "intervention": intervention, "t": th,
            "accuracy": m["accuracy"], "f1_macro": m["f1_macro"],
            "recall_pos": m["recall"][1], "recall_neg": m["recall"][0],
            "precision_pos": m["precision"][1], "roc_auc": m["roc_auc"],
            "pr_auc": m["pr_auc"], "pred_pos_share": float((p >= th).mean())}


for name in ["Logistic regression", "k-NN"]:
    base = clone(best[name])
    if name == "Logistic regression":
        base.set_params(clf__class_weight=None)
    p0 = base.fit(X_tr, y_tr).predict_proba(X_va)[:, 1]
    imb_rows.append(eval_row(name, "none", p0, 0.5))
    if name == "Logistic regression":
        pw = clone(base).set_params(clf__class_weight="balanced").fit(
            X_tr, y_tr).predict_proba(X_va)[:, 1]
        imb_rows.append(eval_row(name, "class weights (balanced)", pw, 0.5))
    for mode, lab in [("under", "random undersampling (1:1)"),
                      ("over", "random oversampling (1:1)")]:
        rr = []
        for s in range(5):
            ix = resample(y_tr, mode, SEED + s)
            ps = clone(base).fit(X_tr.iloc[ix], y_tr[ix]).predict_proba(X_va)[:, 1]
            rr.append(eval_row(name, lab, ps, 0.5))
        avg = {k: (np.mean([r[k] for r in rr]) if isinstance(rr[0][k], float)
                   else rr[0][k]) for k in rr[0]}
        avg["sd_f1_macro"] = float(np.std([r["f1_macro"] for r in rr]))
        imb_rows.append(avg)
    # threshold moving (threshold from OOF training predictions of `base`)
    po = cross_val_predict(clone(base), X_tr, y_tr, cv=CV,
                           method="predict_proba", n_jobs=2)[:, 1]
    tt = float(THRESHOLDS[int(np.argmax([f1_score(y_tr, (po >= th).astype(int),
                                                  average="macro")
                                         for th in THRESHOLDS]))])
    imb_rows.append(eval_row(name, f"threshold moving (t={tt:.2f})", p0, tt))
imb = pd.DataFrame(imb_rows)
imb.to_csv(TABLES / "q2_imbalance_raw.csv", index=False)
S["imbalance"] = imb.to_dict(orient="records")
tab = pd.DataFrame({
    "Model": imb.model, "Intervention (training only)": imb.intervention,
    "Acc.": imb.accuracy.map("{:.3f}".format),
    "Macro-F1": imb.f1_macro.map("{:.3f}".format),
    "Recall $>$50K": imb.recall_pos.map("{:.3f}".format),
    "Recall $\\le$50K": imb.recall_neg.map("{:.3f}".format),
    "Prec. $>$50K": imb.precision_pos.map("{:.3f}".format),
    "PR-AUC": imb.pr_auc.map("{:.3f}".format)})
save_tex(tab, "q2_imbalance", "llcccccc", ["Model", "Intervention (training only)"])

# ---- subgroup view: does aggregate accuracy hide failures?
va = fr["val"].copy()
p_fin = proba[FINAL]
va["pred"] = (p_fin >= thr[FINAL]).astype(int)
va["y"] = y_va
va["age band"] = pd.cut(va.age, [0, 29, 49, 120], labels=["17-29", "30-49", "50+"])
va["race2"] = np.where(va.race == "White", "White", "non-White")
va["wc_missing"] = np.where(va.workclass.isna(), "missing", "observed")
sg_rows = []
for col, lab in [("sex", "Sex"), ("race2", "Race"), ("age band", "Age"),
                 ("wc_missing", "workclass")]:
    for lvl, d in va.groupby(col, observed=True):
        pos = d[d.y == 1]
        sg_rows.append({"Attribute": lab, "Group": str(lvl), "n": len(d),
                        "$>$50K share": f"{100 * d.y.mean():.1f}\\%",
                        "Accuracy": f"{(d.pred == d.y).mean():.3f}",
                        "Recall $>$50K": f"{(pos.pred == 1).mean():.3f}"
                        if len(pos) else "--",
                        "n $>$50K": len(pos)})
sg = pd.DataFrame(sg_rows)
save_tex(sg, "q2_subgroups", "llrrccr", ["Attribute", "Group"])
S["subgroups"] = sg_rows
TIMES["imbalance"] = time.time() - t

# ============================================================================
# (e) Error analysis of the finalised candidate on VALIDATION rows
# ============================================================================
t = time.time()
th_f = thr[FINAL]
va["p"] = p_fin
va["outcome"] = np.select(
    [(va.y == 1) & (va.pred == 1), (va.y == 0) & (va.pred == 0),
     (va.y == 0) & (va.pred == 1)], ["TP", "TN", "FP"], "FN")
married = va["marital-status"].isin(["Married-civ-spouse", "Married-AF-spouse"])

# identical feature vectors in the TRAINING partition (label-noise check)
key_cols = FEATURES
tr = fr["train"].copy(); tr["y"] = y_tr
tr_key = tr[key_cols].fillna("NA").astype(str).agg("|".join, axis=1)
twin = tr.assign(k=tr_key).groupby("k")["y"].agg(["mean", "count"])
va["k"] = va[key_cols].fillna("NA").astype(str).agg("|".join, axis=1)
va = va.join(twin, on="k")
va["twins"] = va["count"].fillna(0).astype(int)
va["twin_pos_share"] = va["mean"]

err = va[va.outcome.isin(["FP", "FN"])].copy()
S["n_errors"] = int(len(err))
S["n_fp"], S["n_fn"] = int((err.outcome == "FP").sum()), int((err.outcome == "FN").sum())


def pattern(r):
    m = r["marital-status"] in ("Married-civ-spouse", "Married-AF-spouse")
    if r.twins > 0 and ((r.twin_pos_share > 0.5) != (r.y == 1)):
        return "P1 contradicted by identical training rows"
    if abs(r.p - th_f) < 0.10:
        return "P2 borderline score"
    if r.outcome == "FP" and m and r["education-num"] >= 13:
        return "P3 FP: married + degree, earns <=50K"
    if r.outcome == "FP" and m:
        return "P4 FP: married, no degree, earns <=50K"
    if r.outcome == "FP":
        return "P5 FP: unmarried, predicted >50K"
    if r.outcome == "FN" and not m:
        return "P6 FN: >50K without the marriage signal"
    if r.outcome == "FN" and r["education-num"] <= 9:
        return "P7 FN: married, >50K with <=HS education"
    return "P8 FN: married, other"


err["pattern"] = err.apply(pattern, axis=1)
pc = (err.groupby("pattern").agg(n=("y", "size"),
                                 fp=("outcome", lambda s: (s == "FP").sum()),
                                 fn=("outcome", lambda s: (s == "FN").sum()))
      .reset_index())
pc["share"] = (100 * pc.n / pc.n.sum()).round(1)
S["patterns"] = pc.to_dict(orient="records")
save_tex(pd.DataFrame({"Pattern": pc.pattern, "Errors": pc.n, "FP": pc.fp,
                       "FN": pc.fn, "Share": pc.share.map("{:.1f}\\%".format)}),
         "q2_error_patterns", "lrrrr", ["Pattern"])

# profile of each outcome group (connects errors to input characteristics)
prof = va.assign(married=married, cg_pos=va["capital-gain"] > 0,
                 male=va.sex == "Male", full_time=va["hours-per-week"] >= 40,
                 degree=va["education-num"] >= 13,
                 wc_miss=va.workclass.isna())
prof_tab = prof.groupby("outcome").agg(
    n=("y", "size"), age=("age", "mean"), edu=("education-num", "mean"),
    hours=("hours-per-week", "mean"), married=("married", "mean"),
    degree=("degree", "mean"), cg_pos=("cg_pos", "mean"), male=("male", "mean"),
    p=("p", "mean")).reindex(["TP", "FN", "TN", "FP"]).reset_index()
S["profile"] = prof_tab.to_dict(orient="records")
save_tex(pd.DataFrame({
    "Outcome": prof_tab.outcome, "n": prof_tab.n,
    "Mean age": prof_tab.age.map("{:.1f}".format),
    "Mean edu.-num": prof_tab.edu.map("{:.1f}".format),
    "Mean hours": prof_tab.hours.map("{:.1f}".format),
    "Married": prof_tab.married.map(lambda v: f"{100 * v:.0f}\\%"),
    "Degree": prof_tab.degree.map(lambda v: f"{100 * v:.0f}\\%"),
    "Cap.-gain $>$0": prof_tab.cg_pos.map(lambda v: f"{100 * v:.0f}\\%"),
    "Male": prof_tab.male.map(lambda v: f"{100 * v:.0f}\\%"),
    "Mean $\\hat p$": prof_tab.p.map("{:.2f}".format)}),
    "q2_error_profile", "lrrrrrrrrr")
S["errors_with_twins"] = int((err.twins > 0).sum())
S["errors_borderline_share"] = float((abs(err.p - th_f) < 0.10).mean())

# concrete examples: for every pattern, the 2 errors farthest from t*
err["margin"] = (err.p - th_f).abs()
ex = (err.sort_values("margin", ascending=False).groupby("pattern").head(2)
      .sort_values(["pattern", "margin"], ascending=[True, False]))
S["n_examples"] = int(len(ex))
ex_tab = pd.DataFrame({
    "Row": ex.row_id, "True": ex.y.map({0: "<=50K", 1: ">50K"}),
    "$\\hat p$": ex.p.map("{:.3f}".format), "Age": ex.age,
    "Edu.": ex["education-num"], "Marital": ex["marital-status"],
    "Occupation": ex.occupation.fillna("Missing"),
    "Hrs": ex["hours-per-week"], "Cap. gain": ex["capital-gain"],
    "Sex": ex.sex, "Twins": ex.twins,
    "Pattern": ex.pattern.str.split(" ").str[0]})
ex.to_csv(TABLES / "q2_error_examples_full.csv", index=False)
save_tex(ex_tab, "q2_error_examples", "rlcrrllrrlrl",
         ["True", "Marital", "Occupation", "Sex"])

# ---- concrete improvements, checked with CV on TRAINING data only
#  Naive Bayes: its errors come partly from double-counting correlated
#  features (relationship ~ marital-status ~ sex), so drop redundant ones.
#  Logistic regression: add the non-linear / representation features that
#  the error profile points to.  Same CV splitter as everywhere else.
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder  # noqa: E402


def _cap_flags(X):
    X = np.asarray(X, dtype=float)
    return np.c_[X[:, 0] > 0, X[:, 0] >= 99999, X[:, 1] > 0].astype(float)


def improved_lr_pre(splines=False, flags=False, cap_cat=False):
    spl_cols = ["age", "hours-per-week", "education-num"] if splines else []
    lin = [c for c in NUMERIC if c not in spl_cols]
    parts = [("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                               ("scale", StandardScaler())]), lin)]
    if splines:
        parts.append(("spl", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("spline", SplineTransformer(n_knots=5, degree=3)),
            ("scale", StandardScaler())]), spl_cols))
    if flags:
        parts.append(("flags", FunctionTransformer(
            _cap_flags, feature_names_out=lambda tr, f: np.array(
                ["cg_pos", "cg_99999", "cl_pos"])), CAPITAL))
    if cap_cat:
        parts.append(("capcat", OneHotEncoder(
            handle_unknown="infrequent_if_exist", min_frequency=5), CAPITAL))
    parts.append(("cat", _categorical_branch(), CATEGORICAL))
    return ColumnTransformer(parts)


nb_best = best["Categorical NB"]
C_best = S["best_Logistic regression"]["params"]["clf__C"]
variants = [("Categorical NB", "selected configuration", nb_best, None)]
for drop in [("relationship",), ("marital-status",), ("relationship", "sex")]:
    variants.append(("Categorical NB", "drop " + " + ".join(drop),
                     clone(nb_best).set_params(pre__drop=drop), drop))
lr_base = Pipeline([("pre", improved_lr_pre()),
                    ("clf", LogisticRegression(C=C_best, max_iter=5000))])
variants.append(("Logistic regression", "selected configuration", lr_base, None))
for lab, kw in [("+ splines (age, hours, edu.)", {"splines": True}),
                ("+ capital-gain/loss indicators", {"flags": True}),
                ("+ capital amounts as categories", {"cap_cat": True}),
                ("+ capital categories + splines",
                 {"cap_cat": True, "splines": True})]:
    variants.append(("Logistic regression", lab, Pipeline([
        ("pre", improved_lr_pre(**kw)),
        ("clf", LogisticRegression(C=C_best, max_iter=5000))]), None))
imp_rows = []
for model, lab, est, drop in variants:
    Xin = X_tr.drop(columns=list(drop)) if drop else X_tr
    r = cross_validate(est, Xin, y_tr, cv=CV, scoring=SCORING, n_jobs=2)
    imp_rows.append({"Model": model, "Variant": lab,
                     "CV PR-AUC": f"{r['test_ap'].mean():.4f} $\\pm$ {r['test_ap'].std():.4f}",
                     "CV ROC-AUC": f"{r['test_roc_auc'].mean():.4f}",
                     "_ap": float(r["test_ap"].mean())})
    S[f"improve_{model}_{lab}"] = {"ap": float(r["test_ap"].mean()),
                                   "ap_sd": float(r["test_ap"].std()),
                                   "roc_auc": float(r["test_roc_auc"].mean())}
imp = pd.DataFrame(imp_rows)
base_ap = imp.groupby("Model")["_ap"].transform("first")
imp["$\\Delta$ PR-AUC"] = (imp._ap - base_ap).map("{:+.4f}".format)
save_tex(imp.drop(columns="_ap"), "q2_improvements", "llccr", ["Model", "Variant"])
TIMES["errors"] = time.time() - t

S["times_s"] = {k: round(v, 1) for k, v in TIMES.items()}
S["total_time_s"] = round(time.time() - T0, 1)
(RESULTS / "q2_summary.json").write_text(json.dumps(S, indent=2, default=str))
print(json.dumps({k: S[k] for k in ["final_model", "times_s", "total_time_s"]}, indent=2))
