"""Question 5 (a)-(d) - robustness, statistical comparison, model selection.

Uses ONLY the training and validation partitions of the fixed Adult split.
At the end it FREEZES the candidates, thresholds, weights and selection rule
in results/q5_frozen.json. The test partition is evaluated afterwards, once,
by q5_final_test.py, which reads that file and changes nothing.

Run from the project root, after Q1, Q2 and Q4:   python src/q5_selection.py
Runtime on a 2-core CPU: about 10 minutes.
"""
from __future__ import annotations

import hashlib
import json
import pickle
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             roc_auc_score)
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (FEATURES, FIGURES, PALETTE, RESULTS, ROOT, SEED, SPLIT_PATH,
                    TABLES, build_candidates, get_xy, latex_escape,
                    load_split_frames, setup_matplotlib, to_latex_table)

warnings.filterwarnings("ignore")
plt = setup_matplotlib()
T0 = time.time()
S: dict = {}
TIMES: dict = {}
CAND = build_candidates()
NAMES = list(CAND)
SHORT = {"Logistic regression (Q2)": "LR", "Categorical NB (Q2)": "NB",
         "LR + capital cat. + splines (Q2e)": "LR+", "Random forest (Q4)": "RF",
         "Gradient boosting (Q4)": "GB"}
COL = {"LR": PALETTE["grey"], "NB": PALETTE["orange"], "LR+": PALETTE["blue"],
       "RF": PALETTE["aqua"], "GB": "#7b5bd6"}

fr = load_split_frames()
X_tr, y_tr = get_xy(fr["train"])
X_va, y_va = get_xy(fr["val"])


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


def scores(y, p, t):
    yhat = (p >= t).astype(int)
    return {"pr_auc": average_precision_score(y, p), "roc_auc": roc_auc_score(y, p),
            "f1_macro": f1_score(y, yhat, average="macro"),
            "accuracy": accuracy_score(y, yhat)}


# ============================================================================
# (a) Repeated stratified 5-fold CV (3 repeats: seeds 42, 43, 44)
#     repeat 1 is exactly the CV used in Q2/Q4; its out-of-fold predictions
#     are kept for (c).
# ============================================================================
t = time.time()
REPEATS = [SEED, SEED + 1, SEED + 2]
jobs = [(name, r, k, tr, te) for name in NAMES for r in REPEATS
        for k, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=r)
                                     .split(X_tr, y_tr))]


def run(name, r, k, tr, te):
    est, thr, _ = CAND[name]
    t1 = time.perf_counter()
    m = clone(est).fit(X_tr.iloc[tr], y_tr[tr])
    fit_s = time.perf_counter() - t1
    p = m.predict_proba(X_tr.iloc[te])[:, 1]
    return name, r, k, te, p, fit_s, scores(y_tr[te], p, thr)


out = Parallel(n_jobs=2)(delayed(run)(*j) for j in jobs)
folds, oof = [], {n: np.full(len(y_tr), np.nan) for n in NAMES}
for name, r, k, te, p, fit_s, sc in out:
    folds.append({"model": name, "repeat": r, "fold": k, "fit_s": fit_s, **sc})
    if r == SEED:
        oof[name][te] = p
folds = pd.DataFrame(folds)
folds.to_csv(TABLES / "q5_cv_folds.csv", index=False)
np.savez_compressed(RESULTS / "q5_oof.npz", y=y_tr, **{SHORT[n]: oof[n] for n in NAMES})
cv = {}
rows = []
for n in NAMES:
    f = folds[folds.model == n]
    rep_means = f.groupby("repeat")[["pr_auc", "f1_macro"]].mean()
    cv[n] = {m: {"mean": float(f[m].mean()), "sd": float(f[m].std(ddof=1)),
                 "min": float(f[m].min()), "max": float(f[m].max())}
             for m in ["pr_auc", "roc_auc", "f1_macro", "accuracy"]}
    cv[n]["sd_of_repeat_means_pr_auc"] = float(rep_means.pr_auc.std(ddof=1))
    cv[n]["fit_s_mean"] = float(f.fit_s.mean())
    rows.append({"Model": n, "Family": CAND[n][2], "$t^*$": f"{CAND[n][1]:.2f}",
                 "PR-AUC": f"{cv[n]['pr_auc']['mean']:.4f} $\\pm$ {cv[n]['pr_auc']['sd']:.4f}",
                 "ROC-AUC": f"{cv[n]['roc_auc']['mean']:.4f} $\\pm$ {cv[n]['roc_auc']['sd']:.4f}",
                 "Macro-F1": f"{cv[n]['f1_macro']['mean']:.4f} $\\pm$ {cv[n]['f1_macro']['sd']:.4f}",
                 "Accuracy": f"{cv[n]['accuracy']['mean']:.4f} $\\pm$ {cv[n]['accuracy']['sd']:.4f}",
                 "PR-AUC range": f"{cv[n]['pr_auc']['min']:.3f}--{cv[n]['pr_auc']['max']:.3f}"})
S["cv"] = cv
save_tex(pd.DataFrame(rows), "q5_cv", r">{\raggedright\arraybackslash}p{2.6cm}lccccccc"[:-1],
         ["Model", "Family"])

# fold-wise rank of each model (same folds for all models -> paired)
piv = folds.pivot_table(index=["repeat", "fold"], columns="model", values="pr_auc")
ranks = piv.rank(axis=1, ascending=False)
S["mean_rank_pr_auc"] = {n: float(ranks[n].mean()) for n in NAMES}
S["gb_first_in_folds"] = int((ranks["Gradient boosting (Q4)"] == 1).sum())
S["friedman"] = dict(zip(["stat", "p"], map(float, stats.friedmanchisquare(
    *[piv[n].to_numpy() for n in NAMES]))))


# Nadeau-Bengio corrected resampled t-test on paired fold differences
def corrected_t(a, b, n_train, n_test):
    d = np.asarray(a) - np.asarray(b)
    J = len(d)
    var = d.var(ddof=1) * (1 / J + n_test / n_train)
    tval = d.mean() / np.sqrt(var)
    return float(d.mean()), float(tval), float(2 * stats.t.sf(abs(tval), J - 1))


n_te = len(y_tr) // 5
n_trf = len(y_tr) - n_te
S["corrected_t"] = {}
for a_, b_ in [("Gradient boosting (Q4)", "LR + capital cat. + splines (Q2e)"),
               ("Gradient boosting (Q4)", "Random forest (Q4)"),
               ("LR + capital cat. + splines (Q2e)", "Categorical NB (Q2)")]:
    for m in ["pr_auc", "f1_macro"]:
        pv = folds.pivot_table(index=["repeat", "fold"], columns="model", values=m)
        d, tv, pval = corrected_t(pv[a_], pv[b_], n_trf, n_te)
        S["corrected_t"][f"{SHORT[a_]} vs {SHORT[b_]} | {m}"] = {
            "mean_diff": d, "t": tv, "p": pval,
            "folds_a_better": int((pv[a_] > pv[b_]).sum())}

fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw={"wspace": 0.3})
for a, m, lab in [(ax[0], "pr_auc", "PR-AUC"), (ax[1], "f1_macro", "Macro-F1 at $t^*$")]:
    for i, n in enumerate(NAMES):
        v = folds[folds.model == n][m].to_numpy()
        jit = np.random.default_rng(i).uniform(-0.12, 0.12, len(v))
        a.scatter(np.full(len(v), i) + jit, v, s=10, color=COL[SHORT[n]], alpha=0.7,
                  edgecolor="none")
        a.errorbar(i + 0.28, v.mean(), yerr=v.std(ddof=1), fmt="o", color=PALETTE["text"],
                   ms=4, capsize=3, lw=1.2)
    a.set_xticks(range(len(NAMES)), [SHORT[n] for n in NAMES])
    a.set_title(f"{lab}: 15 folds (3$\\times$5-fold CV)"); a.grid(axis="x", visible=False)
ax[0].set_ylabel("score on held-out fold")
savefig(fig, "q5_cv_folds")
TIMES["a_cv"] = time.time() - t
print("CV done", {SHORT[n]: round(cv[n]["pr_auc"]["mean"], 4) for n in NAMES}, flush=True)

# ============================================================================
# Fit every candidate once on the full training partition
# ============================================================================
t = time.time()
fitted, cost = {}, {}
for n in NAMES:
    t1 = time.perf_counter()
    fitted[n] = clone(CAND[n][0]).fit(X_tr, y_tr)
    fit_s = time.perf_counter() - t1
    pr = []
    for _ in range(3):
        t1 = time.perf_counter()
        fitted[n].predict_proba(X_va)
        pr.append(time.perf_counter() - t1)
    cost[n] = {"fit_s": fit_s, "ms_per_1000": 1e6 * min(pr) / len(y_va),
               "model_kb": len(pickle.dumps(fitted[n])) / 1024}
S["cost"] = cost
p_va = {n: fitted[n].predict_proba(X_va)[:, 1] for n in NAMES}
S["val_clean"] = {n: scores(y_va, p_va[n], CAND[n][1]) for n in NAMES}
TIMES["fit"] = time.time() - t

# ============================================================================
# (b) Robustness: survey non-response at deployment.
#     Each of the 12 input values of a validation row is blanked (set to
#     missing) independently with probability s. Models were trained on
#     clean data. The SAME masks (seeded) are applied to every model.
# ============================================================================
t = time.time()
SEV = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
REPS = 5
rob = []
for s in SEV:
    for rep in range(REPS if s > 0 else 1):
        mask = np.random.default_rng(1000 * rep + int(100 * s)).random(X_va.shape) < s
        Xc = X_va.copy()
        for j, c in enumerate(FEATURES):
            if pd.api.types.is_numeric_dtype(Xc[c]):
                Xc[c] = Xc[c].astype(float)
            Xc.loc[mask[:, j], c] = np.nan
        for n in NAMES:
            p = fitted[n].predict_proba(Xc)[:, 1]
            rob.append({"model": n, "severity": s, "rep": rep,
                        "cells_missing": float(mask.mean()),
                        **scores(y_va, p, CAND[n][1])})
rob = pd.DataFrame(rob)
rob.to_csv(TABLES / "q5_robustness_raw.csv", index=False)
agg = rob.groupby(["model", "severity"]).agg(f1=("f1_macro", "mean"), f1_sd=("f1_macro", "std"),
                                             ap=("pr_auc", "mean")).reset_index()
S["robustness"] = agg.to_dict(orient="records")
rrows, robscore = [], {}
for n in NAMES:
    a = agg[agg.model == n].set_index("severity")
    retained = a.f1 / a.f1.loc[0.0]
    robscore[n] = float(retained.loc[[0.1, 0.2, 0.3, 0.4, 0.5]].mean())
    rrows.append({"Model": n, **{f"{int(100 * s)}\\%": f"{a.f1.loc[s]:.3f}" for s in SEV},
                  "Mean retained": f"{100 * robscore[n]:.1f}\\%"})
S["robustness_retained"] = robscore
save_tex(pd.DataFrame(rrows), "q5_robustness", r">{\raggedright\arraybackslash}p{3.0cm}ccccccr",
         ["Model"])
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"wspace": 0.28})
for n in NAMES:
    a = agg[agg.model == n]
    ax[0].errorbar(100 * a.severity, a.f1, yerr=a.f1_sd.fillna(0), color=COL[SHORT[n]],
                   lw=2, marker="o", ms=3.5, capsize=2, label=SHORT[n])
    ax[1].plot(100 * a.severity, a.f1 / a.f1.iloc[0], color=COL[SHORT[n]], lw=2,
               marker="o", ms=3.5, label=SHORT[n])
ax[0].set_xlabel("share of input values missing (%)"); ax[0].set_ylabel("Macro-F1 at $t^*$")
ax[0].set_title("Validation Macro-F1 vs. severity"); ax[0].legend(fontsize=7, ncol=2)
ax[1].set_xlabel("share of input values missing (%)"); ax[1].set_ylabel("share of clean Macro-F1")
ax[1].set_title("Relative to each model's clean score")
savefig(fig, "q5_robustness")
TIMES["b_robustness"] = time.time() - t

# ============================================================================
# (c) Paired bootstrap of the difference between two models
#     sampling unit: one person (row); B = 2000; the same resampled index
#     set is applied to both models (paired); percentile 95% intervals.
# ============================================================================
t = time.time()
B = 2000
A, Bm = "Gradient boosting (Q4)", "LR + capital cat. + splines (Q2e)"


def paired_boot(y, pa, pb, ta, tb, seed):
    rs = np.random.default_rng(seed)
    d_ap, d_f1 = np.empty(B), np.empty(B)
    for b in range(B):
        i = rs.integers(0, len(y), len(y))
        d_ap[b] = average_precision_score(y[i], pa[i]) - average_precision_score(y[i], pb[i])
        d_f1[b] = (f1_score(y[i], (pa[i] >= ta).astype(int), average="macro")
                   - f1_score(y[i], (pb[i] >= tb).astype(int), average="macro"))
    return d_ap, d_f1


boot = {}
for lab, y, pa, pb in [("validation", y_va, p_va[A], p_va[Bm]),
                       ("out-of-fold (training, CV repeat 1)", y_tr, oof[A], oof[Bm])]:
    d_ap, d_f1 = paired_boot(y, pa, pb, CAND[A][1], CAND[Bm][1], SEED)
    obs_ap = average_precision_score(y, pa) - average_precision_score(y, pb)
    obs_f1 = (f1_score(y, (pa >= CAND[A][1]).astype(int), average="macro")
              - f1_score(y, (pb >= CAND[Bm][1]).astype(int), average="macro"))
    boot[lab] = {"n": int(len(y)),
                 "pr_auc": {"observed": float(obs_ap), "lo": float(np.percentile(d_ap, 2.5)),
                            "hi": float(np.percentile(d_ap, 97.5)),
                            "share_gt0": float((d_ap > 0).mean())},
                 "f1_macro": {"observed": float(obs_f1), "lo": float(np.percentile(d_f1, 2.5)),
                              "hi": float(np.percentile(d_f1, 97.5)),
                              "share_gt0": float((d_f1 > 0).mean())},
                 "_d": (d_ap, d_f1)}
S["bootstrap"] = {k: {kk: vv for kk, vv in v.items() if kk != "_d"} for k, v in boot.items()}
S["bootstrap_pair"] = [A, Bm]
save_tex(pd.DataFrame([{
    "Predictions": k, "$n$ (rows)": v["n"],
    "$\\Delta$ PR-AUC [95\\% CI]": f"{v['pr_auc']['observed']:+.4f} [{v['pr_auc']['lo']:+.4f}, {v['pr_auc']['hi']:+.4f}]",
    "$\\Delta$ Macro-F1 [95\\% CI]": f"{v['f1_macro']['observed']:+.4f} [{v['f1_macro']['lo']:+.4f}, {v['f1_macro']['hi']:+.4f}]",
    "Resamples with $\\Delta$PR-AUC$>$0": f"{100 * v['pr_auc']['share_gt0']:.1f}\\%"}
    for k, v in boot.items()]), "q5_bootstrap", "lrccr", ["Predictions"])
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.4), gridspec_kw={"wspace": 0.25})
for a, j, lab in [(ax[0], 0, "$\\Delta$ PR-AUC (GB $-$ LR+)"),
                  (ax[1], 1, "$\\Delta$ Macro-F1 (GB $-$ LR+)")]:
    for k, col in [("validation", PALETTE["blue"]),
                   ("out-of-fold (training, CV repeat 1)", PALETTE["orange"])]:
        a.hist(boot[k]["_d"][j], bins=50, color=col, alpha=0.55,
               label="validation (n=7,319)" if k == "validation" else "out-of-fold (n=34,152)")
    a.axvline(0, color=PALETTE["text"], lw=1)
    a.set_xlabel(lab); a.grid(axis="x", visible=False)
ax[0].set_ylabel(f"bootstrap resamples (B={B})"); ax[0].legend(fontsize=6.5, loc="upper left")
savefig(fig, "q5_bootstrap")
TIMES["c_bootstrap"] = time.time() - t

# ============================================================================
# (d) Multi-criteria selection table + weight sensitivity
# ============================================================================
t = time.time()
INTERP = {"Logistic regression (Q2)": 5, "Categorical NB (Q2)": 4,
          "LR + capital cat. + splines (Q2e)": 4, "Random forest (Q4)": 2,
          "Gradient boosting (Q4)": 2}
SIMPLE = {"Logistic regression (Q2)": 5, "Categorical NB (Q2)": 3,
          "LR + capital cat. + splines (Q2e)": 4, "Random forest (Q4)": 3,
          "Gradient boosting (Q4)": 3}
crit = pd.DataFrame({
    "pred": {n: cv[n]["pr_auc"]["mean"] for n in NAMES},
    "robust": robscore,
    "interp": INTERP,
    "train": {n: -np.log10(cost[n]["fit_s"]) for n in NAMES},          # lower cost better
    "infer": {n: -np.log10(cost[n]["ms_per_1000"]) for n in NAMES},
    "simple": SIMPLE})
W = {"pred": 0.35, "robust": 0.20, "interp": 0.15, "train": 0.075, "infer": 0.075,
     "simple": 0.15}


def normalise(c, how="minmax"):
    if how == "minmax":
        return (c - c.min()) / (c.max() - c.min())
    return (c.rank(method="average") - 1) / (len(c) - 1)            # rank-based


def score(w, how="minmax"):
    N = crit.apply(lambda c: normalise(c, how))
    return (N * pd.Series(w)).sum(axis=1) / sum(w.values())


base = score(W)
WINNER = base.idxmax()
S["mc_scores"] = base.to_dict()
S["mc_winner"] = WINNER
N = crit.apply(normalise)
mc = pd.DataFrame({
    "Model": NAMES,
    "CV PR-AUC": [f"{cv[n]['pr_auc']['mean']:.4f}" for n in NAMES],
    "Robustness (retained)": [f"{100 * robscore[n]:.1f}\\%" for n in NAMES],
    "Interpret. (1--5)": [INTERP[n] for n in NAMES],
    "Fit (s)": [f"{cost[n]['fit_s']:.1f}" for n in NAMES],
    "Predict (ms/1k)": [f"{cost[n]['ms_per_1000']:.1f}" for n in NAMES],
    "Simplicity (1--5)": [SIMPLE[n] for n in NAMES],
    "Model size (KB)": [f"{cost[n]['model_kb']:,.0f}" for n in NAMES],
    "Weighted score": [f"{base[n]:.3f}" for n in NAMES]})
save_tex(mc, "q5_multicriteria", r">{\raggedright\arraybackslash}p{2.6cm}cccccccc", ["Model"])
save_tex(pd.DataFrame({"Model": NAMES, **{k: [f"{N.loc[n, k]:.2f}" for n in NAMES]
                                          for k in W}}).rename(columns={
    "pred": "Perf. (0.35)", "robust": "Robust. (0.20)", "interp": "Interp. (0.15)",
    "train": "Train (0.075)", "infer": "Infer. (0.075)", "simple": "Simpl. (0.15)"}),
    "q5_multicriteria_norm", r">{\raggedright\arraybackslash}p{3.0cm}cccccc", ["Model"])

# sensitivity 1: one weight at a time x0.5 / x1.5 / x0 (others renormalised)
oat = []
for k in W:
    for f in [0.0, 0.5, 1.5, 2.0]:
        w = dict(W); w[k] = W[k] * f
        sc = score(w)
        oat.append({"criterion": k, "factor": f, "winner": sc.idxmax(),
                    "margin": float(sc.max() - sc.drop(sc.idxmax()).max())})
oat = pd.DataFrame(oat)
S["oat"] = oat.to_dict(orient="records")
S["oat_winner_changes"] = int((oat.winner != WINNER).sum())
# sensitivity 2: 10,000 random weight vectors (uniform on the simplex)
rs = np.random.default_rng(SEED)
Wm = rs.dirichlet(np.ones(len(W)), 10000)
Nm = N[list(W)].to_numpy()
wins = pd.Series(np.array(NAMES)[(Nm @ Wm.T).argmax(axis=0)]).value_counts(normalize=True)
S["dirichlet_win_share"] = wins.to_dict()
# sensitivity 3: alternative normalisation and named scenarios
scen = {"base weights": (W, "minmax"),
        "base weights, rank normalisation": (W, "rank"),
        "equal weights": ({k: 1 for k in W}, "minmax"),
        "performance only": ({**{k: 0 for k in W}, "pred": 1}, "minmax"),
        "performance + robustness only": ({**{k: 0 for k in W}, "pred": 0.6, "robust": 0.4}, "minmax"),
        "no interpretability, no simplicity": ({**W, "interp": 0, "simple": 0}, "minmax"),
        "interpretability-first (0.35/0.35 swap)": ({**W, "pred": 0.15, "interp": 0.35}, "minmax")}
scen_rows = []
for lab, (w, how) in scen.items():
    sc = score(w, how)
    srt = sc.sort_values(ascending=False)
    scen_rows.append({"Scenario": lab, "Winner": srt.index[0],
                      "Runner-up": srt.index[1],
                      "Margin": f"{srt.iloc[0] - srt.iloc[1]:.3f}"})
S["scenarios"] = scen_rows
save_tex(pd.DataFrame(scen_rows), "q5_scenarios",
         r">{\raggedright\arraybackslash}p{4.2cm}>{\raggedright\arraybackslash}p{3.4cm}>{\raggedright\arraybackslash}p{3.4cm}r",
         ["Scenario", "Winner", "Runner-up"])
oat_tab = oat.pivot(index="criterion", columns="factor", values="winner").reindex(list(W))
oat_tab = oat_tab.map(lambda v: SHORT[v])
oat_tab.columns = [f"weight $\\times${f:g}" for f in oat_tab.columns]
oat_tab.insert(0, "Criterion (base weight)", [f"{k} ({W[k]:g})" for k in oat_tab.index])
save_tex(oat_tab.reset_index(drop=True), "q5_oat", "lcccc", ["Criterion (base weight)"])

fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"wspace": 0.45,
                                                              "width_ratios": [1.2, 1]})
o = base.sort_values()
ax[0].barh([SHORT[n] for n in o.index], o.values, color=[COL[SHORT[n]] for n in o.index],
           height=0.55)
for i, v in enumerate(o.values):
    ax[0].text(v + 0.01, i, f"{v:.3f}", va="center", fontsize=7.5)
ax[0].set_xlim(0, 1); ax[0].set_xlabel("weighted score (base weights)")
ax[0].set_title("Multi-criteria score"); ax[0].grid(axis="y", visible=False)
ws = pd.Series({SHORT[n]: wins.get(n, 0.0) for n in NAMES}).sort_values()
ax[1].barh(ws.index, 100 * ws.values, color=[COL[k] for k in ws.index], height=0.55)
for i, v in enumerate(ws.values):
    ax[1].text(100 * v + 1, i, f"{100 * v:.1f}%", va="center", fontsize=7.5)
ax[1].set_xlim(0, 100); ax[1].set_xlabel("% of 10,000 random weightings won")
ax[1].set_title("Weight sensitivity"); ax[1].grid(axis="y", visible=False)
savefig(fig, "q5_multicriteria")
TIMES["d_selection"] = time.time() - t

# ============================================================================
# FREEZE: everything the final test needs, written BEFORE any test access
# ============================================================================
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


frozen = {
    "frozen_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "candidates": {n: {"threshold": CAND[n][1], "family": CAND[n][2],
                       "params": {k: (v if isinstance(v, (int, float, str, type(None)))
                                      else str(v))
                                  for k, v in CAND[n][0].named_steps["clf"].get_params().items()
                                  if k in ("C", "alpha", "n_estimators", "max_depth",
                                           "max_features", "min_samples_leaf",
                                           "learning_rate", "random_state")}}
                   for n in NAMES},
    "training_data": "training partition only (34,152 rows), as in Q2/Q4",
    "selection_rule": ("highest weighted multi-criteria score with the base weights and "
                       "min-max normalisation over the five candidates; ties broken by "
                       "higher CV PR-AUC. Test results are reported for all candidates "
                       "and do not change the selection."),
    "weights": W, "interpretability_scores": INTERP, "simplicity_scores": SIMPLE,
    "selected_model": WINNER,
    "comparison_pair_for_test": [A, Bm],
    "hashes": {"splits.csv": sha(SPLIT_PATH), "common.py": sha(ROOT / "src" / "common.py"),
               "q5_selection.py": sha(Path(__file__))},
}
(RESULTS / "q5_frozen.json").write_text(json.dumps(frozen, indent=2))
S["frozen"] = frozen
S["times_s"] = {k: round(v, 1) for k, v in TIMES.items()}
S["total_time_s"] = round(time.time() - T0, 1)
(RESULTS / "q5_summary.json").write_text(json.dumps(S, indent=2, default=str))
print(json.dumps({"winner": WINNER, "scores": S["mc_scores"], "dirichlet": S["dirichlet_win_share"],
                  "times": S["times_s"]}, indent=1, default=str))
