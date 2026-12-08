"""Question 4 - Decision trees, bagging and boosting (Adult data, fixed split).

Run from the project root, AFTER q1_data_preparation.py (and q2 for the
reference settings):      python src/q4_trees_ensembles.py
Protocol identical to Q2: 5-fold stratified CV (seed 42) on the training
partition; selection by CV PR-AUC; decision threshold t* from out-of-fold
training predictions (max macro-F1); validation partition for evaluation and
analysis; the test partition is NOT used.
Runtime on a 2-core CPU: about 25 minutes (boosting grids dominate).
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (AdaBoostClassifier, GradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             roc_auc_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_val_predict, cross_validate)
from sklearn.naive_bayes import CategoricalNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CAPITAL, CATEGORICAL, FEATURES, FIGURES, NUMERIC, PALETTE,
                    RESULTS, SEED, TABLES, NBRepresentation, _categorical_branch,
                    build_preprocessor, get_xy, latex_escape, load_split_frames,
                    setup_matplotlib, to_latex_table)

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
plt = setup_matplotlib()
T0 = time.time()
S: dict = {}
TIMES: dict = {}
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
SCORING = {"ap": "average_precision", "roc_auc": "roc_auc"}
THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.01), 2)
Q2 = json.loads((RESULTS / "q2_summary.json").read_text())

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


def dense_tree_pre():
    """Tree representation (Q1c): median impute, 'Missing' level, one-hot,
    no scaling; dense output for the ensemble implementations."""
    return ColumnTransformer(build_preprocessor("tree").transformers,
                             sparse_threshold=0)


def plot_tree_tuning(dtres, bp):
    """CV PR-AUC vs depth per criterion, and vs leaf size / ccp for an
    unlimited tree and a depth-8 tree (best criterion)."""
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.5), gridspec_kw={"wspace": 0.35})
    dd = dtres.assign(depth=pd.to_numeric(dtres.param_clf__max_depth,
                                          errors="coerce").fillna(30).astype(int))
    for crit, col in [("gini", PALETTE["blue"]), ("entropy", PALETTE["orange"])]:
        s_ = dd[dd.param_clf__criterion == crit].groupby("depth").mean_test_ap.max()
        ax[0].plot(s_.index, s_.values, color=col, lw=2, marker="o", ms=3, label=crit)
    ax[0].set_xticks([3, 5, 7, 9, 12, 15, 30], ["3", "5", "7", "9", "12", "15", "None"])
    ax[0].set_xlabel("max_depth"); ax[0].set_ylabel("CV PR-AUC")
    ax[0].set_title("Depth (best leaf/ccp)"); ax[0].legend(fontsize=7)
    crit = bp["criterion"]
    for dep, col, lab in [(30, PALETTE["blue"], "depth None"),
                          (9, PALETTE["orange"], "depth 9")]:
        s_ = dd[(dd.param_clf__criterion == crit) & (dd.depth == dep)
                & (dd.param_clf__ccp_alpha == 0.0)].sort_values("param_clf__min_samples_leaf")
        ax[1].plot(s_.param_clf__min_samples_leaf.astype(int), s_.mean_test_ap, color=col,
                   lw=2, marker="o", ms=3, label=f"{lab}, no pruning")
        s_ = dd[(dd.param_clf__criterion == crit) & (dd.depth == dep)
                & (dd.param_clf__min_samples_leaf == 1)].sort_values("param_clf__ccp_alpha")
        ax[2].plot(np.arange(len(s_)), s_.mean_test_ap, color=col, lw=2, marker="o",
                   ms=3, label=f"{lab}, leaf 1")
    ax[1].set_xscale("log"); ax[1].set_xlabel("min_samples_leaf")
    ax[1].set_title(f"Leaf size ({crit})"); ax[1].legend(fontsize=7)
    ax[2].set_xticks(range(4), ["0", "1e-4", "3e-4", "1e-3"])
    ax[2].set_xlabel("ccp_alpha (cost-complexity pruning)")
    ax[2].set_title(f"Pruning ({crit})"); ax[2].legend(fontsize=7)
    savefig(fig, "q4_tree_tuning")


def plot_small_tree(small, names):
    """Compact drawing of a small tree: split rule in internal nodes,
    'share of training rows / share >50K' in every node."""
    from matplotlib.patches import FancyBboxPatch
    tr = small.tree_
    short = {"marital-status_Married-civ-spouse": "married (civ. spouse)"}
    n_tot = tr.n_node_samples[0]
    pos, nxt = {}, [0]

    def layout(node, depth):
        l, r = tr.children_left[node], tr.children_right[node]
        if l == -1:
            pos[node] = (nxt[0], depth); nxt[0] += 1
        else:
            layout(l, depth + 1); layout(r, depth + 1)
            pos[node] = ((pos[l][0] + pos[r][0]) / 2, depth)
    layout(0, 0)
    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    for node, (x, d) in pos.items():
        y = -d
        l, r = tr.children_left[node], tr.children_right[node]
        share = tr.n_node_samples[node] / n_tot
        pos_rate = tr.value[node][0][1] / tr.value[node][0].sum()
        stats = f"{100 * share:.1f}% of rows\n{100 * pos_rate:.0f}% >50K"
        if l != -1:
            f = names[tr.feature[node]]
            rule = (f"{short.get(f, f)}?" if f in short
                    else f"{f} ≤ {tr.threshold[node]:,.1f}")
            txt = rule + "\n" + stats
            # left child = feature <= threshold; for the one-hot root this
            # means the indicator is 0, i.e. NOT married
            for c, lab in [(l, "no" if f in short else "≤"),
                           (r, "yes" if f in short else ">")]:
                xc, dc = pos[c]
                top = 0.30 if tr.children_left[c] == -1 else 0.40
                ax.annotate("", xy=(xc, -dc + top), xytext=(x, y - 0.40),
                            arrowprops=dict(arrowstyle="-|>", color=PALETTE["text2"],
                                            lw=0.8, shrinkA=0, shrinkB=0))
                ax.text((x + xc) / 2, (y - dc) / 2 - 0.02, lab, fontsize=6.5,
                        color=PALETTE["text2"], ha="center", va="center",
                        bbox=dict(fc="white", ec="none", pad=0.5))
        else:
            txt = stats
        col = PALETTE["orange"] if pos_rate >= 0.5 else PALETTE["blue"]
        ax.text(x, y, txt, ha="center", va="center", fontsize=6.5,
                color=PALETTE["text"], linespacing=1.15,
                bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=col, lw=1.4))
    ax.set_xlim(-0.6, nxt[0] - 0.4); ax.set_ylim(-3.45, 0.5)
    ax.axis("off")
    savefig(fig, "q4_small_tree")


def plot_rf_behaviour(growth, depth_rows, mf_rows):
    fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.6), gridspec_kw={"wspace": 0.38})
    g = pd.DataFrame(growth)
    ax[0].plot(g.n, g.train, color=PALETTE["blue"], lw=2, marker="o", ms=3, label="training")
    ax[0].plot(g.n, g.val, color=PALETTE["orange"], lw=2, marker="o", ms=3, label="validation")
    ax[0].set_xscale("log"); ax[0].set_xlabel("number of trees"); ax[0].set_ylabel("PR-AUC")
    ax[0].set_title("Number of trees"); ax[0].legend(fontsize=7)
    g = pd.DataFrame(depth_rows)
    ax[1].plot(g.depth, g.train, color=PALETTE["blue"], lw=2, marker="o", ms=3, label="training")
    ax[1].plot(g.depth, g.val, color=PALETTE["orange"], lw=2, marker="o", ms=3, label="validation")
    ax[1].set_xticks([2, 6, 12, 20, 30], ["2", "6", "12", "20", "None"])
    ax[1].set_xlabel("max_depth"); ax[1].set_title("Tree depth (200 trees)")
    g = pd.DataFrame(mf_rows)
    x = np.arange(len(g))
    ax[2].plot(x, g.val, color=PALETTE["orange"], lw=2, marker="o", ms=3,
               label="forest: val. PR-AUC")
    ax[2].plot(x, g.tree_val_ap, color=PALETTE["aqua"], lw=2, marker="o", ms=3,
               label="single tree: val. PR-AUC")
    ax[2].plot(x, g.tree_corr, color=PALETTE["text2"], lw=1.6, ls="--", marker="o", ms=3,
               label="mean tree correlation")
    ax[2].set_xticks(x, [f"{k}" for k in g.k]); ax[2].set_xlabel("features per split")
    ax[2].set_ylabel("PR-AUC  /  correlation")
    ax[2].set_title("max_features (val.)"); ax[2].legend(fontsize=6.3, loc="lower right")
    ax[2].set_ylim(0, 1)
    savefig(fig, "q4_rf_behaviour")


if "--figures-only" in sys.argv:          # redraw from saved outputs, no tuning
    _S = json.loads((RESULTS / "q4_summary.json").read_text())
    _dtres = pd.read_csv(TABLES / "q4_grid_tree.csv")
    _dtres["param_clf__criterion"] = _dtres["param_clf__criterion"].astype(str)
    plot_tree_tuning(_dtres, _S["dt_best"]["params"])
    _pre = dense_tree_pre().fit(X_tr)
    _names = [n.split("__", 1)[1] for n in _pre.get_feature_names_out()]
    plot_small_tree(DecisionTreeClassifier(max_depth=3, criterion="gini", random_state=SEED)
                    .fit(_pre.transform(X_tr), y_tr), _names)
    plot_rf_behaviour(_S["rf_growth"], _S["rf_depth"], _S["rf_max_features"])
    sys.exit(0)


# ============================================================================
# (b) Single decision tree: criterion x depth x leaf size x pruning (ccp)
# ============================================================================
t = time.time()
dt_pipe = Pipeline([("pre", dense_tree_pre()),
                    ("clf", DecisionTreeClassifier(random_state=SEED))])
dt_grid = {"clf__criterion": ["gini", "entropy"],
           "clf__max_depth": [3, 5, 7, 9, 12, 15, None],
           "clf__min_samples_leaf": [1, 5, 20, 50, 100],
           "clf__ccp_alpha": [0.0, 1e-4, 3e-4, 1e-3]}
gs = GridSearchCV(dt_pipe, dt_grid, cv=CV, scoring=SCORING, refit="ap", n_jobs=2)
gs.fit(X_tr, y_tr)
dtres = pd.DataFrame(gs.cv_results_)
dtres.drop(columns="params").to_csv(TABLES / "q4_grid_tree.csv", index=False)
S["dt_best"] = {"params": {k.split("__")[1]: v for k, v in gs.best_params_.items()},
                "cv_ap": float(dtres.mean_test_ap[gs.best_index_]),
                "cv_ap_sd": float(dtres.std_test_ap[gs.best_index_]),
                "cv_roc_auc": float(dtres.mean_test_roc_auc[gs.best_index_])}
crit_rows = []
for crit in ["gini", "entropy"]:
    sub = dtres[dtres.param_clf__criterion == crit]
    b = sub.loc[sub.mean_test_ap.idxmax()]
    S[f"dt_best_{crit}"] = {"cv_ap": float(b.mean_test_ap), "sd": float(b.std_test_ap),
                            "depth": None if pd.isna(b.param_clf__max_depth)
                            else int(b.param_clf__max_depth),
                            "leaf": int(b.param_clf__min_samples_leaf),
                            "ccp": float(b.param_clf__ccp_alpha)}
    crit_rows.append({"Criterion": crit,
                      "Best max depth": "None" if pd.isna(b.param_clf__max_depth)
                      else int(b.param_clf__max_depth),
                      "Best min leaf": int(b.param_clf__min_samples_leaf),
                      "Best ccp alpha": f"{b.param_clf__ccp_alpha:g}",
                      "CV PR-AUC": f"{b.mean_test_ap:.4f} $\\pm$ {b.std_test_ap:.4f}",
                      "CV ROC-AUC": f"{b.mean_test_roc_auc:.4f}"})
save_tex(pd.DataFrame(crit_rows), "q4_dt_criteria", "lrrrcc", [])
# 'log_loss' is the same impurity as 'entropy' in scikit-learn: verify
Zchk = dense_tree_pre().fit(X_tr).transform(X_tr)
e = DecisionTreeClassifier(criterion="entropy", max_depth=8, random_state=SEED).fit(Zchk, y_tr)
ll = DecisionTreeClassifier(criterion="log_loss", max_depth=8, random_state=SEED).fit(Zchk, y_tr)
S["entropy_equals_log_loss"] = bool(
    np.array_equal(e.tree_.feature, ll.tree_.feature)
    and np.allclose(e.tree_.threshold, ll.tree_.threshold))

plot_tree_tuning(dtres, S["dt_best"]["params"])

# small, readable tree (depth 3) fitted on the training partition
pre_small = dense_tree_pre().fit(X_tr)
names = [n.split("__", 1)[1] for n in pre_small.get_feature_names_out()]
Ztr_s, Zva_s = pre_small.transform(X_tr), pre_small.transform(X_va)
small = DecisionTreeClassifier(max_depth=3, criterion="gini",
                               random_state=SEED).fit(Ztr_s, y_tr)
S["small_tree_val_ap"] = float(average_precision_score(y_va, small.predict_proba(Zva_s)[:, 1]))
plot_small_tree(small, names)
(RESULTS / "q4_small_tree.txt").write_text(export_text(small, feature_names=names,
                                                         show_weights=True))
# leaf table: rule, training share/size, validation share/size
leaf_tr, leaf_va = small.apply(Ztr_s), small.apply(Zva_s)
tr_ = small.tree_


def path_to(node):
    parent = {}
    for p in range(tr_.node_count):
        for c, side in [(tr_.children_left[p], "<="), (tr_.children_right[p], ">")]:
            if c != -1:
                parent[c] = (p, side)
    rule = []
    while node in parent:
        p, side = parent[node]
        rule.append(f"{names[tr_.feature[p]]} {side} {tr_.threshold[p]:.1f}")
        node = p
    return list(reversed(rule))


leaf_rows = []
for leaf in np.unique(leaf_tr):
    m_tr, m_va = leaf_tr == leaf, leaf_va == leaf
    leaf_rows.append({"Leaf": int(leaf), "Rule": " AND ".join(path_to(leaf)),
                      "n train": int(m_tr.sum()),
                      "$>$50K train": f"{100 * y_tr[m_tr].mean():.1f}\\%",
                      "n val": int(m_va.sum()),
                      "$>$50K val": f"{100 * y_va[m_va].mean():.1f}\\%" if m_va.any() else "--"})
leaves = pd.DataFrame(leaf_rows)
S["small_tree_leaves"] = leaf_rows
leaves_tex = leaves.copy()
leaves_tex["Rule"] = leaves_tex["Rule"].map(
    lambda s: latex_escape(s).replace(" AND ", " $\\wedge$ ")
    .replace("$<$=", "$\\le$").replace(" $>$ ", " $>$ "))
leaves_tex.drop(columns="Leaf").to_csv(TABLES / "q4_small_tree_leaves.csv", index=False)
d = leaves_tex.drop(columns="Leaf")
to_latex_table(d, TABLES / "q4_small_tree_leaves.tex",
               colspec=r">{\raggedright\arraybackslash}p{8.2cm}rrrr", escape=False)
TIMES["b_tree"] = time.time() - t

# ============================================================================
# (a)+(c) Random forest: CV tuning
# ============================================================================
t = time.time()
rf_pipe = Pipeline([("pre", dense_tree_pre()),
                    ("clf", RandomForestClassifier(n_estimators=200, n_jobs=2,
                                                   random_state=SEED))])
rf_grid = {"clf__max_depth": [12, 20, None],
           "clf__max_features": ["sqrt", 0.33],
           "clf__min_samples_leaf": [1, 3, 10]}
gs = GridSearchCV(rf_pipe, rf_grid, cv=CV, scoring=SCORING, refit="ap", n_jobs=1)
gs.fit(X_tr, y_tr)
rfres = pd.DataFrame(gs.cv_results_)
rfres.drop(columns="params").to_csv(TABLES / "q4_grid_rf.csv", index=False)
S["rf_best"] = {"params": {k.split("__")[1]: v for k, v in gs.best_params_.items()},
                "cv_ap": float(rfres.mean_test_ap[gs.best_index_]),
                "cv_ap_sd": float(rfres.std_test_ap[gs.best_index_]),
                "cv_roc_auc": float(rfres.mean_test_roc_auc[gs.best_index_])}
best_rf = gs.best_estimator_
TIMES["c_rf_cv"] = time.time() - t
print("RF", S["rf_best"], flush=True)

# ============================================================================
# (d) Boosting: staged CV over n_estimators x learning_rate x depth
#     (one fit per configuration and fold; all ensemble sizes read from the
#      staged predictions, so every size is evaluated on held-out folds)
# ============================================================================
t = time.time()
CHECK = [10, 25, 50, 100, 150, 200, 300, 400]


def staged_fold(make, tr_idx, va_idx):
    pre = dense_tree_pre().fit(X_tr.iloc[tr_idx])
    Za, Zb = pre.transform(X_tr.iloc[tr_idx]), pre.transform(X_tr.iloc[va_idx])
    m = make().fit(Za, y_tr[tr_idx])
    out = {}
    for k, p in enumerate(m.staged_predict_proba(Zb), start=1):
        if k in CHECK:
            out[k] = average_precision_score(y_tr[va_idx], p[:, 1])
    return out


def staged_cv(make):
    folds = Parallel(n_jobs=2)(delayed(staged_fold)(make, a, b)
                               for a, b in CV.split(X_tr, y_tr))
    return {k: (float(np.mean([f[k] for f in folds])),
                float(np.std([f[k] for f in folds]))) for k in CHECK}


boost_rows = []
families = {
    "AdaBoost": (lambda lr, d: (lambda: AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=d), n_estimators=max(CHECK),
        learning_rate=lr, random_state=SEED)), [0.1, 0.5, 1.0], [1, 2, 3]),
    "Gradient boosting": (lambda lr, d: (lambda: GradientBoostingClassifier(
        n_estimators=max(CHECK), learning_rate=lr, max_depth=d,
        random_state=SEED)), [0.05, 0.1, 0.3], [2, 3, 4]),
}
for fam, (mk, lrs, depths) in families.items():
    for lr in lrs:
        for d in depths:
            t1 = time.time()
            res = staged_cv(mk(lr, d))
            for k, (m, s) in res.items():
                boost_rows.append({"family": fam, "learning_rate": lr, "depth": d,
                                   "n_estimators": k, "cv_ap": m, "cv_ap_sd": s})
            print(fam, lr, d, f"{time.time() - t1:.0f}s",
                  max(res.items(), key=lambda kv: kv[1][0]), flush=True)
boost = pd.DataFrame(boost_rows)
boost.to_csv(TABLES / "q4_grid_boosting.csv", index=False)
best_boost = {}
for fam in families:
    b = boost[boost.family == fam].sort_values("cv_ap", ascending=False).iloc[0]
    best_boost[fam] = {"learning_rate": float(b.learning_rate), "depth": int(b.depth),
                       "n_estimators": int(b.n_estimators), "cv_ap": float(b.cv_ap),
                       "cv_ap_sd": float(b.cv_ap_sd)}
S["boost_best"] = best_boost
TIMES["d_boost_cv"] = time.time() - t

# ============================================================================
# Final candidates (all refit on the full training partition)
# ============================================================================
models = {
    "Decision tree": Pipeline([("pre", dense_tree_pre()), ("clf", DecisionTreeClassifier(
        random_state=SEED, **S["dt_best"]["params"]))]),
    "Random forest": clone(best_rf),
    "AdaBoost": Pipeline([("pre", dense_tree_pre()), ("clf", AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=best_boost["AdaBoost"]["depth"]),
        n_estimators=best_boost["AdaBoost"]["n_estimators"],
        learning_rate=best_boost["AdaBoost"]["learning_rate"], random_state=SEED))]),
    "Gradient boosting": Pipeline([("pre", dense_tree_pre()), ("clf", GradientBoostingClassifier(
        n_estimators=best_boost["Gradient boosting"]["n_estimators"],
        learning_rate=best_boost["Gradient boosting"]["learning_rate"],
        max_depth=best_boost["Gradient boosting"]["depth"], random_state=SEED))]),
}
# references from Q2: the finalised Categorical NB, and the LR variant found
# in the Q2 error analysis (capital amounts as categories + splines)
nbp = Q2["best_Categorical NB"]["params"]
models["Categorical NB (Q2 final)"] = Pipeline([
    ("pre", NBRepresentation(n_bins=nbp["pre__n_bins"], strategy=nbp["pre__strategy"],
                             capital=nbp["pre__capital"],
                             cap_min_frequency=nbp["pre__cap_min_frequency"])),
    ("clf", CategoricalNB(alpha=nbp["clf__alpha"]))])


def lr_cap_spline_pre():
    spl = ["age", "hours-per-week", "education-num"]
    return ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]),
         [c for c in NUMERIC if c not in spl]),
        ("spl", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("spline", SplineTransformer(n_knots=5, degree=3)),
                          ("scale", StandardScaler())]), spl),
        ("capcat", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                 min_frequency=5), CAPITAL),
        ("cat", _categorical_branch(), CATEGORICAL)])


models["LR + capital cat. + splines (Q2e)"] = Pipeline([
    ("pre", lr_cap_spline_pre()),
    ("clf", LogisticRegression(C=Q2["best_Logistic regression"]["params"]["clf__C"],
                               max_iter=5000))])

# ---- CV (same splitter) for every final candidate, OOF threshold, then val
t = time.time()
cvsum, thr, fitted, timing = {}, {}, {}, {}
for name, est in models.items():
    r = cross_validate(clone(est), X_tr, y_tr, cv=CV, scoring=SCORING,
                       n_jobs=1 if name in ("Random forest",) else 2)
    cvsum[name] = {"cv_ap": float(r["test_ap"].mean()), "cv_ap_sd": float(r["test_ap"].std()),
                   "cv_roc_auc": float(r["test_roc_auc"].mean())}
    oof = cross_val_predict(clone(est), X_tr, y_tr, cv=CV, method="predict_proba",
                            n_jobs=1 if name in ("Random forest",) else 2)[:, 1]
    f1s = [f1_score(y_tr, (oof >= th).astype(int), average="macro") for th in THRESHOLDS]
    thr[name] = float(THRESHOLDS[int(np.argmax(f1s))])
    t1 = time.perf_counter()
    fitted[name] = clone(est).fit(X_tr, y_tr)
    fit_s = time.perf_counter() - t1
    pred_s = []
    for _ in range(3):
        t1 = time.perf_counter()
        fitted[name].predict_proba(X_va)
        pred_s.append(time.perf_counter() - t1)
    timing[name] = {"fit_s": fit_s, "predict_ms_per_1000": 1000 * min(pred_s) / len(y_va) * 1000}
    print(name, cvsum[name], thr[name], timing[name], flush=True)
S["cv_final"], S["thr"], S["timing"] = cvsum, thr, timing
TIMES["final_cv"] = time.time() - t

proba = {n: fitted[n].predict_proba(X_va)[:, 1] for n in models}
VAL = {}
for n in models:
    yhat = (proba[n] >= thr[n]).astype(int)
    VAL[n] = {"pr_auc": float(average_precision_score(y_va, proba[n])),
              "roc_auc": float(roc_auc_score(y_va, proba[n])),
              "f1_macro": float(f1_score(y_va, yhat, average="macro")),
              "accuracy": float(accuracy_score(y_va, yhat)),
              "recall_pos": float(yhat[y_va == 1].mean()),
              "f1_macro_05": float(f1_score(y_va, (proba[n] >= 0.5).astype(int), average="macro")),
              "accuracy_05": float(accuracy_score(y_va, (proba[n] >= 0.5).astype(int)))}
S["val"] = VAL
# paired bootstrap of the best tree ensemble vs others (validation)
TREE_MODELS = ["Decision tree", "Random forest", "AdaBoost", "Gradient boosting"]
BEST_TREE = max(TREE_MODELS, key=lambda n: cvsum[n]["cv_ap"])
S["best_tree_model_by_cv"] = BEST_TREE
rng = np.random.default_rng(SEED)
idx = [rng.integers(0, len(y_va), len(y_va)) for _ in range(1000)]
pdiff = {}
for n in models:
    if n == BEST_TREE:
        continue
    d_ap = [average_precision_score(y_va[i], proba[BEST_TREE][i])
            - average_precision_score(y_va[i], proba[n][i]) for i in idx]
    d_f1 = [f1_score(y_va[i], (proba[BEST_TREE][i] >= thr[BEST_TREE]).astype(int), average="macro")
            - f1_score(y_va[i], (proba[n][i] >= thr[n]).astype(int), average="macro") for i in idx]
    pdiff[n] = {"pr_auc": [float(np.mean(d_ap)), float(np.percentile(d_ap, 2.5)),
                           float(np.percentile(d_ap, 97.5))],
                "f1_macro": [float(np.mean(d_f1)), float(np.percentile(d_f1, 2.5)),
                             float(np.percentile(d_f1, 97.5))]}
S["paired_diff_vs_best_tree"] = pdiff


def fmt_params(n):
    if n == "Decision tree":
        p = S["dt_best"]["params"]
        return (f"{p['criterion']}, depth={p['max_depth']}, leaf={p['min_samples_leaf']}, "
                f"ccp={p['ccp_alpha']:g}")
    if n == "Random forest":
        p = S["rf_best"]["params"]
        return (f"200 trees, depth={p['max_depth']}, max_feat.={p['max_features']}, "
                f"leaf={p['min_samples_leaf']}")
    if n in best_boost:
        b = best_boost[n]
        return f"{b['n_estimators']} trees, lr={b['learning_rate']:g}, depth={b['depth']}"
    return "as selected in Q2"


rows = []
for n in models:
    v, c, tm = VAL[n], cvsum[n], timing[n]
    rows.append({"Model": n, "Configuration": fmt_params(n),
                 "CV PR-AUC": f"{c['cv_ap']:.4f} $\\pm$ {c['cv_ap_sd']:.4f}",
                 "$t^*$": f"{thr[n]:.2f}",
                 "PR-AUC": f"{v['pr_auc']:.4f}", "ROC-AUC": f"{v['roc_auc']:.4f}",
                 "Macro-F1": f"{v['f1_macro']:.4f}", "Acc.": f"{v['accuracy']:.4f}",
                 "Fit (s)": f"{tm['fit_s']:.1f}",
                 "ms/1k": f"{tm['predict_ms_per_1000']:.1f}"})
save_tex(pd.DataFrame(rows), "q4_compare",
         r">{\raggedright\arraybackslash}p{2.2cm}>{\raggedright\arraybackslash}p{2.9cm}ccccccrr",
         ["Model", "Configuration"])

# ============================================================================
# (c) Random forest behaviour on train vs validation (fixed design)
# ============================================================================
t = time.time()
pre_f = dense_tree_pre().fit(X_tr)
Ztr, Zva = pre_f.transform(X_tr), pre_f.transform(X_va)
rbp = S["rf_best"]["params"]


def ap(m, Z, y):
    return float(average_precision_score(y, m.predict_proba(Z)[:, 1]))


# number of trees (warm start)
growth = []
rf = RandomForestClassifier(n_estimators=1, warm_start=True, oob_score=False,
                            random_state=SEED, n_jobs=2, max_depth=rbp["max_depth"],
                            max_features=rbp["max_features"],
                            min_samples_leaf=rbp["min_samples_leaf"])
for n in [1, 2, 5, 10, 20, 50, 100, 200, 300, 500]:
    rf.set_params(n_estimators=n).fit(Ztr, y_tr)
    growth.append({"n": n, "train": ap(rf, Ztr, y_tr), "val": ap(rf, Zva, y_va)})
S["rf_growth"] = growth
# depth
depth_rows = []
for d_ in [2, 4, 6, 8, 12, 16, 20, None]:
    m = RandomForestClassifier(200, max_depth=d_, max_features=rbp["max_features"],
                               min_samples_leaf=1, random_state=SEED, n_jobs=2).fit(Ztr, y_tr)
    depth_rows.append({"depth": 30 if d_ is None else d_, "train": ap(m, Ztr, y_tr),
                       "val": ap(m, Zva, y_va)})
S["rf_depth"] = depth_rows
# max_features: ensemble AP, mean single-tree AP, mean pairwise tree correlation
mf_rows = []
p_feat = Ztr.shape[1]
for mf in [1, 3, "sqrt", 0.33, 0.5, 1.0]:
    m = RandomForestClassifier(200, max_depth=rbp["max_depth"], max_features=mf,
                               min_samples_leaf=rbp["min_samples_leaf"],
                               random_state=SEED, n_jobs=2).fit(Ztr, y_tr)
    P = np.vstack([e.predict_proba(Zva)[:, 1] for e in m.estimators_[:60]])
    C = np.corrcoef(P)
    rho = float(C[np.triu_indices_from(C, 1)].mean())
    mf_rows.append({"max_features": str(mf),
                    "k": int(max(1, round(np.sqrt(p_feat)))) if mf == "sqrt"
                    else (mf if isinstance(mf, int) else int(round(mf * p_feat))),
                    "train": ap(m, Ztr, y_tr), "val": ap(m, Zva, y_va),
                    "tree_val_ap": float(np.mean([average_precision_score(y_va, p) for p in P])),
                    "tree_corr": rho,
                    "tree_var": float(P.var(0).mean())})
# pure bagging without bootstrap: every tree identical
m = RandomForestClassifier(20, max_depth=rbp["max_depth"], max_features=1.0,
                           bootstrap=False, min_samples_leaf=rbp["min_samples_leaf"],
                           random_state=SEED, n_jobs=2).fit(Ztr, y_tr)
P = np.vstack([e.predict_proba(Zva)[:, 1] for e in m.estimators_])
S["no_bootstrap_all_features_corr"] = float(np.corrcoef(P)[np.triu_indices(len(P), 1)].mean())
S["rf_max_features"] = mf_rows
save_tex(pd.DataFrame({
    "max_features": [r["max_features"] for r in mf_rows],
    "Features per split": [r["k"] for r in mf_rows],
    "Train PR-AUC": [f"{r['train']:.4f}" for r in mf_rows],
    "Val. PR-AUC (forest)": [f"{r['val']:.4f}" for r in mf_rows],
    "Val. PR-AUC (single tree)": [f"{r['tree_val_ap']:.4f}" for r in mf_rows],
    "Tree correlation $\\bar\\rho$": [f"{r['tree_corr']:.3f}" for r in mf_rows],
    "Tree variance": [f"{r['tree_var']:.4f}" for r in mf_rows]}),
    "q4_rf_maxfeat", "lrccccc", [])

plot_rf_behaviour(growth, depth_rows, mf_rows)
TIMES["c_rf_study"] = time.time() - t

# ============================================================================
# (d) Boosting curves on train vs validation (fixed design, staged)
# ============================================================================
t = time.time()
curves = {}
for fam, (mk, lrs, depths) in families.items():
    d_ = best_boost[fam]["depth"]
    for lr in lrs:
        m = mk(lr, d_)().fit(Ztr, y_tr)
        tr_c = [average_precision_score(y_tr, p[:, 1])
                for p in m.staged_predict_proba(Ztr)]
        va_c = [average_precision_score(y_va, p[:, 1])
                for p in m.staged_predict_proba(Zva)]
        curves[f"{fam}|{lr}"] = {"train": tr_c[::5], "val": va_c[::5],
                                 "n": list(range(1, len(tr_c) + 1))[::5],
                                 "best_val_n": int(np.argmax(va_c) + 1),
                                 "final_val": float(va_c[-1]), "max_val": float(max(va_c))}
S["boost_curves"] = {k: {kk: v for kk, v in c.items() if kk not in ("train", "val", "n")}
                     for k, c in curves.items()}
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True, gridspec_kw={"wspace": 0.08})
cols3 = [PALETTE["blue"], PALETTE["orange"], PALETTE["aqua"]]
for a, (fam, (mk, lrs, depths)) in zip(ax, families.items()):
    for lr, col in zip(lrs, cols3):
        c = curves[f"{fam}|{lr}"]
        a.plot(c["n"], c["val"], color=col, lw=2, label=f"lr={lr:g} validation")
        a.plot(c["n"], c["train"], color=col, lw=1.2, ls="--", label=f"lr={lr:g} training")
    a.axhline(VAL["Random forest"]["pr_auc"], color=PALETTE["grey"], lw=1, ls=":",
              label="random forest (val.)")
    a.set_xlabel("number of estimators (boosting rounds)")
    a.set_title(f"{fam} (depth {best_boost[fam]['depth']})")
ax[0].set_ylabel("PR-AUC"); ax[1].legend(fontsize=6.3, loc="lower right", ncol=2)
ax[0].set_ylim(0.6, 0.95)
savefig(fig, "q4_boosting_curves")

fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.5), sharey=True, gridspec_kw={"wspace": 0.08})
for a, fam in zip(ax, families):
    b = boost[(boost.family == fam) & (boost.depth == best_boost[fam]["depth"])]
    for lr, col in zip(families[fam][1], cols3):
        s = b[b.learning_rate == lr]
        a.errorbar(s.n_estimators, s.cv_ap, yerr=s.cv_ap_sd, color=col, lw=2,
                   marker="o", ms=3, capsize=1.5, label=f"lr={lr:g}")
    a.set_xlabel("number of estimators"); a.set_title(f"{fam}: 5-fold CV")
ax[0].set_ylabel("CV PR-AUC"); ax[0].legend(fontsize=7)
savefig(fig, "q4_boosting_cv")
TIMES["d_boost_curves"] = time.time() - t

# ============================================================================
# (e) Feature importance: built-in (MDI, training data) vs permutation (val)
# ============================================================================
t = time.time()
RAW = FEATURES


def mdi_raw(pipe):
    pre_ = pipe.named_steps["pre"]
    nm = [n.split("__", 1)[1] for n in pre_.get_feature_names_out()]
    imp = pipe.named_steps["clf"].feature_importances_
    out = {f: 0.0 for f in RAW}
    for n_, v in zip(nm, imp):
        f = next(f for f in sorted(RAW, key=len, reverse=True)
                 if n_ == f or n_.startswith(f + "_"))
        out[f] += float(v)
    return out


imp_rows = []
IMP = {}
for n in TREE_MODELS:
    mdi = mdi_raw(fitted[n])
    pi = permutation_importance(fitted[n], X_va, y_va, scoring="average_precision",
                                n_repeats=10, random_state=SEED, n_jobs=2)
    perm = dict(zip(RAW, pi.importances_mean.tolist()))
    perm_sd = dict(zip(RAW, pi.importances_std.tolist()))
    IMP[n] = {"mdi": mdi, "perm": perm, "perm_sd": perm_sd}
S["importance"] = IMP
for f in RAW:
    row = {"Feature": f}
    for n, short in [("Random forest", "RF"), ("Gradient boosting", "GB")]:
        row[f"{short} MDI"] = f"{IMP[n]['mdi'][f]:.3f}"
        row[f"{short} perm."] = f"{IMP[n]['perm'][f]:.3f}"
    imp_rows.append(row)
imp_tab = pd.DataFrame(imp_rows)
order = sorted(RAW, key=lambda f: -IMP["Gradient boosting"]["perm"][f])
imp_tab = imp_tab.set_index("Feature").loc[order].reset_index()
save_tex(imp_tab, "q4_importance", "lrrrr", ["Feature"])
# rank agreement
from scipy.stats import spearmanr  # noqa: E402
S["rank_corr_mdi_perm"] = {n: float(spearmanr([IMP[n]["mdi"][f] for f in RAW],
                                               [IMP[n]["perm"][f] for f in RAW])[0])
                           for n in TREE_MODELS}

fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"wspace": 0.55})
for a, n in zip(ax, ["Random forest", "Gradient boosting"]):
    o = sorted(RAW, key=lambda f: IMP[n]["perm"][f])
    yv = np.arange(len(o))
    mdi_v = np.array([IMP[n]["mdi"][f] for f in o])
    per_v = np.array([IMP[n]["perm"][f] for f in o])
    a.barh(yv + 0.2, mdi_v / mdi_v.sum(), height=0.38, color=PALETTE["blue"],
           label="MDI (training), share")
    a.barh(yv - 0.2, per_v / per_v.clip(min=0).sum(), height=0.38,
           color=PALETTE["orange"], label="permutation (validation), share")
    a.set_yticks(yv, o, fontsize=7); a.set_title(n)
    a.set_xlabel("share of total importance"); a.grid(axis="y", visible=False)
ax[1].legend(fontsize=6.5, loc="lower right")
savefig(fig, "q4_importance")

# ---- misleading case 1: MDI rewards high-cardinality noise
rs = np.random.default_rng(SEED)
Xn_tr, Xn_va = X_tr.copy(), X_va.copy()
Xn_tr["noise_continuous"] = rs.normal(size=len(Xn_tr))
Xn_va["noise_continuous"] = rs.normal(size=len(Xn_va))
pre_n = ColumnTransformer(build_preprocessor("tree").transformers
                          + [("noise", "passthrough", ["noise_continuous"])],
                          sparse_threshold=0)
noise_res = {}
for lab_, kw in [("selected RF", dict(max_depth=rbp["max_depth"],
                                      max_features=rbp["max_features"],
                                      min_samples_leaf=rbp["min_samples_leaf"])),
                 ("fully grown RF", dict(max_depth=None, max_features="sqrt",
                                         min_samples_leaf=1))]:
    pn = Pipeline([("pre", clone(pre_n)), ("clf", RandomForestClassifier(
        200, random_state=SEED, n_jobs=2, **kw))]).fit(Xn_tr, y_tr)
    nm = [n_.split("__", 1)[1] for n_ in pn.named_steps["pre"].get_feature_names_out()]
    mdi = dict(zip(nm, pn.named_steps["clf"].feature_importances_))
    mdi_rank = sorted(mdi, key=lambda k: -mdi[k]).index("noise_continuous") + 1
    pi = permutation_importance(pn, Xn_va, y_va, scoring="average_precision",
                                n_repeats=10, random_state=SEED, n_jobs=2)
    raw_names = list(Xn_va.columns)
    perm = dict(zip(raw_names, pi.importances_mean))
    noise_res[lab_] = {"mdi_noise": float(mdi["noise_continuous"]),
                       "mdi_rank_of_noise_among_columns": int(mdi_rank),
                       "n_columns": len(nm),
                       "mdi_sex_Male": float(mdi.get("sex_Male", np.nan)),
                       "perm_noise": float(perm["noise_continuous"]),
                       "perm_noise_sd": float(pi.importances_std[raw_names.index("noise_continuous")])}
S["noise_demo"] = noise_res

# ---- misleading case 2: correlated features share / hide importance
gb = fitted["Gradient boosting"]
base = average_precision_score(y_va, gb.predict_proba(X_va)[:, 1])


def group_drop(cols, reps=10):
    drops = []
    for k in range(reps):
        Xp = X_va.copy()
        perm_ix = np.random.default_rng(100 + k).permutation(len(Xp))
        for c in cols:                         # same permutation for the group
            Xp[c] = X_va[c].to_numpy()[perm_ix]
        drops.append(base - average_precision_score(y_va, gb.predict_proba(Xp)[:, 1]))
    return float(np.mean(drops)), float(np.std(drops))


corr_demo = {}
for cols in [["marital-status"], ["relationship"], ["sex"],
             ["marital-status", "relationship"],
             ["marital-status", "relationship", "sex"]]:
    corr_demo[" + ".join(cols)] = group_drop(cols)
S["corr_demo"] = corr_demo
save_tex(pd.DataFrame({"Permuted together": list(corr_demo),
                       "Drop in val. PR-AUC": [f"{m:.4f} $\\pm$ {s:.4f}"
                                               for m, s in corr_demo.values()]}),
         "q4_group_perm", "lc", ["Permuted together"])
TIMES["e_importance"] = time.time() - t

S["times_s"] = {k: round(v, 1) for k, v in TIMES.items()}
S["total_time_s"] = round(time.time() - T0, 1)
(RESULTS / "q4_summary.json").write_text(json.dumps(S, indent=2, default=str))
print(json.dumps({k: S[k] for k in ["best_tree_model_by_cv", "times_s", "total_time_s"]},
                 indent=1, default=str))
