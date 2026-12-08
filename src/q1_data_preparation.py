"""Question 1 - Data preparation, leakage, and experimental design.

Run from the project root:   python src/q1_data_preparation.py
Outputs: results/splits.csv, results/tables/q1_*.{csv,tex},
         results/figures/q1_*.{pdf,png}, results/q1_summary.json,
         results/environment.txt
Runtime on a 2-core laptop-class CPU: about 2-3 minutes.
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import TargetEncoder
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (CATEGORICAL, COLUMNS, DROPPED, FEATURES, FIGURES, NUMERIC,
                    PALETTE, RESULTS, SEED, TARGET, build_preprocessor, clean,
                    environment_summary, get_xy, load_raw, make_split,
                    save_split, save_table, setup_matplotlib)

plt = setup_matplotlib()
FIGURES.mkdir(parents=True, exist_ok=True)
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
S: dict = {}          # every number quoted in the report is stored here
TIMES: dict = {}


def savefig(fig, name):
    fig.savefig(FIGURES / f"{name}.pdf")
    fig.savefig(FIGURES / f"{name}.png")
    plt.close(fig)


def pct(x, d=2):
    return f"{100 * x:.{d}f}"


# ============================================================================
# (a) Dataset description and audit (label-agnostic parts on all rows)
# ============================================================================
t = time.time()
raw = load_raw()
S["n_raw"] = len(raw)
S["n_features_raw"] = len(COLUMNS) - 1
S["dup_exact"] = int(raw.drop(columns="row_id").duplicated().sum())
S["dup_features_only"] = int(raw[COLUMNS[:-1]].duplicated().sum())
g = raw.groupby(COLUMNS[:-1], dropna=False)[TARGET].nunique()
S["conflicting_groups"] = int((g > 1).sum())

df = clean(raw)
S["n_clean"] = len(df)
X_all, y_all = get_xy(df)
S["pos_rate_all"] = float(y_all.mean())

# ---- split FIRST: everything target-dependent below uses training rows only
idx_tr, idx_va, idx_te = make_split(y_all, seed=SEED, stratify=True)
save_split(df, (idx_tr, idx_va, idx_te))
tr = df.iloc[idx_tr]
X_tr, y_tr = get_xy(tr)
X_va, y_va = get_xy(df.iloc[idx_va])
S["split_sizes"] = {"train": len(idx_tr), "val": len(idx_va),
                    "test": len(idx_te)}

# ---- class distribution (whole cleaned data set)
cls = (df[TARGET].value_counts().rename_axis("Class").reset_index(name="Count"))
cls["Share (%)"] = (100 * cls["Count"] / cls["Count"].sum()).round(2)
save_table(cls, "q1_class_distribution", colspec="lrr")

# ---- structural facts used to flag problematic predictors (label-agnostic)
S["education_1to1"] = bool(
    df.groupby("education")["education-num"].nunique().max() == 1
    and df.groupby("education-num")["education"].nunique().max() == 1)
S["husband_male_share"] = float(
    (df.loc[df.relationship == "Husband", "sex"] == "Male").mean())
S["wife_female_share"] = float(
    (df.loc[df.relationship == "Wife", "sex"] == "Female").mean())
wc_m, oc_m = df.workclass.isna(), df.occupation.isna()
S["missing_workclass"] = int(wc_m.sum())
S["missing_occupation"] = int(oc_m.sum())
S["missing_native"] = int(df["native-country"].isna().sum())
S["occ_missing_given_wc_missing"] = float(oc_m[wc_m].mean())
S["occ_missing_wc_observed"] = int((oc_m & ~wc_m).sum())
S["occ_missing_wc_observed_levels"] = (
    df.loc[oc_m & ~wc_m, "workclass"].value_counts().to_dict())
S["rows_any_missing"] = int(df[FEATURES].isna().any(axis=1).sum())
S["us_share"] = float((df["native-country"] == "United-States").mean())
nc_counts = df["native-country"].value_counts()
S["native_levels"] = int(nc_counts.size)
S["native_levels_lt10"] = int((nc_counts < 10).sum())
S["native_rarest"] = {k: int(v) for k, v in nc_counts.tail(3).items()}
S["age90"] = int((df.age == 90).sum())
S["hours99"] = int((df["hours-per-week"] == 99).sum())
S["cg99999"] = int((df["capital-gain"] == 99999).sum())
S["cg_zero_share"] = float((df["capital-gain"] == 0).mean())
S["cl_zero_share"] = float((df["capital-loss"] == 0).mean())
S["fnlwgt_unique"] = int(df.fnlwgt.nunique())

# ---- target-dependent diagnostics: TRAINING PARTITION ONLY
S["train_pos_rate_wc_missing"] = float(y_tr[tr.workclass.isna().to_numpy()].mean())
S["train_pos_rate_wc_observed"] = float(y_tr[tr.workclass.notna().to_numpy()].mean())
S["train_pos_rate_cg99999"] = float(
    y_tr[(tr["capital-gain"] == 99999).to_numpy()].mean())
uni_auc = {}
for c in ["fnlwgt", "age", "education-num", "hours-per-week",
          "capital-gain", "capital-loss"]:
    a = roc_auc_score(y_tr, tr[c])
    uni_auc[c] = float(max(a, 1 - a))     # direction-free univariate AUC
S["train_univariate_auc"] = uni_auc

# ---- audit table (one row per original column)
notes = {
    "age": ("Top-coded at 90", "Keep; impute+scale"),
    "workclass": ("'?' = missing; co-missing with occupation",
                  "Keep; 'Missing' level"),
    "fnlwgt": ("Census sampling weight, near-unique",
               "Drop (not a person attribute)"),
    "education": ("1:1 with education-num", "Drop (redundant)"),
    "education-num": ("Ordinal 1-16", "Keep; impute+scale"),
    "marital-status": ("Overlaps relationship", "Keep; one-hot"),
    "occupation": ("'?' = missing; incl. all Never-worked",
                   "Keep; 'Missing' level"),
    "relationship": ("Husband/Wife encode sex", "Keep; one-hot; flag"),
    "race": ("Sensitive attribute; skewed", "Keep; one-hot; flag"),
    "sex": ("Sensitive attribute", "Keep; one-hot; flag"),
    "capital-gain": ("Zero-inflated; 99999 sentinel",
                     "Keep; scale (log1p rejected)"),
    "capital-loss": ("Zero-inflated", "Keep; scale (log1p rejected)"),
    "hours-per-week": ("Spike at 99 (cap)", "Keep; impute+scale"),
    "native-country": ("41 levels; 89.8% United-States", "Keep; pool rare (<10)"),
    "income": ("Target, imbalanced", "Binary label (>50K = 1)"),
}
rows = []
for c in COLUMNS:
    s = df[c]
    kind = ("numeric" if pd.api.types.is_numeric_dtype(s) else "categorical")
    miss = int(s.isna().sum())
    rows.append({"Column": c, "Type": kind, "Unique": int(s.nunique()),
                 "Missing": f"{miss} ({pct(miss / len(df))}%)",
                 "Issue": notes[c][0], "Decision": notes[c][1]})
audit = pd.DataFrame(rows)
save_table(audit, "q1_audit", colspec="lllrll")

num_rows = []
for c in NUMERIC + ["fnlwgt"]:
    s = df[c]
    num_rows.append({"Feature": c, "Min": s.min(), "Median": s.median(),
                     "Mean": round(s.mean(), 1), "Max": s.max(),
                     "Zeros (%)": pct((s == 0).mean(), 1)})
save_table(pd.DataFrame(num_rows), "q1_numeric_summary", colspec="lrrrrr")

# ---- Figure: class balance + missingness
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.3),
                       gridspec_kw={"width_ratios": [1, 1.4], "wspace": 0.55})
ax[0].bar(cls["Class"], cls["Count"], color=PALETTE["blue"], width=0.55)
for i, (n, p) in enumerate(zip(cls["Count"], cls["Share (%)"])):
    ax[0].text(i, n, f"{n:,}\n({p:.1f}%)", ha="center", va="bottom",
               fontsize=8, color=PALETTE["text"])
ax[0].set_ylim(0, cls["Count"].max() * 1.3)
ax[0].set_title("Class distribution (cleaned data)")
ax[0].set_ylabel("Rows")
miss = df[FEATURES].isna().sum()
miss = miss[miss > 0].sort_values()
ax[1].barh(miss.index, miss.values, color=PALETTE["blue"], height=0.5)
for i, v in enumerate(miss.values):
    ax[1].text(v, i, f" {v:,} ({pct(v / len(df), 1)}%)", va="center",
               fontsize=8, color=PALETTE["text"])
ax[1].set_xlim(0, miss.max() * 1.45)
ax[1].set_title("Missing values per feature")
ax[1].set_xlabel("Rows with '?'")
ax[1].grid(axis="y", visible=False)
ax[0].grid(axis="x", visible=False)
savefig(fig, "q1_class_missing")

# ---- Figure: anomalous numeric distributions (small multiples)
fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.2),
                       gridspec_kw={"wspace": 0.45})
ax[0].hist(df.age, bins=range(17, 92), color=PALETTE["blue"])
ax[0].set_title("age"); ax[0].set_xlabel("years")
ax[0].annotate(f"90: {S['age90']} rows", xy=(90.5, S["age90"]),
               xytext=(66, 700), fontsize=7.5, color=PALETTE["text"],
               arrowprops=dict(arrowstyle="-", color=PALETTE["text2"], lw=0.7))
ax[1].hist(df["hours-per-week"], bins=range(1, 101), color=PALETTE["blue"])
ax[1].set_title("hours-per-week (log y)"); ax[1].set_xlabel("hours")
ax[1].set_yscale("log")
cg = df.loc[df["capital-gain"] > 0, "capital-gain"]
ax[2].hist(np.log10(cg), bins=50, color=PALETTE["blue"])
ax[2].set_title("capital-gain, non-zero rows")
ax[2].set_xlabel("log10(capital-gain)")
ax[2].text(5.0, S["cg99999"] + 12, f"99999:\n{S['cg99999']} rows",
           ha="center", va="bottom", fontsize=7.5, color=PALETTE["text"])
ax[2].set_xlim(1.9, 5.45)
for a in ax:
    a.set_ylabel("rows")
    a.grid(axis="x", visible=False)
savefig(fig, "q1_numeric_anomalies")
TIMES["a_audit"] = time.time() - t

# ============================================================================
# (b) Stratified vs. ordinary random partitioning
# ============================================================================
t = time.time()
p_all = y_all.mean()


def deviations(y, parts):
    return [y[ix].mean() - y.mean() for ix in parts]


rows = []
for method, strat in [("Stratified", True), ("Random", False)]:
    parts = make_split(y_all, seed=SEED, stratify=strat)
    for name, ix in zip(["train", "val", "test"], parts):
        rows.append({"Method": method, "Partition": name, "n": len(ix),
                     "n (>50K)": int(y_all[ix].sum()),
                     ">50K (%)": pct(y_all[ix].mean()),
                     "Deviation (pp)": f"{100 * (y_all[ix].mean() - p_all):+.3f}"})
save_table(pd.DataFrame(rows), "q1_split_fixed", colspec="llrrrr")

# repeated over many seeds: full data and a deliberately small sample (n=300)
N_SEEDS = 500
rng = np.random.default_rng(SEED)
dev = {}
for label, n_sub in [("full", None), ("n300", 300)]:
    for method, strat in [("Stratified", True), ("Random", False)]:
        out = []
        for s in range(N_SEEDS):
            if n_sub is None:
                yy = y_all
            else:  # a fresh random sub-sample per seed, same for both methods
                sub = np.random.default_rng(10_000 + s).choice(
                    len(y_all), n_sub, replace=False)
                yy = y_all[sub]
            parts = make_split(yy, seed=s, stratify=strat)
            out.append(100 * max(abs(d) for d in deviations(yy, parts)))
        dev[(label, method)] = np.array(out)
rows = []
for (label, method), v in dev.items():
    rows.append({"Data": "full (n=%d)" % len(y_all) if label == "full"
                 else "subsample (n=300)", "Method": method,
                 "Mean max |dev| (pp)": f"{v.mean():.3f}",
                 "95th pct (pp)": f"{np.percentile(v, 95):.3f}",
                 "Worst (pp)": f"{v.max():.3f}"})
save_table(pd.DataFrame(rows), "q1_split_repeated", colspec="llrrr")
S["split_repeated"] = {f"{k[0]}_{k[1]}": {"mean": float(v.mean()),
                       "p95": float(np.percentile(v, 95)),
                       "max": float(v.max())} for k, v in dev.items()}

# failure mode of target-only stratification: rare feature levels
unseen = {"Stratified": [], "Random": []}
for method, strat in [("Stratified", True), ("Random", False)]:
    for s in range(N_SEEDS):
        a, b, c = make_split(y_all, seed=s, stratify=strat)
        seen = set(df["native-country"].iloc[a].dropna())
        held = set(df["native-country"].iloc[np.r_[b, c]].dropna())
        unseen[method].append(len(held - seen))
S["unseen_native_levels"] = {m: {"mean": float(np.mean(v)),
                                 "share_seeds_with_any": float(np.mean(np.array(v) > 0))}
                             for m, v in unseen.items()}
seen_fixed = set(df["native-country"].iloc[idx_tr].dropna())
S["unseen_native_fixed_split"] = sorted(
    set(df["native-country"].iloc[np.r_[idx_va, idx_te]].dropna()) - seen_fixed)

# stratification itself can fail: a class with a single member
try:
    make_split(np.r_[np.zeros(99, int), 1], seed=0, stratify=True)
    S["strat_error_single_member"] = "no error"
except ValueError as e:
    S["strat_error_single_member"] = str(e).split(".")[0]

fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.4), sharey=True)
for a, label, title in [(ax[0], "full", f"Full data (n={len(y_all):,})"),
                        (ax[1], "n300", "Small subsample (n=300)")]:
    for method, col in [("Stratified", PALETTE["blue"]),
                        ("Random", PALETTE["orange"])]:
        v = np.sort(dev[(label, method)])
        a.plot(v, np.arange(1, len(v) + 1) / len(v), color=col, lw=2,
               label=method)
    a.set_title(title)
    a.set_xlabel("max |class-share deviation| over partitions (pp)")
ax[0].set_ylabel(f"cumulative share of {N_SEEDS} seeds")
ax[0].legend(loc="lower right")
savefig(fig, "q1_split_deviation_ecdf")
TIMES["b_split"] = time.time() - t

# ============================================================================
# (c) Leakage-safe preprocessing; which transforms matter per model family
# ============================================================================
t = time.time()
pre = build_preprocessor("scaled").fit(X_tr)          # TRAIN ONLY
S["n_features_scaled"] = int(pre.transform(X_tr.iloc[:1]).shape[1])
S["n_features_tree"] = int(build_preprocessor("tree").fit(X_tr)
                           .transform(X_tr.iloc[:1]).shape[1])
enc = pre.named_transformers_["cat"].named_steps["onehot"]
S["infrequent_native"] = [str(x) for x in
                          enc.infrequent_categories_[CATEGORICAL.index("native-country")]
                          ] if enc.infrequent_categories_[
                              CATEGORICAL.index("native-country")] is not None else []
S["train_medians"] = {c: float(v) for c, v in zip(
    NUMERIC, pre.named_transformers_["num"].named_steps["impute"].statistics_)}

# unseen-category / missing-value robustness check on a validation row
probe = X_va.iloc[[0]].copy()
probe["native-country"] = "Atlantis"      # never seen in training
probe["workclass"] = np.nan
probe["age"] = np.nan
z = pre.transform(probe)
names = pre.get_feature_names_out()
nz = [n for n, v in zip(names, np.asarray(z.todense()).ravel() if hasattr(z, "todense")
      else z.ravel()) if v != 0 and n.startswith("cat__")]
S["probe_active_cat_columns"] = nz

# which transformations matter for which family (5-fold CV on TRAIN only)
# Three numeric treatments, so that scaling and log1p are isolated:
#   raw     : median impute only (raw units)
#   std     : median impute + standardise
#   log+std : median impute + log1p(capital-*) + standardise  (= "scaled")


def pre_variant(v):
    return build_preprocessor({"raw": "tree", "std": "scaled",
                               "log+std": "scaled_log"}[v])


warnings.filterwarnings("ignore", category=ConvergenceWarning)
models = [
    ("Logistic regression", lambda: LogisticRegression(max_iter=2000)),
    ("k-NN (k=25)", lambda: KNeighborsClassifier(25)),
    ("Decision tree (depth 8)",
     lambda: DecisionTreeClassifier(max_depth=8, random_state=SEED)),
]
desc = {"raw": "impute, raw units", "std": "impute + standardise",
        "log+std": "impute + log1p(capital) + standardise"}
rows = []
for name, mk in models:
    for v in ["raw", "std", "log+std"]:
        pipe = Pipeline([("pre", pre_variant(v)), ("clf", mk())])
        t1 = time.time()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", ConvergenceWarning)
            sc = cross_val_score(pipe, X_tr, y_tr, cv=CV, scoring="roc_auc")
            conv = sum(issubclass(x.category, ConvergenceWarning) for x in w)
        rows.append({"Model family": name, "Numeric treatment": desc[v],
                     "CV ROC-AUC": f"{sc.mean():.4f} $\\pm$ {sc.std():.4f}",
                     "Time (s)": f"{time.time() - t1:.1f}"})
        S[f"family_{name}_{v}"] = {"mean": float(sc.mean()),
                                   "sd": float(sc.std()),
                                   "time_s": time.time() - t1,
                                   "convergence_warnings": int(conv)}
fam = pd.DataFrame(rows)
fam.to_csv(RESULTS / "tables" / "q1_family_preprocessing.csv", index=False)
from common import to_latex_table, latex_escape  # noqa: E402
fam_tex = fam.copy()
fam_tex["Model family"] = fam_tex["Model family"].map(latex_escape)
fam_tex["Numeric treatment"] = fam_tex["Numeric treatment"].map(latex_escape)
to_latex_table(fam_tex, RESULTS / "tables" / "q1_family_preprocessing.tex",
               colspec="llcr", escape=False)
TIMES["c_pipeline"] = time.time() - t

# ============================================================================
# (d) Controlled leakage demonstration  (INVALID procedures labelled as such)
# ============================================================================
t = time.time()
LEAK = []


def record(scenario, procedure, cv_scores, val_scores):
    cv_scores, val_scores = np.atleast_1d(cv_scores), np.atleast_1d(val_scores)
    LEAK.append({"scenario": scenario, "procedure": procedure,
                 "cv_mean": float(np.mean(cv_scores)),
                 "cv_sd": float(np.std(cv_scores)),
                 "val_mean": float(np.mean(val_scores)),
                 "val_sd": float(np.std(val_scores))})


def lr():
    return LogisticRegression(max_iter=2000)


# --- L1: scaling / imputation / encoding fitted on ALL rows (train+val+test)
valid = Pipeline([("pre", build_preprocessor("scaled")), ("clf", lr())])
cv_v = cross_val_score(valid, X_tr, y_tr, cv=CV, scoring="roc_auc")
val_v = roc_auc_score(y_va, valid.fit(X_tr, y_tr).predict_proba(X_va)[:, 1])
record("L1 preprocessing on all rows", "valid", cv_v, val_v)

pre_all = build_preprocessor("scaled").fit(X_all)        # INVALID: all rows
Ztr, Zva = pre_all.transform(X_tr), pre_all.transform(X_va)
cv_l = cross_val_score(lr(), Ztr, y_tr, cv=CV, scoring="roc_auc")
val_l = roc_auc_score(y_va, lr().fit(Ztr, y_tr).predict_proba(Zva)[:, 1])
record("L1 preprocessing on all rows", "INVALID", cv_l, val_l)

# --- L2: supervised feature selection on all rows before CV
#     Small-n / high-p setting (n=400 training rows, 2000 noise features):
#     this is where selection leakage is most damaging in practice.
N_SUB, N_NOISE, K, REPS = 400, 2000, 20, 20
for variant in ["noise only", "real + noise"]:
    cvv, cvl, vav, val_ = [], [], [], []
    for r in range(REPS):
        rs = np.random.default_rng(1000 + r)
        sub = rs.choice(len(y_tr), N_SUB, replace=False)
        Xs, ys = X_tr.iloc[sub].reset_index(drop=True), y_tr[sub]
        Ns = pd.DataFrame(rs.normal(size=(N_SUB, N_NOISE)),
                          columns=[f"noise{i}" for i in range(N_NOISE)])
        Nv = pd.DataFrame(rs.normal(size=(len(y_va), N_NOISE)),
                          columns=Ns.columns)
        if variant == "noise only":
            A, B = Ns, Nv
            pre_l2 = "passthrough"
        else:
            A = pd.concat([Xs, Ns], axis=1)
            B = pd.concat([X_va.reset_index(drop=True), Nv], axis=1)
            pre_l2 = ColumnTransformer(
                build_preprocessor("scaled").transformers
                + [("noise", "passthrough", list(Ns.columns))])
        cv_r = StratifiedKFold(5, shuffle=True, random_state=r)
        # VALID: preprocessing + selection inside each training fold
        pv = Pipeline([("pre", pre_l2),
                       ("sel", SelectKBest(f_classif, k=K)), ("clf", lr())])
        cvv.append(cross_val_score(pv, A, ys, cv=cv_r, scoring="roc_auc").mean())
        vav.append(roc_auc_score(y_va, pv.fit(A, ys).predict_proba(B)[:, 1]))
        # INVALID: preprocessing + selection fitted on all n rows, then CV
        pl = Pipeline([("pre", pre_l2 if pre_l2 == "passthrough"
                        else ColumnTransformer(pre_l2.transformers)),
                       ("sel", SelectKBest(f_classif, k=K))]).fit(A, ys)
        As = pl.transform(A)
        cvl.append(cross_val_score(lr(), As, ys, cv=cv_r,
                                   scoring="roc_auc").mean())
        val_.append(roc_auc_score(
            y_va, lr().fit(As, ys).predict_proba(pl.transform(B))[:, 1]))
    record(f"L2 feature selection ({variant})", "valid", cvv, vav)
    record(f"L2 feature selection ({variant})", "INVALID", cvl, val_)

# --- L3: target-derived feature: target encoding of a high-cardinality key
#     computed on all training rows BEFORE cross-validation.
def make_key(X):
    return (X["occupation"].fillna("Missing") + "|" + X["age"].astype(str)
            + "|" + X["hours-per-week"].astype(str) + "|"
            + X["education-num"].astype(str))


Xk_tr, Xk_va = X_tr.copy(), X_va.copy()
Xk_tr["key"], Xk_va["key"] = make_key(X_tr), make_key(X_va)
S["key_levels_train"] = int(Xk_tr["key"].nunique())
S["key_singleton_share_train"] = float(
    (Xk_tr["key"].map(Xk_tr["key"].value_counts()) == 1).mean())

# VALID: sklearn TargetEncoder inside the pipeline (fit on training folds
# only, with internal cross-fitting so a row never sees its own label)
pre_te = ColumnTransformer(build_preprocessor("scaled").transformers + [
    ("te", TargetEncoder(target_type="binary", random_state=SEED), ["key"])])
pv = Pipeline([("pre", pre_te), ("clf", lr())])
cv_v = cross_val_score(pv, Xk_tr, y_tr, cv=CV, scoring="roc_auc")
val_v = roc_auc_score(y_va, pv.fit(Xk_tr, y_tr).predict_proba(Xk_va)[:, 1])
record("L3 target encoding of high-card. key", "valid", cv_v, val_v)

# INVALID: plain group mean of y over ALL training rows (row sees own label)
prior = y_tr.mean()
grp = pd.DataFrame({"k": Xk_tr["key"], "y": y_tr}).groupby("k")["y"]
stats = pd.DataFrame({"s": grp.sum(), "n": grp.count()})
te_tr = ((Xk_tr["key"].map(stats["s"]) + prior)
         / (Xk_tr["key"].map(stats["n"]) + 1)).to_numpy()
te_va = ((Xk_va["key"].map(stats["s"]).fillna(0) + prior)
         / (Xk_va["key"].map(stats["n"]).fillna(0) + 1)).to_numpy()
Xl_tr, Xl_va = X_tr.copy(), X_va.copy()
Xl_tr["key_te"], Xl_va["key_te"] = te_tr, te_va
pre_l3 = ColumnTransformer(build_preprocessor("scaled").transformers
                           + [("te", "passthrough", ["key_te"])])
pl = Pipeline([("pre", pre_l3), ("clf", lr())])
cv_l = cross_val_score(pl, Xl_tr, y_tr, cv=CV, scoring="roc_auc")
val_l = roc_auc_score(y_va, pl.fit(Xl_tr, y_tr).predict_proba(Xl_va)[:, 1])
record("L3 target encoding of high-card. key", "INVALID", cv_l, val_l)
S["l3_te_coef"] = float(pl.named_steps["clf"].coef_.ravel()[-1])

leak = pd.DataFrame(LEAK)
leak["optimism"] = leak.cv_mean - leak.val_mean
leak.to_csv(RESULTS / "tables" / "q1_leakage_raw.csv", index=False)
S["leakage"] = LEAK
tab = pd.DataFrame({
    "Scenario": leak.scenario,
    "Procedure": leak.procedure.map(lambda p: r"\textbf{INVALID}"
                                    if p == "INVALID" else "valid"),
    "CV ROC-AUC": [f"{m:.4f} $\\pm$ {s:.4f}" for m, s in
                   zip(leak.cv_mean, leak.cv_sd)],
    "Validation ROC-AUC": [f"{m:.4f}" + (f" $\\pm$ {s:.4f}" if s > 0 else "")
                           for m, s in zip(leak.val_mean, leak.val_sd)],
    "CV $-$ Val.": [f"{o:+.4f}" for o in leak.optimism],
})
tab["Scenario"] = tab["Scenario"].map(latex_escape)
to_latex_table(tab, RESULTS / "tables" / "q1_leakage.tex", colspec="llccr",
               escape=False)

# Figure: dumbbell - CV estimate (filled) vs validation (hollow)
fig, ax = plt.subplots(figsize=(7.0, 3.0))
labels = []
for i, r in leak.iloc[::-1].reset_index(drop=True).iterrows():
    col = PALETTE["orange"] if r.procedure == "INVALID" else PALETTE["blue"]
    ax.plot([r.val_mean, r.cv_mean], [i, i], color=col, lw=2, zorder=1)
    ax.scatter(r.cv_mean, i, s=46, color=col, zorder=2,
               edgecolor="white", linewidth=1.5)
    ax.scatter(r.val_mean, i, s=46, facecolor="white", edgecolor=col,
               linewidth=2, zorder=2)
    labels.append(f"{r.scenario.split(' ', 1)[0]} {r.scenario.split(' ', 1)[1]}"
                  f" - {r.procedure}")
ax.set_yticks(range(len(labels)), labels, fontsize=7.5)
ax.set_xlabel("ROC-AUC")
ax.axvline(0.5, color=PALETTE["grey"], lw=0.8, ls=":")
ax.grid(axis="y", visible=False)
from matplotlib.lines import Line2D  # noqa: E402
ax.legend(handles=[
    Line2D([], [], color=PALETTE["blue"], lw=2, label="valid procedure"),
    Line2D([], [], color=PALETTE["orange"], lw=2, label="INVALID procedure"),
    Line2D([], [], marker="o", ls="", color=PALETTE["text2"],
           label="5-fold CV estimate"),
    Line2D([], [], marker="o", ls="", markerfacecolor="white",
           color=PALETTE["text2"], label="held-out validation")],
    loc="lower left", fontsize=7.5, ncol=2, bbox_to_anchor=(0, 1.0))
savefig(fig, "q1_leakage")
# ---- How much does a single ~7k-row held-out score vary? (development data
#      only: train + val pooled, repeated 6-fold CV; the test set is untouched)
from sklearn.model_selection import RepeatedStratifiedKFold  # noqa: E402
X_dev = pd.concat([X_tr, X_va]); y_dev = np.r_[y_tr, y_va]
sc = cross_val_score(Pipeline([("pre", build_preprocessor("scaled")),
                               ("clf", lr())]), X_dev, y_dev,
                     cv=RepeatedStratifiedKFold(n_splits=6, n_repeats=10,
                                                random_state=SEED),
                     scoring="roc_auc")
S["fold_auc_variability"] = {"mean": float(sc.mean()), "sd": float(sc.std()),
                             "min": float(sc.min()), "max": float(sc.max()),
                             "p2.5": float(np.percentile(sc, 2.5)),
                             "p97.5": float(np.percentile(sc, 97.5)),
                             "fold_size": int(len(y_dev) / 6)}
TIMES["d_leakage"] = time.time() - t

# ============================================================================
# Save everything
# ============================================================================
S["times_s"] = {k: round(v, 1) for k, v in TIMES.items()}
S["dropped"] = DROPPED
(RESULTS / "q1_summary.json").write_text(json.dumps(S, indent=2, default=str))
(RESULTS / "environment.txt").write_text(environment_summary() + "\n")
print(json.dumps(S, indent=2, default=str))
