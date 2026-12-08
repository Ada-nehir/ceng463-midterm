"""Question 3 - Numerical regression, regularisation and generalisation.

Dataset: Ames Housing (De Cock, 2011), 2,930 residential sales, target
SalePrice in US dollars. Independent of the Adult data used in Q1/Q2/Q4/Q5,
so this script owns its own split and its own single, final test evaluation.

Run from the project root:   python src/q3_regression.py
Runtime on a 2-core CPU: about 5 minutes.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
import urllib.request
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (GridSearchCV, KFold, cross_validate,
                                     learning_curve, train_test_split,
                                     validation_curve)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (FIGURES, PALETTE, RESULTS, SEED, TABLES, latex_escape,
                    setup_matplotlib, to_latex_table)

warnings.filterwarnings("ignore", category=ConvergenceWarning)
plt = setup_matplotlib()
T0 = time.time()
S: dict = {}
TIMES: dict = {}

ROOT = Path(__file__).resolve().parents[1]
AMES_PATH = ROOT / "data" / "ames.csv"
AMES_URL = ("https://raw.githubusercontent.com/wblakecannon/ames/master/"
            "data/housing.csv")
AMES_SHA256 = "1cf821e5ab53ce9ac177cb663872c2d2b8c5b385f85eed495ce62a213bd34f86"
SPLIT_PATH = RESULTS / "splits_ames.csv"
TARGET = "SalePrice"
ID_COLS = ["Unnamed: 0", "Order", "PID"]
QUALITY = ["Exter Qual", "Exter Cond", "Bsmt Qual", "Bsmt Cond", "Heating QC",
           "Kitchen Qual", "Fireplace Qu", "Garage Qual", "Garage Cond",
           "Pool QC"]
QMAP = {"Ex": 5, "Gd": 4, "TA": 3, "Fa": 2, "Po": 1}
CV = KFold(n_splits=5, shuffle=True, random_state=SEED)
RMSE = "neg_root_mean_squared_error"


def usd(x):
    return f"\\${x:,.0f}"


def savefig(fig, name):
    fig.savefig(FIGURES / f"{name}.pdf")
    fig.savefig(FIGURES / f"{name}.png")
    plt.close(fig)


def save_tex(df, name, colspec, escape_cols=()):
    df.to_csv(TABLES / f"{name}.csv", index=False)
    d = df.copy()
    for c in escape_cols:
        d[c] = d[c].map(latex_escape)
    d.columns = [latex_escape(c) if "$" not in c else c for c in d.columns]
    to_latex_table(d, TABLES / f"{name}.tex", colspec=colspec, escape=False)


# ============================================================================
# (a) Load, audit, deterministic cleaning, split
# ============================================================================
t = time.time()
if not AMES_PATH.exists():
    urllib.request.urlretrieve(AMES_URL, AMES_PATH)
if hashlib.sha256(AMES_PATH.read_bytes()).hexdigest() != AMES_SHA256:
    raise RuntimeError("ames.csv checksum mismatch")
raw = pd.read_csv(AMES_PATH)
S["n_rows"], S["n_cols_raw"] = raw.shape
S["pid_unique"] = bool(raw.PID.is_unique)
S["dup_rows"] = int(raw.drop(columns=ID_COLS).duplicated().sum())

df = raw.copy()
# Deterministic, row-wise fixes (no statistics -> safe before the split)
bad_gyb = df["Garage Yr Blt"] > df["Yr Sold"] + 1          # e.g. 2207
S["garage_year_errors"] = df.loc[bad_gyb, ["PID", "Garage Yr Blt", "Year Built",
                                           "Yr Sold"]].to_dict(orient="records")
df.loc[bad_gyb, "Garage Yr Blt"] = np.nan
for c in QUALITY:                                          # ordinal scales
    df[c] = df[c].map(QMAP).fillna(0)                      # NaN = feature absent
df["MS SubClass"] = df["MS SubClass"].astype(str)          # a code, not a number
y_all = df[TARGET].to_numpy(dtype=float)
X_all = df.drop(columns=ID_COLS + [TARGET])
NUM = [c for c in X_all.columns if pd.api.types.is_numeric_dtype(X_all[c])]
CAT = [c for c in X_all.columns if c not in NUM]
S["n_numeric"], S["n_categorical"] = len(NUM), len(CAT)

# missing data audit (label-agnostic, all rows, raw file before mapping)
miss = raw.drop(columns=ID_COLS + [TARGET]).isna().sum()
miss = miss[miss > 0].sort_values(ascending=False)
structural = {"Pool QC", "Misc Feature", "Alley", "Fence", "Mas Vnr Type",
              "Fireplace Qu", "Garage Qual", "Garage Cond", "Garage Yr Blt",
              "Garage Finish", "Garage Type", "Bsmt Exposure", "BsmtFin Type 2",
              "BsmtFin Type 1", "Bsmt Qual", "Bsmt Cond"}
miss_tab = pd.DataFrame({
    "Feature": miss.index, "Missing": miss.values,
    "Share": [f"{100 * v / len(raw):.1f}\\%" for v in miss.values],
    "Meaning": ["feature absent (structural)" if c in structural
                else "unknown (true missing)" for c in miss.index]})
S["missing_cols"] = int(len(miss))
S["lot_frontage_missing"] = int(miss.get("Lot Frontage", 0))
save_tex(miss_tab, "q3_missing", "lrrl", ["Feature", "Meaning"])

# split: 70/15/15, stratified by price decile so every partition spans the
# full price range (bins use only the label, no feature statistics)
dec = pd.qcut(y_all, 10, labels=False)
idx = np.arange(len(y_all))
i_trv, i_te = train_test_split(idx, test_size=0.15, random_state=SEED, stratify=dec)
i_tr, i_va = train_test_split(i_trv, test_size=0.15 / 0.85, random_state=SEED,
                              stratify=dec[i_trv])
i_tr, i_va, i_te = np.sort(i_tr), np.sort(i_va), np.sort(i_te)
lab = np.empty(len(df), dtype=object)
lab[i_tr], lab[i_va], lab[i_te] = "train", "val", "test"
pd.DataFrame({"PID": df.PID, "partition": lab}).to_csv(SPLIT_PATH, index=False)
X_tr, y_tr = X_all.iloc[i_tr], y_all[i_tr]
X_va, y_va = X_all.iloc[i_va], y_all[i_va]
X_te, y_te = X_all.iloc[i_te], y_all[i_te]
S["split"] = {"train": len(i_tr), "val": len(i_va), "test": len(i_te)}
S["split_median"] = {k: float(np.median(v)) for k, v in
                     [("train", y_tr), ("val", y_va), ("test", y_te)]}

# target distribution (training partition)
S["target_train"] = {"mean": float(y_tr.mean()), "median": float(np.median(y_tr)),
                     "sd": float(y_tr.std()), "min": float(y_tr.min()),
                     "max": float(y_tr.max()),
                     "skew": float(pd.Series(y_tr).skew()),
                     "skew_log": float(pd.Series(np.log(y_tr)).skew())}
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.3), gridspec_kw={"wspace": 0.3})
ax[0].hist(y_tr / 1000, bins=50, color=PALETTE["blue"])
ax[0].set_xlabel("SalePrice (thousand USD)"); ax[0].set_ylabel("houses")
ax[0].set_title(f"Raw (skewness {S['target_train']['skew']:.2f})")
ax[1].hist(np.log(y_tr), bins=50, color=PALETTE["blue"])
ax[1].set_xlabel("log(SalePrice)")
ax[1].set_title(f"Log (skewness {S['target_train']['skew_log']:.2f})")
for a in ax:
    a.grid(axis="x", visible=False)
savefig(fig, "q3_target")

# correlations (training partition only)
tr_num = X_tr[NUM]
corr_y = tr_num.corrwith(pd.Series(np.log(y_tr), index=X_tr.index)).dropna()
top = corr_y.abs().sort_values(ascending=False).head(10)
S["corr_with_logy_top"] = {k: float(corr_y[k]) for k in top.index}
cm = tr_num.corr()
pairs = []
for i, a in enumerate(NUM):
    for b in NUM[i + 1:]:
        r = cm.loc[a, b]
        if abs(r) >= 0.8:
            pairs.append({"Feature A": a, "Feature B": b, "r": r})
pairs = pd.DataFrame(pairs).sort_values("r", key=abs, ascending=False)
S["high_corr_pairs"] = pairs.assign(r=pairs.r.round(3)).to_dict(orient="records")
save_tex(pd.DataFrame({"Feature A": pairs["Feature A"], "Feature B": pairs["Feature B"],
                       "$r$ (train)": pairs.r.map("{:.3f}".format)}),
         "q3_corr_pairs", "llr", ["Feature A", "Feature B"])
S["identity_grliv"] = bool((df["Gr Liv Area"] == df["1st Flr SF"] + df["2nd Flr SF"]
                            + df["Low Qual Fin SF"]).all())
b = df[["BsmtFin SF 1", "BsmtFin SF 2", "Bsmt Unf SF", "Total Bsmt SF"]].dropna()
S["identity_bsmt"] = bool((b["Total Bsmt SF"] == b.iloc[:, :3].sum(axis=1)).all())

# outliers: the five > 4000 sq ft houses De Cock (2011) warns about
big = df["Gr Liv Area"] > 4000
S["big_houses"] = [{"PID": int(r.PID), "GrLivArea": int(r["Gr Liv Area"]),
                    "price": int(r.SalePrice), "cond": r["Sale Condition"],
                    "partition": lab[i]} for i, r in df[big].iterrows()]
fig, ax = plt.subplots(figsize=(7.0, 2.6))
for part, col, mk in [("train", PALETTE["blue"], "o"), ("val", PALETTE["orange"], "o"),
                      ("test", PALETTE["grey"], "o")]:
    m = lab == part
    ax.scatter(df.loc[m, "Gr Liv Area"], df.loc[m, TARGET] / 1000, s=6,
               color=col, alpha=0.55, label=part, edgecolor="none")
for _, r in df[big].iterrows():
    up = r.SalePrice > 700_000 and r["Sale Condition"] == "Normal"
    ax.annotate(f"{r['Sale Condition']}", (r["Gr Liv Area"], r.SalePrice / 1000),
                xytext=(-6, 7 if up else (-7 if r.SalePrice > 700_000 else 0)),
                textcoords="offset points", ha="right",
                va="center", fontsize=7, color=PALETTE["text"])
ax.set_xlabel("Gr Liv Area (sq ft)"); ax.set_ylabel("SalePrice (thousand USD)")
ax.set_title("Living area vs. price; the five houses > 4000 sq ft are labelled "
             "with their sale condition")
ax.legend(loc="upper left", markerscale=2.5, fontsize=7)
savefig(fig, "q3_outliers")
TIMES["a_audit"] = time.time() - t


# ---- leakage-safe preprocessing (fitted inside every pipeline / CV fold)
def pre(kind="linear"):
    num = Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True))]
                   + ([("scale", StandardScaler())] if kind == "linear" else []))
    cat = Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="None")),
                    ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                             min_frequency=10, sparse_output=False))])
    return ColumnTransformer([("num", num, NUM), ("cat", cat, CAT)])


def _exp_clip(z):
    # exp with a guard against overflow from wildly extrapolating models
    # (only reachable by the degree-4 OLS in (c)); log prices are 9.5-13.5
    return np.exp(np.clip(z, 5.0, 16.0))


def logt(est):
    """Fit on log(price), predict in dollars."""
    return TransformedTargetRegressor(regressor=est, func=np.log,
                                      inverse_func=_exp_clip,
                                      check_inverse=False)


S["n_design_cols"] = int(pre().fit(X_tr).transform(X_tr.iloc[:2]).shape[1])

# ============================================================================
# (b) Models (selection by 5-fold CV RMSE in dollars on the TRAINING rows)
# ============================================================================
t = time.time()
ALPHA_R = np.logspace(-1, 3.5, 28)
ALPHA_L = np.logspace(-5, -0.5, 28)
cands = {
    "Dummy (mean)": (DummyRegressor(strategy="mean"), None),
    "OLS": (logt(Pipeline([("pre", pre()), ("m", LinearRegression())])), None),
    "Ridge": (logt(Pipeline([("pre", pre()), ("m", Ridge())])),
              {"regressor__m__alpha": ALPHA_R}),
    "Lasso": (logt(Pipeline([("pre", pre()), ("m", Lasso(max_iter=50000))])),
              {"regressor__m__alpha": ALPHA_L}),
    "Decision tree": (logt(Pipeline([("pre", pre("tree")),
                                     ("m", DecisionTreeRegressor(random_state=SEED))])),
                      {"regressor__m__max_depth": list(range(2, 16)),
                       "regressor__m__min_samples_leaf": [1, 5, 10, 20]}),
    "Random forest": (logt(Pipeline([("pre", pre("tree")),
                                     ("m", RandomForestRegressor(
                                         n_estimators=300, random_state=SEED,
                                         n_jobs=2))])),
                      {"regressor__m__max_features": [0.1, 0.33, 1.0],
                       "regressor__m__min_samples_leaf": [1, 3]}),
}
final, cvres = {}, {}
for name, (est, grid) in cands.items():
    t1 = time.time()
    if grid is None:
        r = cross_validate(est, X_tr, y_tr, cv=CV,
                           scoring={"rmse": RMSE, "mae": "neg_mean_absolute_error",
                                    "r2": "r2"})
        cvres[name] = {"rmse": float(-r["test_rmse"].mean()),
                       "rmse_sd": float(r["test_rmse"].std()),
                       "mae": float(-r["test_mae"].mean()),
                       "r2": float(r["test_r2"].mean()), "params": {}}
        final[name] = clone(est).fit(X_tr, y_tr)
    else:
        gs = GridSearchCV(est, grid, cv=CV, refit="rmse", n_jobs=1 if "forest" in name else 2,
                          scoring={"rmse": RMSE, "mae": "neg_mean_absolute_error",
                                   "r2": "r2"})
        gs.fit(X_tr, y_tr)
        i = gs.best_index_
        res = pd.DataFrame(gs.cv_results_)
        res.drop(columns="params").to_csv(TABLES / f"q3_grid_{name.split()[0]}.csv",
                                          index=False)
        cvres[name] = {"rmse": float(-res.mean_test_rmse[i]),
                       "rmse_sd": float(res.std_test_rmse[i]),
                       "mae": float(-res.mean_test_mae[i]),
                       "r2": float(res.mean_test_r2[i]),
                       "params": {k.split("__")[-1]: (float(v) if isinstance(v, float) else v)
                                  for k, v in gs.best_params_.items()}}
        final[name] = gs.best_estimator_
        if name in ("Ridge", "Lasso"):
            cvres[name]["grid"] = {"alpha": [float(a) for a in res.param_regressor__m__alpha],
                                   "rmse": [float(-v) for v in res.mean_test_rmse],
                                   "sd": [float(v) for v in res.std_test_rmse]}
    cvres[name]["time_s"] = time.time() - t1
    print(name, {k: v for k, v in cvres[name].items() if k != "grid"}, flush=True)
S["cv"] = cvres
BEST = min([n for n in cvres if n != "Dummy (mean)"], key=lambda n: cvres[n]["rmse"])
S["best_by_cv"] = BEST

# is the log target the right choice?  same Ridge alpha, raw vs log target
a_r = cvres["Ridge"]["params"]["alpha"]
r_raw = cross_validate(Pipeline([("pre", pre()), ("m", Ridge(alpha=a_r))]),
                       X_tr, y_tr, cv=CV, scoring=RMSE)
S["ridge_raw_target_cv_rmse"] = float(-r_raw["test_score"].mean())

# fold-level CV RMSE: which folds hold the > 4000 sq ft training houses?
fold_rows = []
folds = list(CV.split(X_tr))
big_in_fold = [X_tr.iloc[b]["Gr Liv Area"].gt(4000).sum() for _, b in folds]
for name in ["OLS", "Ridge", "Lasso", "Random forest"]:
    r = cross_validate(clone(final[name]), X_tr, y_tr, cv=CV, scoring=RMSE)
    fold_rows.append({"Model": name, **{f"Fold {k + 1}": f"{-s:,.0f}"
                                        for k, s in enumerate(r["test_score"])}})
    S[f"fold_rmse_{name}"] = [float(-s) for s in r["test_score"]]
fold_rows.append({"Model": "houses $>$4000 sq ft in fold",
                  **{f"Fold {k + 1}": str(n) for k, n in enumerate(big_in_fold)}})
S["big_in_fold"] = [int(n) for n in big_in_fold]
save_tex(pd.DataFrame(fold_rows), "q3_folds", "lrrrrr", [])
TIMES["b_models"] = time.time() - t

# ============================================================================
# (c) Under- and over-fitting
# ============================================================================
t = time.time()
# C1: decision-tree depth (train vs 5-fold CV RMSE, dollars)
depths = np.arange(1, 21)
tree = logt(Pipeline([("pre", pre("tree")),
                      ("m", DecisionTreeRegressor(random_state=SEED))]))
tr_s, cv_s = validation_curve(tree, X_tr, y_tr, param_name="regressor__m__max_depth",
                              param_range=depths, cv=CV, scoring=RMSE, n_jobs=2)
S["depth_curve"] = {"depth": depths.tolist(), "train": (-tr_s.mean(1)).tolist(),
                    "cv": (-cv_s.mean(1)).tolist(), "cv_sd": cv_s.std(1).tolist()}

# C2: polynomial degree on six strong numeric predictors, plain OLS vs Ridge
POLY = ["Overall Qual", "Gr Liv Area", "Year Built", "Total Bsmt SF",
        "Garage Cars", "Lot Area"]
degrees = [1, 2, 3, 4]
poly_rows = []
for model_name, mk in [("OLS", lambda: LinearRegression()),
                       ("Ridge", lambda: Ridge(alpha=10.0))]:
    for d in degrees:
        p = logt(Pipeline([
            ("sel", ColumnTransformer([("n", SimpleImputer(strategy="median"), POLY)])),
            ("poly", PolynomialFeatures(degree=d, include_bias=False)),
            ("scale", StandardScaler()), ("m", mk())]))
        r = cross_validate(p, X_tr, y_tr, cv=CV, scoring=RMSE, return_train_score=True)
        nterms = PolynomialFeatures(d, include_bias=False).fit(np.zeros((1, 6))).n_output_features_
        poly_rows.append({"model": model_name, "degree": d, "terms": int(nterms),
                          "train": float(-r["train_score"].mean()),
                          "cv": float(-r["test_score"].mean()),
                          "cv_max_fold": float(-r["test_score"].min())})
S["poly_curve"] = poly_rows

# C3: learning curves (training-set size)
sizes = np.linspace(0.1, 1.0, 8)
lc = {}
for name in ["Ridge", "Random forest", "Decision tree"]:
    est = final[name] if name != "Decision tree" else logt(Pipeline([
        ("pre", pre("tree")), ("m", DecisionTreeRegressor(random_state=SEED))]))
    n, trs, cvs = learning_curve(est, X_tr, y_tr, train_sizes=sizes, cv=CV,
                                 scoring=RMSE, n_jobs=2, shuffle=True,
                                 random_state=SEED)
    lc[name] = {"n": n.tolist(), "train": (-trs.mean(1)).tolist(),
                "cv": (-cvs.mean(1)).tolist()}
S["learning_curve"] = lc

# C4: explicit bias-variance decomposition for tree depth.
#     B bootstrap training sets -> predictions on the VALIDATION rows (log
#     scale). error = (bias^2 + noise) + variance, averaged over rows.
B = 40
ly_va = np.log(y_va)
pre_tree = pre("tree").fit(X_tr)          # fixed design (fitted on train)
Ztr, Zva = pre_tree.transform(X_tr), pre_tree.transform(X_va)
ly_tr = np.log(y_tr)
bv = []
rs = np.random.default_rng(SEED)
boots = [rs.integers(0, len(y_tr), len(y_tr)) for _ in range(B)]
for dpt in range(1, 16):
    P = np.vstack([DecisionTreeRegressor(max_depth=dpt, random_state=SEED)
                   .fit(Ztr[ix], ly_tr[ix]).predict(Zva) for ix in boots])
    mean_p = P.mean(0)
    bv.append({"depth": dpt, "bias2_noise": float(np.mean((mean_p - ly_va) ** 2)),
               "variance": float(np.mean(P.var(0))),
               "mse": float(np.mean((P - ly_va) ** 2))})
S["bias_variance"] = bv
# same decomposition for the tuned forest-sized ensemble of those trees
# (bagging the depth-unlimited tree): variance collapses
P = np.vstack([RandomForestRegressor(n_estimators=100, max_features=cvres[
    "Random forest"]["params"]["max_features"], random_state=SEED + k, n_jobs=2)
    .fit(Ztr[ix], ly_tr[ix]).predict(Zva) for k, ix in enumerate(boots[:15])])
S["bias_variance_rf"] = {"bias2_noise": float(np.mean((P.mean(0) - ly_va) ** 2)),
                         "variance": float(np.mean(P.var(0)))}

fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.6), gridspec_kw={"wspace": 0.38})
dc = S["depth_curve"]
ax[0].plot(dc["depth"], np.array(dc["train"]) / 1000, color=PALETTE["blue"], lw=2,
           marker="o", ms=3, label="training")
ax[0].errorbar(dc["depth"], np.array(dc["cv"]) / 1000,
               yerr=np.array(dc["cv_sd"]) / 1000, color=PALETTE["orange"], lw=2,
               marker="o", ms=3, capsize=1.5, label="5-fold CV")
ax[0].set_xlabel("max_depth"); ax[0].set_ylabel("RMSE (thousand USD)")
ax[0].set_title("Decision tree: depth"); ax[0].legend(fontsize=7)
pr = pd.DataFrame(poly_rows)
for mname, ls in [("OLS", "-"), ("Ridge", "--")]:
    s = pr[pr.model == mname]
    ax[1].plot(s.degree, s.train / 1000, color=PALETTE["blue"], ls=ls, lw=2,
               marker="o", ms=3, label=f"{mname} training")
    ax[1].plot(s.degree, s.cv / 1000, color=PALETTE["orange"], ls=ls, lw=2,
               marker="o", ms=3, label=f"{mname} CV")
ax[1].set_yscale("log")
ax[1].set_yticks([20, 30, 50, 100, 200, 500], ["20", "30", "50", "100", "200", "500"])
ax[1].minorticks_off()
ax[1].set_ylabel("RMSE (thousand USD, log)")
ax[1].set_xticks(degrees); ax[1].set_xlabel("polynomial degree (6 features)")
ax[1].set_title("Polynomial degree"); ax[1].legend(fontsize=6.5)
bvd = pd.DataFrame(bv)
ax[2].plot(bvd.depth, bvd.bias2_noise, color=PALETTE["blue"], lw=2, marker="o",
           ms=3, label="bias$^2$ + noise")
ax[2].plot(bvd.depth, bvd.variance, color=PALETTE["orange"], lw=2, marker="o",
           ms=3, label="variance")
ax[2].plot(bvd.depth, bvd.mse, color=PALETTE["text2"], lw=1.5, ls=":",
           label="expected MSE")
ax[2].set_xlabel("max_depth"); ax[2].set_ylabel("log-price MSE (validation)")
ax[2].set_title(f"Bias-variance ({B} bootstraps)"); ax[2].legend(fontsize=7)
savefig(fig, "q3_complexity")

fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.3), sharey=True,
                       gridspec_kw={"wspace": 0.12})
for a, name in zip(ax, ["Ridge", "Random forest", "Decision tree"]):
    d = lc[name]
    a.plot(d["n"], np.array(d["train"]) / 1000, color=PALETTE["blue"], lw=2,
           marker="o", ms=3, label="training")
    a.plot(d["n"], np.array(d["cv"]) / 1000, color=PALETTE["orange"], lw=2,
           marker="o", ms=3, label="5-fold CV")
    a.set_title(name if name != "Decision tree" else "Decision tree (unlimited)")
    a.set_xlabel("training rows")
ax[0].set_ylabel("RMSE (thousand USD)"); ax[0].legend(fontsize=7)
savefig(fig, "q3_learning_curves")
TIMES["c_complexity"] = time.time() - t

# ============================================================================
# (d) Ridge vs Lasso: shrinkage, sparsity, correlated predictors
# ============================================================================
t = time.time()
pre_lin = pre().fit(X_tr)
Ztr_l = pre_lin.transform(X_tr)
names = pre_lin.get_feature_names_out()
names = np.array([n.split("__", 1)[1] for n in names])
GROUP = ["Gr Liv Area", "1st Flr SF", "2nd Flr SF", "Garage Cars", "Garage Area",
         "Total Bsmt SF", "Bsmt Unf SF"]
gidx = [int(np.flatnonzero(names == g)[0]) for g in GROUP]
paths = {"Ridge": [], "Lasso": []}
for a in ALPHA_R:
    paths["Ridge"].append(Ridge(alpha=a).fit(Ztr_l, ly_tr).coef_)
for a in ALPHA_L:
    paths["Lasso"].append(Lasso(alpha=a, max_iter=50000).fit(Ztr_l, ly_tr).coef_)
nnz = [int((np.abs(c) > 0).sum()) for c in paths["Lasso"]]
S["lasso_nnz_path"] = dict(zip([float(a) for a in ALPHA_L], nnz))
S["n_design_cols_fit"] = int(Ztr_l.shape[1])

coef = {}
for name in ["OLS", "Ridge", "Lasso"]:
    m = final[name].regressor_.named_steps["m"]
    coef[name] = m.coef_
S["lasso_nonzero"] = int((np.abs(coef["Lasso"]) > 0).sum())
S["ridge_nonzero"] = int((np.abs(coef["Ridge"]) > 1e-10).sum())
S["l2_norm"] = {k: float(np.linalg.norm(v)) for k, v in coef.items()}

# bootstrap stability of the correlated-group coefficients (fixed alphas)
a_l = cvres["Lasso"]["params"]["alpha"]
boot = {"OLS": [], "Ridge": [], "Lasso": []}
for k in range(50):
    ix = np.random.default_rng(1000 + k).integers(0, len(y_tr), len(y_tr))
    Z, yy = Ztr_l[ix], ly_tr[ix]
    boot["OLS"].append(LinearRegression().fit(Z, yy).coef_[gidx])
    boot["Ridge"].append(Ridge(alpha=a_r).fit(Z, yy).coef_[gidx])
    boot["Lasso"].append(Lasso(alpha=a_l, max_iter=50000).fit(Z, yy).coef_[gidx])
rows = []
for j, g in enumerate(GROUP):
    row = {"Feature": g}
    for name in ["OLS", "Ridge", "Lasso"]:
        bb = np.array(boot[name])[:, j]
        row[f"{name} coef."] = f"{coef[name][gidx[j]]:+.3f}"
        row[f"{name} boot. s.d."] = f"{bb.std():.3f}"
    row["Lasso nonzero"] = f"{100 * np.mean(np.abs(np.array(boot['Lasso'])[:, j]) > 0):.0f}\\%"
    rows.append(row)
grp = pd.DataFrame(rows)
save_tex(grp, "q3_corr_group", "lrrrrrrr", ["Feature"])
S["corr_group"] = rows

fig, ax = plt.subplots(1, 3, figsize=(7.4, 2.7), gridspec_kw={"wspace": 0.42})
cols = [PALETTE["blue"], PALETTE["orange"], PALETTE["aqua"], "#7b5bd6",
        PALETTE["grey"], "#c2407a", "#8a6d1e"]
for a, name, alphas in [(ax[0], "Ridge", ALPHA_R), (ax[1], "Lasso", ALPHA_L)]:
    C = np.array(paths[name])
    for j in range(C.shape[1]):
        if j not in gidx:
            a.plot(alphas, C[:, j], color="#d9d8d4", lw=0.5, zorder=1)
    for k, j in enumerate(gidx):
        a.plot(alphas, C[:, j], color=cols[k], lw=1.6, zorder=2,
               label=GROUP[k] if name == "Ridge" else None)
    sel = cvres[name]["params"]["alpha"]
    a.axvline(sel, color=PALETTE["text2"], ls=":", lw=1)
    a.set_xscale("log"); a.set_xlabel("alpha")
    a.set_title(f"{name} coefficient path")
    a.set_ylim(-0.12, 0.17)
ax[0].set_ylabel("standardised coefficient (log price)")
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=7, fontsize=6.5,
           bbox_to_anchor=(0.5, -0.17), handlelength=1.6, columnspacing=1.0)
# one shared x-axis: alpha relative to each model's CV-selected alpha
for name, col in [("Ridge", PALETTE["blue"]), ("Lasso", PALETTE["orange"])]:
    g = cvres[name]["grid"]
    rel = np.array(g["alpha"]) / cvres[name]["params"]["alpha"]
    ax[2].plot(rel, np.array(g["rmse"]) / 1000, color=col, lw=2, marker="o",
               ms=2.5, label=name)
ax[2].axvline(1, color=PALETTE["text2"], ls=":", lw=1)
ax[2].set_xscale("log"); ax[2].set_xlabel("alpha / selected alpha")
ax[2].set_ylabel("CV RMSE (thousand USD)"); ax[2].legend(fontsize=7)
ax[2].set_title("CV error vs. alpha")
savefig(fig, "q3_regularisation")
TIMES["d_regularisation"] = time.time() - t

# ============================================================================
# (e) Validation metrics, residuals; then ONE final test evaluation
# ============================================================================
t = time.time()
MODELS = list(cands)


def metr(y, p):
    return {"mae": float(mean_absolute_error(y, p)),
            "rmse": float(np.sqrt(mean_squared_error(y, p))),
            "r2": float(r2_score(y, p)),
            "rmse_log": float(np.sqrt(np.mean((np.log(p) - np.log(y)) ** 2)))
            if np.all(p > 0) else float("nan")}


pv = {n: final[n].predict(X_va) for n in MODELS}
VAL = {n: metr(y_va, pv[n]) for n in MODELS}
S["val"] = VAL
# metrics restricted to houses inside the training support
# (Gr Liv Area <= 4000; a label-free rule)
ins_va = (X_va["Gr Liv Area"] <= 4000).to_numpy()
VAL_IN = {n: metr(y_va[ins_va], pv[n][ins_va]) for n in MODELS}
S["val_in_support"] = VAL_IN
S["val_n_out_of_support"] = int((~ins_va).sum())
S["train_max_grliv"] = int(X_tr["Gr Liv Area"].max())
rows = []
for n in MODELS:
    c, v = cvres[n], VAL[n]
    prm = ", ".join(f"{k}={v_:.3g}" if isinstance(v_, float) else f"{k}={v_}"
                    for k, v_ in c["params"].items())
    rows.append({"Model": n, "Selected": prm or "--",
                 "CV RMSE": f"{c['rmse']:,.0f} $\\pm$ {c['rmse_sd']:,.0f}",
                 "Val. MAE": f"{v['mae']:,.0f}", "Val. RMSE": f"{v['rmse']:,.0f}",
                 "Val. $R^2$": f"{v['r2']:.3f}",
                 "Val. RMSLE": f"{v['rmse_log']:.3f}",
                 "Val. RMSE $\\le$4000": f"{VAL_IN[n]['rmse']:,.0f}"})
save_tex(pd.DataFrame(rows), "q3_metrics", r">{\raggedright\arraybackslash}p{1.9cm}>{\raggedright\arraybackslash}p{3.4cm}rrrccr",
         ["Model", "Selected"])

# residual analysis for the best model by CV
pb = pv[BEST]
res = y_va - pb
LIM = 800_000          # display window; points beyond it are drawn at the edge
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"wspace": 0.3})
for n, col in [("Random forest", PALETTE["orange"]), (BEST, PALETTE["blue"])]:
    p = pv[n]
    on = p <= LIM
    ax[0].scatter(y_va[on] / 1000, p[on] / 1000, s=6, color=col, alpha=0.6,
                  edgecolor="none",
                  label=f"{n} (val. R$^2$={VAL[n]['r2']:.3f})")
    for i in np.flatnonzero(~on):
        ax[0].scatter(y_va[i] / 1000, LIM / 1000, marker="^", s=40, color=col,
                      clip_on=False, zorder=3)
        ax[0].annotate(f"{n}: predicts {p[i] / 1e6:.2f}M\nactual {y_va[i] / 1000:.0f}K",
                       (y_va[i] / 1000, LIM / 1000), xytext=(60, -14),
                       textcoords="offset points", fontsize=7,
                       color=PALETTE["text"],
                       arrowprops=dict(arrowstyle="-", color=PALETTE["text2"], lw=0.6))
ax[0].plot([0, LIM / 1000], [0, LIM / 1000], color=PALETTE["text2"], lw=0.8, ls="--")
ax[0].set_xlim(0, LIM / 1000); ax[0].set_ylim(0, LIM / 1000)
ax[0].set_xlabel("actual (thousand USD)"); ax[0].set_ylabel("predicted (thousand USD)")
ax[0].set_title("Predicted vs. actual (validation)")
ax[0].legend(fontsize=6.5, loc="lower right")
RL = 160_000
on = np.abs(res) <= RL
ax[1].scatter(pb[on] / 1000, res[on] / 1000, s=6, color=PALETTE["blue"], alpha=0.6,
              edgecolor="none")
ax[1].axhline(0, color=PALETTE["text2"], lw=0.8)
top_ix = np.argsort(-np.abs(res))[:8]
for k, i in enumerate(top_ix):
    if on[i]:
        ax[1].annotate(str(k + 1), (pb[i] / 1000, res[i] / 1000), xytext=(4, 2),
                       textcoords="offset points", fontsize=7, color=PALETTE["text"])
for i in np.flatnonzero(~on):
    x = min(pb[i], 700_000) / 1000
    ax[1].scatter(x, -RL / 1000, marker="v", s=40, color=PALETTE["blue"],
                  clip_on=False, zorder=3)
    ax[1].annotate(f"1: residual {res[i] / 1e6:.2f}M\n(predicted {pb[i] / 1e6:.2f}M)",
                   (x, -RL / 1000), xytext=(-8, 18), textcoords="offset points",
                   ha="right", fontsize=7, color=PALETTE["text"])
ax[1].set_ylim(-RL / 1000, RL / 1000); ax[1].set_xlim(0, 720)
ax[1].set_xlabel("predicted (thousand USD)"); ax[1].set_ylabel("residual (thousand USD)")
ax[1].set_title(f"Residuals vs. predicted: {BEST}")
savefig(fig, "q3_residuals")

# heteroscedasticity: residual spread by predicted-price quintile
# (houses inside the training support, so the one extrapolation does not
#  dominate the top quintile)
pin, rin, yin = pb[ins_va], res[ins_va], y_va[ins_va]
q = pd.qcut(pin, 5, labels=False)
S["residual_by_quintile"] = [{"quintile": int(k),
                              "pred_median": float(np.median(pin[q == k])),
                              "mae": float(np.mean(np.abs(rin[q == k]))),
                              "mape": float(np.mean(np.abs(rin[q == k]) / yin[q == k])),
                              "log_sd": float(np.std(np.log(yin[q == k]) - np.log(pin[q == k])))}
                             for k in range(5)]
save_tex(pd.DataFrame({
    "Predicted-price quintile": [f"Q{k + 1}" for k in range(5)],
    "Median prediction": [f"{r['pred_median']:,.0f}" for r in S["residual_by_quintile"]],
    "MAE (USD)": [f"{r['mae']:,.0f}" for r in S["residual_by_quintile"]],
    "Mean abs. % error": [f"{100 * r['mape']:.1f}\\%" for r in S["residual_by_quintile"]],
    "s.d. of log residual": [f"{r['log_sd']:.3f}" for r in S["residual_by_quintile"]]}),
    "q3_res_by_quintile", "lrrrr", [])

va_df = df.iloc[i_va].reset_index(drop=True)
big_res = va_df.iloc[top_ix].assign(pred=pb[top_ix], res=res[top_ix])
S["top_residuals"] = big_res[["PID", "SalePrice", "pred", "res", "Gr Liv Area",
                              "Overall Qual", "Year Built", "Neighborhood",
                              "Sale Condition", "Sale Type", "MS Zoning",
                              "Yr Sold"]].to_dict(orient="records")
tab = pd.DataFrame({
    "\\#": np.arange(1, len(big_res) + 1), "PID": big_res.PID,
    "Actual": big_res.SalePrice.map("{:,.0f}".format),
    "Predicted": big_res.pred.map("{:,.0f}".format),
    "Residual": big_res.res.map("{:+,.0f}".format),
    "Rel.": (big_res.res / big_res.SalePrice).map(lambda v: f"{100 * v:+.0f}\\%"),
    "Liv. area": big_res["Gr Liv Area"], "Qual": big_res["Overall Qual"],
    "Built": big_res["Year Built"], "Neighborhood": big_res.Neighborhood,
    "Sale cond.": big_res["Sale Condition"], "Zoning": big_res["MS Zoning"]})
save_tex(tab, "q3_top_residuals", "rrrrrrrrrlll", ["Neighborhood", "Sale cond.", "Zoning"])

# sale condition: are abnormal / partial sales systematically mis-priced?
cond_rows = []
for c, d in pd.DataFrame({"cond": va_df["Sale Condition"], "res": res,
                          "y": y_va})[ins_va].groupby("cond"):
    cond_rows.append({"Sale condition": c, "n": len(d),
                      "Mean residual": f"{d.res.mean():+,.0f}",
                      "MAE": f"{d.res.abs().mean():,.0f}",
                      "Mean rel. residual": f"{100 * (d.res / d.y).mean():+.1f}\\%"})
save_tex(pd.DataFrame(cond_rows), "q3_res_by_condition", "lrrrr", ["Sale condition"])
S["res_by_condition"] = cond_rows
TIMES["e_validation"] = time.time() - t

# post-hoc remedy, judged on CV + validation ONLY (test already used once):
# log-transform all area features so that price grows as a power of area
# instead of exponentially.
from sklearn.preprocessing import FunctionTransformer  # noqa: E402
AREA = [c for c in NUM if ("SF" in c or "Area" in c)]


def pre_logarea():
    oth = [c for c in NUM if c not in AREA]
    return ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                          ("scale", StandardScaler())]), oth),
        ("area", Pipeline([("impute", SimpleImputer(strategy="median")),
                           ("log", FunctionTransformer(np.log1p)),
                           ("scale", StandardScaler())]), AREA),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="None")),
                          ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                                   min_frequency=10, sparse_output=False))]),
         CAT)])


rem = GridSearchCV(logt(Pipeline([("pre", pre_logarea()), ("m", Ridge())])),
                   {"regressor__m__alpha": ALPHA_R}, cv=CV, scoring=RMSE, n_jobs=2)
rem.fit(X_tr, y_tr)
p_rem = rem.predict(X_va)
S["remedy_logarea"] = {"alpha": float(rem.best_params_["regressor__m__alpha"]),
                       "cv_rmse": float(-rem.best_score_),
                       "val": metr(y_va, p_rem),
                       "val_in_support": metr(y_va[ins_va], p_rem[ins_va]),
                       "pred_out_of_support": [float(v) for v in p_rem[~ins_va]]}

# ---- the ONE final evaluation on the untouched test partition
#      (all finalised models; nothing is selected from these numbers)
pt = {n: final[n].predict(X_te) for n in MODELS}
ins_te = (X_te["Gr Liv Area"] <= 4000).to_numpy()
TEST = {n: metr(y_te, pt[n]) for n in MODELS}
TEST_IN = {n: metr(y_te[ins_te], pt[n][ins_te]) for n in MODELS}
S["test"], S["test_in_support"] = TEST, TEST_IN
S["test_n_out_of_support"] = int((~ins_te).sum())
S["test_out_of_support_preds"] = {n: [float(v) for v in pt[n][~ins_te]] for n in MODELS}
S["test_out_of_support_actual"] = [float(v) for v in y_te[~ins_te]]
save_tex(pd.DataFrame([{"Model": n, "MAE": f"{TEST[n]['mae']:,.0f}",
                        "RMSE": f"{TEST[n]['rmse']:,.0f}",
                        "$R^2$": f"{TEST[n]['r2']:.3f}",
                        "MAE ": f"{TEST_IN[n]['mae']:,.0f}",
                        "RMSE ": f"{TEST_IN[n]['rmse']:,.0f}",
                        "$R^2$ ": f"{TEST_IN[n]['r2']:.3f}"} for n in MODELS]),
         "q3_test", "lrrcrrc", ["Model"])

S["times_s"] = {k: round(v, 1) for k, v in TIMES.items()}
S["total_time_s"] = round(time.time() - T0, 1)
(RESULTS / "q3_summary.json").write_text(json.dumps(S, indent=2, default=str))
print(json.dumps({k: S[k] for k in ["best_by_cv", "val", "times_s", "total_time_s"]},
                 indent=1, default=str))
