"""Shared utilities for the CENG 463 take-home midterm.

Everything that must be identical across Questions 1, 2, 4 and 5 lives here:
data loading, label-agnostic cleaning, the fixed train/validation/test split,
and the leakage-safe preprocessing pipelines.

Rule enforced throughout: no transformer is ever fitted on anything but
training rows (or the training part of a CV fold, via sklearn Pipelines).
"""
from __future__ import annotations

import os
import platform
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# ----------------------------------------------------------------------------
# Paths and global constants
# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "adult.csv"
RESULTS = ROOT / "results"
TABLES = RESULTS / "tables"
FIGURES = RESULTS / "figures"
SPLIT_PATH = RESULTS / "splits.csv"

SEED = 42                       # single global seed used everywhere
TEST_SIZE = 0.15                # 70 / 15 / 15 split
VAL_SIZE = 0.15
DATA_URL = ("https://raw.githubusercontent.com/jbrownlee/Datasets/master/"
            "adult-all.csv")  # mirror of UCI Adult (adult.data + adult.test)
DATA_SHA256 = "21e0ea2f925a00338929a8c86c27354c72ac1c79819bcca81c7d91c3d64218c2"

COLUMNS = [
    "age", "workclass", "fnlwgt", "education", "education-num",
    "marital-status", "occupation", "relationship", "race", "sex",
    "capital-gain", "capital-loss", "hours-per-week", "native-country",
    "income",
]
TARGET = "income"
POSITIVE = ">50K"

# Feature roles (decisions justified in the report, Q1a)
SKEWED_NUMERIC = ["capital-gain", "capital-loss"]          # zero-inflated
NUMERIC = ["age", "education-num", "hours-per-week"] + SKEWED_NUMERIC
CATEGORICAL = ["workclass", "marital-status", "occupation", "relationship",
               "race", "sex", "native-country"]
DROPPED = {
    "fnlwgt": "census sampling weight, not an attribute of the person",
    "education": "exact 1:1 duplicate of education-num",
}
FEATURES = NUMERIC + CATEGORICAL

PALETTE = {"blue": "#2a78d6", "orange": "#eb6834", "aqua": "#1baf7a",
           "grey": "#8c8b86", "text": "#0b0b0b", "text2": "#52514e"}


# ----------------------------------------------------------------------------
# Loading and label-agnostic cleaning
# ----------------------------------------------------------------------------
def ensure_data() -> Path:
    """Download the raw CSV if it is not present and verify its checksum."""
    import hashlib
    import urllib.request

    if not DATA_PATH.exists():
        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(DATA_URL, DATA_PATH)
    digest = hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()
    if digest != DATA_SHA256:
        raise RuntimeError(f"Checksum mismatch for {DATA_PATH}: {digest}")
    return DATA_PATH


def load_raw() -> pd.DataFrame:
    """Raw data exactly as distributed; '?' is converted to NaN."""
    ensure_data()
    df = pd.read_csv(DATA_PATH, header=None, names=COLUMNS,
                     skipinitialspace=True, na_values="?")
    df[TARGET] = df[TARGET].str.rstrip(".")      # adult.test uses '>50K.'
    df.insert(0, "row_id", np.arange(len(df)))   # stable id = original line
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Label-agnostic, row-wise cleaning that is safe before splitting.

    Only exact duplicate rows (all original columns identical) are removed.
    This uses no statistics of the data, so it cannot leak information; it
    prevents identical records from landing in both train and test.
    """
    dup = df.drop(columns="row_id").duplicated(keep="first")
    return df.loc[~dup].reset_index(drop=True)


def get_xy(df: pd.DataFrame):
    X = df[FEATURES].copy()
    y = (df[TARGET] == POSITIVE).astype(int).to_numpy()
    return X, y


# ----------------------------------------------------------------------------
# Fixed split (created once, saved, re-used by every question)
# ----------------------------------------------------------------------------
def make_split(y: np.ndarray, seed: int = SEED, stratify: bool = True):
    """Return index arrays (train, val, test) for a 70/15/15 split."""
    idx = np.arange(len(y))
    strat = y if stratify else None
    idx_trval, idx_test = train_test_split(
        idx, test_size=TEST_SIZE, random_state=seed, stratify=strat)
    strat2 = y[idx_trval] if stratify else None
    idx_train, idx_val = train_test_split(
        idx_trval, test_size=VAL_SIZE / (1 - TEST_SIZE), random_state=seed,
        stratify=strat2)
    return np.sort(idx_train), np.sort(idx_val), np.sort(idx_test)


def save_split(df: pd.DataFrame, parts) -> None:
    lab = np.empty(len(df), dtype=object)
    for name, ix in zip(["train", "val", "test"], parts):
        lab[ix] = name
    pd.DataFrame({"row_id": df["row_id"], "partition": lab}).to_csv(
        SPLIT_PATH, index=False)


def load_split():
    """Used by Q2/Q4/Q5: cleaned data + the saved partition labels."""
    df = clean(load_raw())
    part = pd.read_csv(SPLIT_PATH)
    df = df.merge(part, on="row_id", how="inner", validate="one_to_one")
    out = {}
    for name in ["train", "val", "test"]:
        sub = df[df["partition"] == name]
        out[name] = get_xy(sub)
    return out


# ----------------------------------------------------------------------------
# Leakage-safe preprocessing
# ----------------------------------------------------------------------------
def _categorical_branch():
    # Missing categories become an explicit level: missingness in workclass /
    # occupation is structured (see Q1a) and may carry signal.
    # Levels seen < 10 times in TRAIN are pooled into an 'infrequent' level;
    # categories never seen in train map to that level instead of crashing.
    return Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                 min_frequency=10)),
    ])


def build_preprocessor(kind: str = "scaled") -> ColumnTransformer:
    """kind='scaled'     -> linear / distance / kernel / neural models.
    kind='scaled_log' -> as 'scaled' plus log1p on capital-* (ablation only).
    kind='tree'       -> tree-based models (no scaling or log: splits are
                     invariant to monotone transforms)."""
    if kind == "scaled":
        # default for linear / distance / kernel / neural models.
        # (log1p of capital-* was tested in Q1c and lowered CV ROC-AUC.)
        numeric = [("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                                     ("scale", StandardScaler())]), NUMERIC)]
    elif kind == "scaled_log":
        numeric = [
            ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                              ("scale", StandardScaler())]),
             [c for c in NUMERIC if c not in SKEWED_NUMERIC]),
            ("skew", Pipeline([("impute", SimpleImputer(strategy="median")),
                               ("log1p", FunctionTransformer(
                                   np.log1p, feature_names_out="one-to-one")),
                               ("scale", StandardScaler())]),
             SKEWED_NUMERIC),
        ]
    elif kind == "tree":
        numeric = [("num", SimpleImputer(strategy="median"), NUMERIC)]
    else:
        raise ValueError(kind)
    return ColumnTransformer(numeric + [("cat", _categorical_branch(),
                                         CATEGORICAL)])


# ----------------------------------------------------------------------------
# Naive Bayes representation: every feature as a small set of category codes
# ----------------------------------------------------------------------------
from sklearn.base import BaseEstimator, TransformerMixin  # noqa: E402
from sklearn.preprocessing import KBinsDiscretizer  # noqa: E402


class CategoryCoder(BaseEstimator, TransformerMixin):
    """Integer-code nominal columns for CategoricalNB, learned on TRAIN only.

    Levels seen >= min_frequency times in training get codes 1..K.
    Code 0 is shared by missing, infrequent and never-seen levels, so a level
    that appears only in validation/test maps to a code the model has a
    (smoothed) estimate for, instead of raising an index error.
    """

    def __init__(self, min_frequency: int = 10):
        self.min_frequency = min_frequency

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        self.maps_ = []
        for c in X.columns:
            vc = X[c].dropna().value_counts()
            keep = sorted(vc[vc >= self.min_frequency].index)
            self.maps_.append({v: i + 1 for i, v in enumerate(keep)})
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        out = np.zeros(X.shape, dtype=int)
        for j, (c, m) in enumerate(zip(X.columns, self.maps_)):
            out[:, j] = X[c].map(m).fillna(0).astype(int).to_numpy()
        return out

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


def build_nb_preprocessor(n_bins: int = 10,
                          strategy: str = "quantile") -> ColumnTransformer:
    """Discretise numeric features (bin edges from TRAIN only) and code the
    nominal ones, giving a purely categorical representation for
    CategoricalNB."""
    return ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                          ("bin", KBinsDiscretizer(n_bins=n_bins,
                                                   encode="ordinal",
                                                   strategy=strategy))]),
         NUMERIC),
        ("cat", CategoryCoder(min_frequency=10), CATEGORICAL),
    ])


CAPITAL = ["capital-gain", "capital-loss"]


class NBRepresentation(BaseEstimator, TransformerMixin):
    """Tunable categorical representation for CategoricalNB.

    capital='binned': all numeric features discretised (n_bins, strategy).
    capital='exact' : capital-gain / capital-loss kept as exact amounts
                      (each amount seen >= cap_min_frequency times in TRAIN
                      is its own category); other numerics discretised.
    Everything is learned from the rows passed to fit (training fold only).
    """

    def __init__(self, n_bins=10, strategy="quantile", capital="binned",
                 cap_min_frequency=1, drop=()):
        self.n_bins = n_bins
        self.strategy = strategy
        self.capital = capital
        self.cap_min_frequency = cap_min_frequency
        self.drop = drop          # feature names to leave out (ablation)

    def _build(self):
        num = [c for c in NUMERIC if c not in self.drop]
        binned = num if self.capital == "binned" else [
            c for c in num if c not in CAPITAL]
        parts = [("num", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("bin", KBinsDiscretizer(n_bins=self.n_bins, encode="ordinal",
                                     strategy=self.strategy))]), binned)]
        if self.capital == "exact":
            parts.append(("cap", CategoryCoder(self.cap_min_frequency), CAPITAL))
        parts.append(("cat", CategoryCoder(min_frequency=10),
                      [c for c in CATEGORICAL if c not in self.drop]))
        return ColumnTransformer(parts)

    def fit(self, X, y=None):
        self.ct_ = self._build().fit(X, y)
        return self

    def transform(self, X):
        return np.asarray(self.ct_.transform(X)).astype(int)


def load_split_frames():
    """Like load_split() but also returns the cleaned DataFrames per
    partition (all original columns + row_id), for error analysis."""
    df = clean(load_raw())
    part = pd.read_csv(SPLIT_PATH)
    df = df.merge(part, on="row_id", how="inner", validate="one_to_one")
    return {n: df[df["partition"] == n].reset_index(drop=True)
            for n in ["train", "val", "test"]}


# ----------------------------------------------------------------------------
# Reporting helpers
# ----------------------------------------------------------------------------
def latex_escape(s) -> str:
    s = str(s)
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"),
                 ("_", r"\_"), ("#", r"\#"), ("$", r"\$"), (">", r"$>$"),
                 ("<", r"$<$")]:
        s = s.replace(a, b)
    return s


def to_latex_table(df: pd.DataFrame, path: Path, colspec: str | None = None,
                   escape: bool = True) -> None:
    """Minimal booktabs tabular writer (no jinja2 dependency)."""
    colspec = colspec or "l" * df.shape[1]
    esc = latex_escape if escape else str
    lines = [rf"\begin{{tabular}}{{{colspec}}}", r"\toprule",
             " & ".join(esc(c) for c in df.columns) + r" \\", r"\midrule"]
    for _, row in df.iterrows():
        lines.append(" & ".join(esc(v) for v in row.values) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    path.write_text("\n".join(lines) + "\n")


def save_table(df: pd.DataFrame, name: str, **kw) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    df.to_csv(TABLES / f"{name}.csv", index=False)
    to_latex_table(df, TABLES / f"{name}.tex", **kw)


def setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": PALETTE["text2"], "axes.labelcolor": PALETTE["text"],
        "xtick.color": PALETTE["text2"], "ytick.color": PALETTE["text2"],
        "axes.grid": True, "grid.color": "#e6e5e1", "grid.linewidth": 0.6,
        "axes.axisbelow": True, "legend.frameon": False,
    })
    return plt


def environment_summary() -> str:
    import sklearn, scipy, matplotlib
    try:
        mem = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except (ValueError, OSError, AttributeError):
        mem = float("nan")
    return "\n".join([
        f"Python      {platform.python_version()}",
        f"OS          {platform.system()} {platform.release()}",
        f"CPU         {platform.processor() or platform.machine()} "
        f"({os.cpu_count()} logical cores)",
        f"RAM         {mem:.1f} GiB",
        f"numpy       {np.__version__}",
        f"pandas      {pd.__version__}",
        f"scikit-learn {sklearn.__version__}",
        f"scipy       {scipy.__version__}",
        f"matplotlib  {matplotlib.__version__}",
    ])


# ----------------------------------------------------------------------------
# Question 5: the finalised candidates (hyperparameters and thresholds are
# read from the Q2 / Q4 summaries, i.e. they were fixed before Q5 started)
# ----------------------------------------------------------------------------
def lr_capital_spline_preprocessor():
    """Representation found in the Q2 error analysis: capital amounts as
    categories, cubic splines for age / hours / education-num."""
    from sklearn.preprocessing import SplineTransformer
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


def build_candidates():
    """name -> (unfitted pipeline, frozen threshold t*, family)."""
    import json as _json
    from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import CategoricalNB
    q2 = _json.loads((RESULTS / "q2_summary.json").read_text())
    q4 = _json.loads((RESULTS / "q4_summary.json").read_text())
    nb = q2["best_Categorical NB"]["params"]
    rf = q4["rf_best"]["params"]
    gb = q4["boost_best"]["Gradient boosting"]
    tree_pre = lambda: ColumnTransformer(build_preprocessor("tree").transformers,  # noqa: E731
                                         sparse_threshold=0)
    C = q2["best_Logistic regression"]["params"]["clf__C"]
    return {
        "Logistic regression (Q2)": (Pipeline([
            ("pre", build_preprocessor("scaled")),
            ("clf", LogisticRegression(C=C, max_iter=5000))]),
            q2["thr_Logistic regression"]["t"], "linear"),
        "Categorical NB (Q2)": (Pipeline([
            ("pre", NBRepresentation(n_bins=nb["pre__n_bins"], strategy=nb["pre__strategy"],
                                     capital=nb["pre__capital"],
                                     cap_min_frequency=nb["pre__cap_min_frequency"])),
            ("clf", CategoricalNB(alpha=nb["clf__alpha"]))]),
            q2["thr_Categorical NB"]["t"], "probabilistic"),
        "LR + capital cat. + splines (Q2e)": (Pipeline([
            ("pre", lr_capital_spline_preprocessor()),
            ("clf", LogisticRegression(C=C, max_iter=5000))]),
            q4["thr"]["LR + capital cat. + splines (Q2e)"], "linear"),
        "Random forest (Q4)": (Pipeline([
            ("pre", tree_pre()),
            ("clf", RandomForestClassifier(n_estimators=200, max_depth=rf["max_depth"],
                                           max_features=rf["max_features"],
                                           min_samples_leaf=rf["min_samples_leaf"],
                                           random_state=SEED, n_jobs=2))]),
            q4["thr"]["Random forest"], "ensemble (bagging)"),
        "Gradient boosting (Q4)": (Pipeline([
            ("pre", tree_pre()),
            ("clf", GradientBoostingClassifier(n_estimators=gb["n_estimators"],
                                               learning_rate=gb["learning_rate"],
                                               max_depth=gb["depth"], random_state=SEED))]),
            q4["thr"]["Gradient boosting"], "ensemble (boosting)"),
    }
