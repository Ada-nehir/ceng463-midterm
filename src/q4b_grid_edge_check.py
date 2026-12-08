"""Question 4 - grid-edge check for the two boosting methods.

The selected AdaBoost and gradient-boosting settings in q4_trees_ensembles.py
lie on the upper edge of their grids (depth and/or number of rounds). This
script extends each family one step beyond the edge (one depth deeper, up to
800 rounds) with the SAME 5-fold CV, to see whether the grid cut off a better
model. Training partition only.   python src/q4b_grid_edge_check.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import RESULTS, SEED, build_preprocessor, get_xy, load_split_frames

CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
CHECK = [100, 200, 300, 400, 500, 600, 800]
fr = load_split_frames()
X_tr, y_tr = get_xy(fr["train"])


def fold(make, a, b):
    pre = ColumnTransformer(build_preprocessor("tree").transformers,
                            sparse_threshold=0).fit(X_tr.iloc[a])
    m = make().fit(pre.transform(X_tr.iloc[a]), y_tr[a])
    Zb = pre.transform(X_tr.iloc[b])
    return {k: average_precision_score(y_tr[b], p[:, 1])
            for k, p in enumerate(m.staged_predict_proba(Zb), start=1) if k in CHECK}


def write_table(out):
    import pandas as pd
    from common import TABLES, to_latex_table
    rows = [{"Configuration": n, **{k: f"{v[0]:.4f}" for k, v in d.items()}}
            for n, d in out.items()]
    df = pd.DataFrame(rows)
    df.to_csv(TABLES / "q4_grid_edge.csv", index=False)
    to_latex_table(df, TABLES / "q4_grid_edge.tex", colspec="l" + "c" * len(CHECK))


if "--table-only" in sys.argv:
    write_table(json.loads((RESULTS / "q4b_grid_edge.json").read_text()))
    sys.exit(0)

out = {}
for name, make in [
        ("AdaBoost lr=1.0 depth=3",
         lambda: AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=3),
                                    n_estimators=800, learning_rate=1.0, random_state=SEED)),
        ("AdaBoost lr=1.0 depth=4",
         lambda: AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=4),
                                    n_estimators=800, learning_rate=1.0, random_state=SEED)),
        ("Gradient boosting lr=0.1 depth=4",
         lambda: GradientBoostingClassifier(n_estimators=800, learning_rate=0.1,
                                            max_depth=4, random_state=SEED)),
        ("Gradient boosting lr=0.1 depth=5",
         lambda: GradientBoostingClassifier(n_estimators=800, learning_rate=0.1,
                                            max_depth=5, random_state=SEED))]:
    t = time.time()
    fs = Parallel(n_jobs=2)(delayed(fold)(make, a, b) for a, b in CV.split(X_tr, y_tr))
    out[name] = {str(k): [float(np.mean([f[k] for f in fs])), float(np.std([f[k] for f in fs]))]
                 for k in CHECK}
    print(name, f"{time.time() - t:.0f}s",
          {k: round(v[0], 4) for k, v in out[name].items()}, flush=True)
(RESULTS / "q4b_grid_edge.json").write_text(json.dumps(out, indent=2))
write_table(out)
