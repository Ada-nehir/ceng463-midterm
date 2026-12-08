"""Question 5 (e) - the single final evaluation on the untouched Adult test set.

Reads results/q5_frozen.json (written by q5_selection.py), checks that the
split and the code it was frozen with are unchanged, refits the frozen
candidates on the training partition exactly as before, and evaluates every
candidate ONCE on the test partition. Nothing here feeds back into any choice.

Refuses to run a second time (results/q5_test.json exists) unless --rerun is
given. All models are seeded, so a rerun should reproduce the same numbers;
for the report the script was run exactly once.
    python src/q5_final_test.py
"""
from __future__ import annotations

import hashlib
import json
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_recall_fscore_support, roc_auc_score)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (RESULTS, ROOT, SEED, SPLIT_PATH, TABLES, build_candidates, get_xy,
                    latex_escape, load_split_frames, to_latex_table)

warnings.filterwarnings("ignore")
OUT = RESULTS / "q5_test.json"
if OUT.exists() and "--rerun" not in sys.argv:
    sys.exit("q5_test.json already exists: the test set has been evaluated. "
             "Use --rerun only to reproduce the evaluation.")

frozen = json.loads((RESULTS / "q5_frozen.json").read_text())


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


assert sha(SPLIT_PATH) == frozen["hashes"]["splits.csv"], "split changed after freezing"
assert sha(ROOT / "src" / "common.py") == frozen["hashes"]["common.py"], "common.py changed"
CAND = build_candidates()
assert set(CAND) == set(frozen["candidates"]), "candidate set changed"
for n, (_, thr, _) in CAND.items():
    assert thr == frozen["candidates"][n]["threshold"], f"threshold of {n} changed"

fr = load_split_frames()
X_tr, y_tr = get_xy(fr["train"])
X_va, y_va = get_xy(fr["val"])
X_te, y_te = get_xy(fr["test"])          # first and only use of the test labels

res, proba = {}, {}
for n, (est, thr, fam) in CAND.items():
    m = clone(est).fit(X_tr, y_tr)
    p = m.predict_proba(X_te)[:, 1]
    proba[n] = p
    yhat = (p >= thr).astype(int)
    pr, rc, f1, _ = precision_recall_fscore_support(y_te, yhat, labels=[0, 1])
    pv = m.predict_proba(X_va)[:, 1]
    res[n] = {"pr_auc": float(average_precision_score(y_te, p)),
              "roc_auc": float(roc_auc_score(y_te, p)),
              "f1_macro": float(f1_score(y_te, yhat, average="macro")),
              "accuracy": float(accuracy_score(y_te, yhat)),
              "precision": pr.tolist(), "recall": rc.tolist(), "f1": f1.tolist(),
              "cm": confusion_matrix(y_te, yhat).tolist(),
              "val_pr_auc": float(average_precision_score(y_va, pv)),
              "val_f1_macro": float(f1_score(y_va, (pv >= thr).astype(int), average="macro"))}

# 95% bootstrap intervals on the test set (row = sampling unit, B = 2000)
B = 2000
rs = np.random.default_rng(SEED)
idx = [rs.integers(0, len(y_te), len(y_te)) for _ in range(B)]
for n in CAND:
    thr = CAND[n][1]
    ap = [average_precision_score(y_te[i], proba[n][i]) for i in idx]
    f1 = [f1_score(y_te[i], (proba[n][i] >= thr).astype(int), average="macro") for i in idx]
    res[n]["pr_auc_ci"] = [float(np.percentile(ap, 2.5)), float(np.percentile(ap, 97.5))]
    res[n]["f1_ci"] = [float(np.percentile(f1, 2.5)), float(np.percentile(f1, 97.5))]
A, Bm = frozen["comparison_pair_for_test"]
d_ap = [average_precision_score(y_te[i], proba[A][i]) - average_precision_score(y_te[i], proba[Bm][i])
        for i in idx]
d_f1 = [f1_score(y_te[i], (proba[A][i] >= CAND[A][1]).astype(int), average="macro")
        - f1_score(y_te[i], (proba[Bm][i] >= CAND[Bm][1]).astype(int), average="macro") for i in idx]
pair = {"pair": [A, Bm],
        "pr_auc": [res[A]["pr_auc"] - res[Bm]["pr_auc"], float(np.percentile(d_ap, 2.5)),
                   float(np.percentile(d_ap, 97.5))],
        "f1_macro": [res[A]["f1_macro"] - res[Bm]["f1_macro"], float(np.percentile(d_f1, 2.5)),
                     float(np.percentile(d_f1, 97.5))]}

sel = frozen["selected_model"]
rows = []
for n in CAND:
    r = res[n]
    rows.append({"Model": n + (" (selected)" if n == sel else ""),
                 "$t^*$": f"{CAND[n][1]:.2f}",
                 "PR-AUC [95\\% CI]": f"{r['pr_auc']:.4f} [{r['pr_auc_ci'][0]:.3f}, {r['pr_auc_ci'][1]:.3f}]",
                 "ROC-AUC": f"{r['roc_auc']:.4f}",
                 "Macro-F1 [95\\% CI]": f"{r['f1_macro']:.4f} [{r['f1_ci'][0]:.3f}, {r['f1_ci'][1]:.3f}]",
                 "Accuracy": f"{r['accuracy']:.4f}",
                 "Recall $>$50K": f"{r['recall'][1]:.3f}",
                 "Prec. $>$50K": f"{r['precision'][1]:.3f}",
                 "Val.$\\to$test $\\Delta$PR-AUC": f"{r['pr_auc'] - r['val_pr_auc']:+.4f}"})
df = pd.DataFrame(rows)
df.to_csv(TABLES / "q5_test.csv", index=False)
d = df.copy()
d["Model"] = d["Model"].map(latex_escape)
to_latex_table(d, TABLES / "q5_test.tex",
               colspec=r">{\raggedright\arraybackslash}p{3.1cm}cccccccc", escape=False)

OUT.write_text(json.dumps({"evaluated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                           "n_test": int(len(y_te)), "n_test_pos": int(y_te.sum()),
                           "selected_model": sel, "results": res, "paired": pair,
                           "frozen_file_sha256": sha(RESULTS / "q5_frozen.json")}, indent=2))
print(json.dumps({"selected": sel, **{n: {k: round(v, 4) for k, v in r.items()
                                          if isinstance(v, float)} for n, r in res.items()},
                  "paired": pair}, indent=1))
