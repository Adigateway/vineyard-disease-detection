#!/usr/bin/env python3
"""
Step 5: the simple baseline, to compare the ResNet against.

Four methods, all scored with the SAME 5-fold split:

  B1  NDVI-style threshold   - a single pre-specified band index, threshold
                               fitted on the training folds. This is what a
                               hardcoded approach would do, and is the honest
                               comparison point for the thesis.
  B2  best-feature threshold - same, but the feature is chosen on the training
                               folds too. Stronger, still a single threshold.
  B3  logistic regression    - on all 29 band statistics.
  B4  random forest          - on all 29 band statistics.

Folds are written to dataset/cv_folds.csv so Step 6 trains the ResNet on
exactly the same split. Without that the comparison is meaningless.

Grouping: the two Esca photos from the 004521_152 burst are the same vine and
share a fold, so one leaf can never sit in train and test at once.
"""
import argparse, csv, json, os
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import balanced_accuracy_score, f1_score, confusion_matrix

# Project root = the folder containing this scripts/ directory, so the whole
# Thesis/ folder can be copied anywhere and every default still resolves.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


SAME_VINE = ("2024_0816_004553_154", "2024_0816_004634_164")
PRESPECIFIED = "index_nr_mean"          # the NDVI-style index, fixed in advance
SEED = 42


def best_threshold(v, y):
    """Threshold and direction maximising balanced accuracy on (v, y)."""
    best = (-1.0, 0.0, 1)
    for t in np.unique(v):
        for s in (1, -1):
            pred = ((v * s) >= (t * s)).astype(int)
            ba = balanced_accuracy_score(y, pred)
            if ba > best[0]:
                best = (ba, t, s)
    return best[1], best[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=os.path.join(ROOT, "dataset"))
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()

    rows = list(csv.DictReader(open(os.path.join(args.dataset, "features.csv"))))
    feat_names = [k for k in rows[0] if k not in ("tif", "label", "valid_frac")]
    X = np.array([[float(r[k]) for k in feat_names] for r in rows])
    y = np.array([1 if r["label"] == "esca" else 0 for r in rows])
    ids = [r["tif"] for r in rows]

    # each photo is its own group, except the known same-vine burst pair
    groups = np.arange(len(rows))
    burst = [i for i, t in enumerate(ids) if t.startswith(SAME_VINE)]
    for i in burst[1:]:
        groups[i] = groups[burst[0]]

    print(f"{len(rows)} crops: {y.sum()} esca, {len(y)-y.sum()} healthy")
    print(f"{len(feat_names)} features, {args.folds}-fold stratified grouped CV\n")

    skf = StratifiedGroupKFold(n_splits=args.folds, shuffle=True, random_state=SEED)
    splits = list(skf.split(X, y, groups))

    with open(os.path.join(args.dataset, "cv_folds.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["tif", "label", "fold"])
        for f, (_, te) in enumerate(splits):
            for i in te:
                w.writerow([ids[i], rows[i]["label"], f])

    methods = {"B1 NDVI-style threshold": None, "B2 best-feature threshold": None,
               "B3 logistic regression": None, "B4 random forest": None}
    per_image = {}
    results = {k: {"ba": [], "f1": [], "cm": np.zeros((2, 2), int)} for k in methods}
    chosen = []

    pre_i = feat_names.index(PRESPECIFIED)
    for f, (tr, te) in enumerate(splits):
        # B1 - fixed feature, threshold from train only
        t, s = best_threshold(X[tr, pre_i], y[tr])
        preds = {"B1 NDVI-style threshold": ((X[te, pre_i] * s) >= (t * s)).astype(int)}

        # B2 - pick the feature on train, then threshold on train
        scores = []
        for j in range(X.shape[1]):
            tj, sj = best_threshold(X[tr, j], y[tr])
            scores.append((balanced_accuracy_score(y[tr], ((X[tr, j]*sj) >= (tj*sj)).astype(int)), j, tj, sj))
        _, j, tj, sj = max(scores)
        chosen.append(feat_names[j])
        preds["B2 best-feature threshold"] = ((X[te, j] * sj) >= (tj * sj)).astype(int)

        # B3 / B4
        lr = make_pipeline(StandardScaler(),
                           LogisticRegression(max_iter=2000, class_weight="balanced",
                                              random_state=SEED))
        lr.fit(X[tr], y[tr]); preds["B3 logistic regression"] = lr.predict(X[te])
        rf = RandomForestClassifier(n_estimators=500, class_weight="balanced",
                                    random_state=SEED, n_jobs=-1)
        rf.fit(X[tr], y[tr]); preds["B4 random forest"] = rf.predict(X[te])

        for k, p in preds.items():
            for ii, idx in enumerate(te):
                per_image.setdefault(ids[idx], {"label": rows[idx]["label"],
                                                "fold": f})[k] = int(p[ii])
        for k, p in preds.items():
            results[k]["ba"].append(balanced_accuracy_score(y[te], p))
            results[k]["f1"].append(f1_score(y[te], p, zero_division=0))
            results[k]["cm"] += confusion_matrix(y[te], p, labels=[0, 1])

    print(f"{'method':28s} {'balanced acc':>18s} {'Esca F1':>18s}")
    for k in methods:
        ba, f1 = np.array(results[k]["ba"]), np.array(results[k]["f1"])
        print(f"{k:28s} {ba.mean():8.3f} +- {ba.std():5.3f} {f1.mean():8.3f} +- {f1.std():5.3f}")

    print(f"\nB2 picked per fold: {chosen}")
    print("\npooled confusion matrices (rows = true healthy/esca, cols = predicted):")
    for k in methods:
        cm = results[k]["cm"]
        print(f"  {k}\n     healthy [{cm[0,0]:3d} {cm[0,1]:3d}]\n     esca    [{cm[1,0]:3d} {cm[1,1]:3d}]")

    out = {k: {"ba_mean": float(np.mean(v["ba"])), "ba_std": float(np.std(v["ba"])),
               "f1_mean": float(np.mean(v["f1"])), "f1_std": float(np.std(v["f1"])),
               "ba_folds": [float(x) for x in v["ba"]],
               "f1_folds": [float(x) for x in v["f1"]],
               "confusion": v["cm"].tolist()} for k, v in results.items()}
    out["_per_image"] = per_image
    with open(os.path.join(args.dataset, "baseline_results.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nfolds  -> {args.dataset}/cv_folds.csv   (Step 6 must reuse these)")
    print(f"results-> {args.dataset}/baseline_results.json")


if __name__ == "__main__":
    main()
