#!/usr/bin/env python3
"""
The same NIR question, asked of the simple classifiers instead of the network.

ablation_nir.py withholds NIR from the ResNet. This script withholds it from
the band-statistics baselines, which matters for two reasons: the registration
document promises the comparison for the baseline as well, and a finding that
holds for both a 37-feature logistic regression and a fine-tuned CNN is much
harder to explain away as an artefact of one model.

Two things have to be handled carefully or the "visible-only" arm is not
actually NIR-free:

  1. Chromaticity divides each band by the sum of ALL bands, so chrom_r from
     features.csv still contains NIR. The visible arm therefore recomputes
     chromaticity as R/(R+G), from the raw crops.
  2. valid_mask() picks pixels by total brightness across all three bands, so
     even the choice of WHICH pixels to measure leaks NIR. Each arm builds its
     mask from its own bands only.

Both arms are built by one symmetric recipe, so neither is handicapped by
having features the other lacks:

    for every band        : chromaticity        mean/std/p10/p90
    for every band pair   : normalised difference and ratio, same four stats
    plus                  : overall brightness

    3 bands -> 37 features    2 bands -> 17 features

Reported twice:
  * on dataset/cv_folds.csv, the same folds as every other result, so the
    numbers sit beside the ResNet's
  * repeated grouped CV (5 fold-seeds x 5 folds = 25 paired folds) purely to
    give the significance test enough pairs to mean anything

    python ablation_nir_features.py
"""
import argparse, csv, json, os
import numpy as np
from scipy import stats
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import balanced_accuracy_score, f1_score, confusion_matrix

from normalize_bands import load_bands, EPS
from baseline import best_threshold, SAME_VINE

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEED = 42
BAND_NAMES = {3: ("r", "g", "n"), 2: ("r", "g")}


def arm_features(b, keep):
    """Band statistics from `keep` channels only, by the symmetric recipe."""
    bands = b[..., list(keep)]
    tot = bands.sum(axis=2)
    lo, hi = np.percentile(tot, (5, 98))
    m = (tot > lo) & (tot < hi)                  # mask from THESE bands only
    if m.sum() < 100:                            # degenerate crop, take all
        m = np.ones(tot.shape, bool)

    names = BAND_NAMES[len(keep)]
    chrom = bands / (tot[..., None] + EPS)
    f = {}

    def stats4(tag, v):
        f[f"{tag}_mean"] = float(v.mean()); f[f"{tag}_std"] = float(v.std())
        f[f"{tag}_p10"] = float(np.percentile(v, 10))
        f[f"{tag}_p90"] = float(np.percentile(v, 90))

    for i, nm in enumerate(names):
        stats4(f"chrom_{nm}", chrom[..., i][m])
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, c = bands[..., i][m], bands[..., j][m]
            stats4(f"index_{names[i]}{names[j]}", (c - a) / (c + a + EPS))
            stats4(f"ratio_{names[j]}{names[i]}", c / (a + EPS))
    f["brightness_mean"] = float(bands[m].mean())
    return f


def evaluate(X, y, groups, splits, pre_i, seed=SEED):
    """B1 fixed-index threshold, B2 best-feature threshold, logreg, RF."""
    out = {k: {"ba": [], "f1": [], "cm": np.zeros((2, 2), int)}
           for k in ("threshold_fixed", "threshold_best", "logreg", "rf")}
    for tr, te in splits:
        t, s = best_threshold(X[tr, pre_i], y[tr])
        preds = {"threshold_fixed": ((X[te, pre_i] * s) >= (t * s)).astype(int)}

        sc = []
        for j in range(X.shape[1]):
            tj, sj = best_threshold(X[tr, j], y[tr])
            sc.append((balanced_accuracy_score(
                y[tr], ((X[tr, j] * sj) >= (tj * sj)).astype(int)), j, tj, sj))
        _, j, tj, sj = max(sc)
        preds["threshold_best"] = ((X[te, j] * sj) >= (tj * sj)).astype(int)

        lr = make_pipeline(StandardScaler(),
                           LogisticRegression(max_iter=2000, class_weight="balanced",
                                              random_state=seed))
        lr.fit(X[tr], y[tr]); preds["logreg"] = lr.predict(X[te])
        rf = RandomForestClassifier(n_estimators=500, class_weight="balanced",
                                    random_state=seed, n_jobs=-1)
        rf.fit(X[tr], y[tr]); preds["rf"] = rf.predict(X[te])

        for k, p in preds.items():
            out[k]["ba"].append(balanced_accuracy_score(y[te], p))
            out[k]["f1"].append(f1_score(y[te], p, zero_division=0))
            out[k]["cm"] += confusion_matrix(y[te], p, labels=[0, 1])
    return out


def paired(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    r = {"n_pairs": len(d), "mean_diff": float(d.mean()),
         "wins": int((d > 0).sum()), "losses": int((d < 0).sum())}
    if len(d) > 1 and d.std(ddof=1) > 0:
        t, p = stats.ttest_rel(a, b)
        r["p_value"] = float(p); r["cohens_d"] = float(d.mean() / d.std(ddof=1))
        lo, hi = stats.t.interval(0.95, len(d) - 1, loc=d.mean(), scale=stats.sem(d))
        r["ci95"] = [float(lo), float(hi)]
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=os.path.join(ROOT, "dataset"))
    ap.add_argument("--max-side", type=int, default=1024)
    ap.add_argument("--repeats", type=int, default=5)
    args = ap.parse_args()

    folds = list(csv.DictReader(open(os.path.join(args.dataset, "cv_folds.csv"))))
    print(f"{len(folds)} crops, recomputing features for both arms "
          f"(max side {args.max_side})...")

    rows_full, rows_vis = [], []
    for i, r in enumerate(folds):
        b = load_bands(os.path.join(args.dataset, "crops", r["label"], r["tif"]),
                       args.max_side)
        rows_full.append(arm_features(b, (0, 1, 2)))
        rows_vis.append(arm_features(b, (0, 1)))
        if (i + 1) % 40 == 0:
            print(f"  {i+1}/{len(folds)}", flush=True)

    y = np.array([1 if r["label"] == "esca" else 0 for r in folds])
    ids = [r["tif"] for r in folds]
    groups = np.arange(len(folds))
    burst = [i for i, t in enumerate(ids) if t.startswith(SAME_VINE)]
    for i in burst[1:]:
        groups[i] = groups[burst[0]]

    arms = {}
    for nm, rws, pre in (("rgn", rows_full, "index_rn_mean"),
                         ("rg", rows_vis, "index_rg_mean")):
        names = list(rws[0])
        arms[nm] = {"names": names, "pre": names.index(pre),
                    "X": np.array([[rw[k] for k in names] for rw in rws])}
        print(f"  arm {nm}: {len(names)} features, fixed index = {pre}")

    # ---- primary: the shared folds from cv_folds.csv ------------------------
    fid = np.array([int(r["fold"]) for r in folds])
    shared = [(np.where(fid != f)[0], np.where(fid == f)[0]) for f in sorted(set(fid))]
    primary = {nm: evaluate(a["X"], y, groups, shared, a["pre"])
               for nm, a in arms.items()}

    print(f"\n{'=' * 72}\nPrimary - the same folds as the ResNet results\n")
    print(f"{'method':18s} {'RGN (3 band)':>22s} {'RG (visible)':>22s} {'diff':>9s}")
    for k in primary["rgn"]:
        a, b = np.array(primary["rgn"][k]["ba"]), np.array(primary["rg"][k]["ba"])
        print(f"{k:18s} {a.mean():12.3f} +- {a.std():5.3f} "
              f"{b.mean():12.3f} +- {b.std():5.3f} {a.mean()-b.mean():+9.3f}")

    # ---- repeated CV, for the significance test -----------------------------
    print(f"\nRepeated grouped CV ({args.repeats} fold-seeds x 5 folds) "
          f"for the paired test...")
    rep = {nm: {k: [] for k in primary["rgn"]} for nm in arms}
    for rs in range(args.repeats):
        skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=100 + rs)
        sp = list(skf.split(arms["rgn"]["X"], y, groups))
        for nm, a in arms.items():
            res = evaluate(a["X"], y, groups, sp, a["pre"])
            for k in res:
                rep[nm][k].extend(res[k]["ba"])
        print(f"  seed {100+rs} done", flush=True)

    out = {"config": {"max_side": args.max_side, "repeats": args.repeats,
                      "n_crops": len(folds),
                      "n_features": {nm: len(a["names"]) for nm, a in arms.items()}},
           "primary": {}, "repeated": {}}
    for nm in arms:
        out["primary"][nm] = {k: {"ba_mean": float(np.mean(v["ba"])),
                                  "ba_std": float(np.std(v["ba"])),
                                  "ba_folds": [float(x) for x in v["ba"]],
                                  "f1_mean": float(np.mean(v["f1"])),
                                  "confusion": v["cm"].tolist()}
                              for k, v in primary[nm].items()}
        out["repeated"][nm] = {k: {"ba_mean": float(np.mean(v)),
                                   "ba_std": float(np.std(v))}
                               for k, v in rep[nm].items()}

    print(f"\n{'=' * 72}\nRGN minus RG, paired over {len(rep['rgn']['logreg'])} folds\n")
    print(f"{'method':18s} {'RGN':>8s} {'RG':>8s} {'diff':>8s} {'95% CI':>18s} "
          f"{'p':>8s} {'d':>7s}")
    out["comparisons"] = {}
    for k in rep["rgn"]:
        A, B = rep["rgn"][k], rep["rg"][k]
        st = paired(A, B)
        out["comparisons"][k] = st
        ci = f"[{st['ci95'][0]:+.3f},{st['ci95'][1]:+.3f}]" if "ci95" in st else "-"
        print(f"{k:18s} {np.mean(A):8.3f} {np.mean(B):8.3f} "
              f"{st['mean_diff']:+8.3f} {ci:>18s} "
              f"{st.get('p_value', float('nan')):8.4f} "
              f"{st.get('cohens_d', float('nan')):+7.2f}")

    p = os.path.join(args.dataset, "ablation_nir_features.json")
    with open(p, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\n-> {p}")


if __name__ == "__main__":
    main()
