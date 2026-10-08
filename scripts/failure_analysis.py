#!/usr/bin/env python3
"""
Step 7b: where does each method fail, and do they fail on the same photos?

Scene properties are measured per crop from the raw bands:
    illum_cv   std/mean of total intensity - how unevenly the crop is lit
    dark_frac  fraction of pixels below half the crop median (cast shadow)
    sky_frac   fraction above the 98th percentile of the whole set (blown sky)
"""
import argparse
import csv, json, os
import numpy as np, cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DS = os.environ.get("THESIS_DATASET", os.path.join(ROOT, "dataset"))
METHODS = ["B1 NDVI-style threshold", "B3 logistic regression"]


def scene_props(path):
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)[..., ::-1].astype(np.float32)
    s = cv2.resize(im, (256, 256), interpolation=cv2.INTER_AREA)
    tot = s.sum(2)
    med = np.median(tot)
    return {"illum_cv": float(tot.std() / (tot.mean() + 1e-6)),
            "dark_frac": float((tot < 0.5 * med).mean()),
            "bright": float(tot.mean() / 3),
            "chrom_r": float((s[..., 0] / (tot + 1e-6)).mean())}


def main():
    global DS
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=DS)
    DS = ap.parse_args().dataset

    base = json.load(open(f"{DS}/baseline_results.json"))["_per_image"]
    rn = json.load(open(f"{DS}/resnet_results_crops.json"))["predictions"]
    rows = list(csv.DictReader(open(f"{DS}/cv_folds.csv")))

    recs = []
    for r in rows:
        tif, lab = r["tif"], r["label"]
        y = 1 if lab == "esca" else 0
        p = scene_props(os.path.join(DS, "crops", lab, tif))
        rec = {"tif": tif, "label": lab, "y": y, **p,
               "t": int(tif[10:12]) * 3600 + int(tif[12:14]) * 60 + int(tif[14:16])}
        for m in METHODS:
            rec[m] = int(base[tif][m] == y)
        rec["R2 ResNet-18"] = int(rn[tif]["pred"] == y)
        recs.append(rec)

    cols = METHODS + ["R2 ResNet-18"]
    print(f"{'method':28s} {'errors':>7s} {'on esca':>8s} {'on healthy':>11s}")
    for m in cols:
        e = [r for r in recs if not r[m]]
        print(f"{m:28s} {len(e):7d} {sum(1 for r in e if r['y']==1):8d} "
              f"{sum(1 for r in e if r['y']==0):11d}")

    print("\n--- scene properties: correct vs wrong (all crops) ---")
    for m in cols:
        ok = np.array([[r["illum_cv"], r["dark_frac"]] for r in recs if r[m]])
        bad = np.array([[r["illum_cv"], r["dark_frac"]] for r in recs if not r[m]])
        print(f"{m:28s} illum_cv {ok[:,0].mean():.3f} vs {bad[:,0].mean():.3f}   "
              f"dark_frac {ok[:,1].mean():.3f} vs {bad[:,1].mean():.3f}")
    print("  (left = correctly classified, right = misclassified)")

    print("\n--- do the methods fail on the SAME photos? ---")
    b1 = {r["tif"] for r in recs if not r["B1 NDVI-style threshold"]}
    r2 = {r["tif"] for r in recs if not r["R2 ResNet-18"]}
    b3 = {r["tif"] for r in recs if not r["B3 logistic regression"]}
    print(f"  B1 errors {len(b1)}, ResNet errors {len(r2)}, shared {len(b1 & r2)}")
    print(f"  fixed by ResNet (B1 wrong, ResNet right): {len(b1 - r2)}")
    print(f"  broken by ResNet (B1 right, ResNet wrong): {len(r2 - b1)}")
    print(f"  B3 errors {len(b3)}, shared with ResNet {len(b3 & r2)}")

    print("\n--- the ResNet's own errors ---")
    for r in sorted((r for r in recs if not r["R2 ResNet-18"]), key=lambda x: -x["dark_frac"]):
        print(f"  {r['tif'][10:23]}  {r['label']:8s} illum_cv {r['illum_cv']:.3f}  "
              f"dark_frac {r['dark_frac']:.3f}  chrom_r {r['chrom_r']:.3f}")

    med = np.median([r["dark_frac"] for r in recs])
    print(f"\n--- accuracy split at median dark_frac ({med:.3f}) ---")
    print(f"{'method':28s} {'low shadow':>11s} {'high shadow':>12s}")
    for m in cols:
        lo = [r[m] for r in recs if r["dark_frac"] <= med]
        hi = [r[m] for r in recs if r["dark_frac"] > med]
        print(f"{m:28s} {np.mean(lo):11.3f} {np.mean(hi):12.3f}")

    with open(f"{DS}/failure_analysis.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(recs[0].keys())); w.writeheader(); w.writerows(recs)
    print(f"\n-> {DS}/failure_analysis.csv")


if __name__ == "__main__":
    main()
