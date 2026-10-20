#!/usr/bin/env python3
"""
Does the near-infrared band actually carry information?

The thesis claims a multispectral camera is worth using. The honest test is
not "does the model work" but "would the same model do just as well without
the extra band". This script answers that by training the identical network
twice on the identical folds, once on Red/Green/NIR and once with the NIR
channel withheld, and comparing the two.

Why withhold rather than compare against a separate RGB dataset: a different
dataset would differ in site, cultivar, camera, disease stage and labeller, so
any gap would be unattributable. Withholding a band changes exactly one thing.

Why the input is the RAW crops and not crops_norm: chromaticity divides each
band by the sum of all three, so NIR is baked into the Red and Green channels
and a "visible-only" arm would still be carrying it. Raw crops have no such
leak - channel 2 is the only place NIR appears.

The comparison is paired. Both arms see the same folds (dataset/cv_folds.csv)
and the same seed per fold, so initialisation and augmentation match too; the
NIR channel is the only difference. That makes each (seed, fold) a matched
pair and lets the difference be tested directly rather than by comparing two
noisy means.

    python ablation_nir.py                       # 4 seeds, dup fill, + zero check
    python ablation_nir.py --seeds 0 1           # quicker
    python ablation_nir.py --no-zero-check
"""
import argparse, csv, json, os, time
import numpy as np
import torch
from scipy import stats

from train_resnet import SEED, load_crops, withhold_nir, run_cv, seed_all

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def paired_stats(a, b):
    """a, b: per-(seed,fold) scores for the two arms, same order."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    out = {"n_pairs": len(d), "mean_diff": float(d.mean()),
           "std_diff": float(d.std(ddof=1)) if len(d) > 1 else 0.0,
           "wins": int((d > 0).sum()), "losses": int((d < 0).sum()),
           "ties": int((d == 0).sum())}
    if len(d) > 1 and out["std_diff"] > 0:
        t, p = stats.ttest_rel(a, b)
        out["t"], out["p_value"] = float(t), float(p)
        out["cohens_d"] = float(d.mean() / d.std(ddof=1))   # paired d
        lo, hi = stats.t.interval(0.95, len(d) - 1,
                                  loc=d.mean(), scale=stats.sem(d))
        out["ci95"] = [float(lo), float(hi)]
    return out


def mcnemar(y_true, pred_a, pred_b):
    """Exact McNemar on the images the two arms disagree about."""
    ca, cb = (pred_a == y_true), (pred_b == y_true)
    n01 = int((~ca & cb).sum())     # only B right
    n10 = int((ca & ~cb).sum())     # only A right
    n = n01 + n10
    p = float(stats.binomtest(n10, n, 0.5).pvalue) if n else 1.0
    return {"a_only_correct": n10, "b_only_correct": n01, "p_value": p}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=os.path.join(ROOT, "dataset"))
    ap.add_argument("--input", default="crops", choices=["crops", "crops_norm"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, SEED])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--no-zero-check", action="store_true",
                    help="skip the --fill zero robustness arm")
    args = ap.parse_args()

    if args.input == "crops_norm":
        print("WARNING: chromaticity mixes NIR into every channel; the "
              "visible-only arm is not NIR-free on this input.")

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    folds = list(csv.DictReader(open(os.path.join(args.dataset, "cv_folds.csv"))))
    print(f"device {device} | input {args.input} | seeds {args.seeds} | "
          f"{len(folds)} crops | {len(set(r['fold'] for r in folds))} folds")

    imgs_rgn, labels, names, fold_id = load_crops(args.dataset, args.input, folds)
    arms = {"rgn": imgs_rgn, "rg_dup": withhold_nir(imgs_rgn, "dup")}
    seeds = {"rgn": args.seeds, "rg_dup": args.seeds}
    if not args.no_zero_check:
        arms["rg_zero"] = withhold_nir(imgs_rgn, "zero")
        seeds["rg_zero"] = args.seeds[:2]        # robustness check, fewer seeds
    print("arms: " + ", ".join(f"{k} x{len(seeds[k])}" for k in arms))

    runs, t0 = {}, time.time()
    for arm, X in arms.items():
        for s in seeds[arm]:
            seed_all(s)
            print(f"\n=== {arm}  seed {s} ===", flush=True)
            r = run_cv(X, labels, names, fold_id, device=device,
                       epochs=args.epochs, batch=args.batch, seed=s)
            runs[f"{arm}_s{s}"] = r
            print(f"  -> balanced acc {r['ba_mean']:.3f} +- {r['ba_std']:.3f}"
                  f"   Esca F1 {r['f1_mean']:.3f}   [{time.time()-t0:.0f}s]", flush=True)

    # ---------------------------------------------------------------- report ----
    def pooled(arm):
        return np.array([runs[f"{arm}_s{s}"]["ba_mean"] for s in seeds[arm]])

    print("\n" + "=" * 72)
    print(f"{'arm':10s} {'balanced acc (mean over seeds)':>34s} {'Esca F1':>16s}")
    for arm in arms:
        ba = pooled(arm)
        f1 = np.array([runs[f"{arm}_s{s}"]["f1_mean"] for s in seeds[arm]])
        print(f"{arm:10s} {ba.mean():20.3f} +- {ba.std():5.3f} "
              f"{f1.mean():12.3f} +- {f1.std():5.3f}")

    summary = {"config": {"input": args.input, "seeds": args.seeds,
                          "epochs": args.epochs, "n_crops": len(folds)},
               "arms": {}, "comparisons": {}}
    for arm in arms:
        ba = pooled(arm)
        summary["arms"][arm] = {
            "seeds": seeds[arm],
            "ba_mean": float(ba.mean()), "ba_std_over_seeds": float(ba.std()),
            "ba_per_seed": ba.tolist(),
            "f1_mean": float(np.mean([runs[f'{arm}_s{s}']['f1_mean'] for s in seeds[arm]])),
            "confusion_summed": np.sum([runs[f"{arm}_s{s}"]["confusion"]
                                        for s in seeds[arm]], axis=0).tolist()}

    # paired per-(seed, fold): the tightest comparison available
    for other in [a for a in arms if a != "rgn"]:
        common = [s for s in seeds[other] if s in seeds["rgn"]]
        A = [runs[f"rgn_s{s}"]["ba_folds"][f]
             for s in common for f in range(len(runs[f"rgn_s{s}"]["ba_folds"]))]
        B = [runs[f"{other}_s{s}"]["ba_folds"][f]
             for s in common for f in range(len(runs[f"{other}_s{s}"]["ba_folds"]))]
        st = paired_stats(A, B)

        # majority vote across seeds, then McNemar per image
        y = np.array([1 if r["label"] == "esca" else 0 for r in folds])
        def vote(arm):
            V = np.array([[runs[f"{arm}_s{s}"]["predictions"][n]["pred"]
                           for n in names] for s in common])
            return (V.mean(0) >= 0.5).astype(int)
        mc = mcnemar(y, vote("rgn"), vote(other))

        summary["comparisons"][f"rgn_vs_{other}"] = {"paired_folds": st, "mcnemar": mc}
        print(f"\n--- RGN vs {other}  (paired over {st['n_pairs']} seed x fold) ---")
        print(f"  mean difference in balanced accuracy : {st['mean_diff']:+.3f}")
        if "ci95" in st:
            print(f"  95% CI                               : "
                  f"[{st['ci95'][0]:+.3f}, {st['ci95'][1]:+.3f}]")
            print(f"  paired t-test p                      : {st['p_value']:.4f}")
            print(f"  Cohen's d (paired)                   : {st['cohens_d']:+.2f}")
        print(f"  RGN better in {st['wins']}/{st['n_pairs']} folds, worse in {st['losses']}")
        print(f"  McNemar on majority vote: RGN-only correct {mc['a_only_correct']}, "
              f"{other}-only correct {mc['b_only_correct']}, p={mc['p_value']:.4f}")

    out = os.path.join(args.dataset, "ablation_nir.json")
    with open(out, "w") as fh:
        json.dump({"summary": summary, "runs": runs}, fh, indent=2)
    print(f"\n-> {out}   ({time.time()-t0:.0f}s total)")


if __name__ == "__main__":
    main()
