#!/usr/bin/env python3
"""
Step 4: cancel the lighting differences using band ratios.

There was no calibration target, and scene brightness varies ~4x across the
set, so absolute DN cannot be compared between photos. Illumination acts as a
roughly multiplicative factor on all three bands at once, so dividing each
pixel by its own band sum removes it while keeping the spectral shape - which
is where the disease signal lives.

    chromaticity:  r' = R/(R+G+N),  g' = G/(R+G+N),  n' = N/(R+G+N)

Per-BAND normalisation (dividing each band by its own image median) is NOT
used: it would force every image to the same band balance and delete exactly
the signal we are trying to measure.

A validity mask drops the darkest 5% (deep shadow, where ratios are noise) and
the brightest 2% (sky and specular highlights) of pixels by total intensity.

Outputs
    crops_norm/{esca,healthy}/*.tif   chromaticity, 16-bit, max side 1024
    features.csv                      per-crop features for the Step 5 baseline
"""
import argparse, csv, os
import cv2, numpy as np

# Project root = the folder containing this scripts/ directory, so the whole
# Thesis/ folder can be copied anywhere and every default still resolves.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


EPS = 1e-6


def load_bands(path, max_side=None):
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if im is None:
        raise ValueError("unreadable")
    b = im[..., ::-1].astype(np.float32)          # 1=Red, 2=Green, 3=NIR
    if max_side:
        h, w = b.shape[:2]
        if max(h, w) > max_side:
            s = max_side / max(h, w)
            b = cv2.resize(b, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    return b


def valid_mask(b, lo=5, hi=98):
    tot = b.sum(axis=2)
    a, c = np.percentile(tot, (lo, hi))
    return (tot > a) & (tot < c)


def chromaticity(b):
    tot = b.sum(axis=2, keepdims=True) + EPS
    return b / tot


def features(b, m):
    r, g, n = b[..., 0][m], b[..., 1][m], b[..., 2][m]
    c = chromaticity(b)
    cr, cg, cn = c[..., 0][m], c[..., 1][m], c[..., 2][m]
    idx = (n - r) / (n + r + EPS)                 # NDVI-like
    gnd = (n - g) / (n + g + EPS)                 # GNDVI-like
    f = {}
    for name, v in (("chrom_r", cr), ("chrom_g", cg), ("chrom_n", cn),
                    ("index_nr", idx), ("index_ng", gnd),
                    ("ratio_nr", n / (r + EPS)), ("ratio_gr", g / (r + EPS))):
        f[f"{name}_mean"] = float(v.mean())
        f[f"{name}_std"] = float(v.std())
        f[f"{name}_p10"] = float(np.percentile(v, 10))
        f[f"{name}_p90"] = float(np.percentile(v, 90))
    f["brightness_mean"] = float(b[m].mean())     # kept only as a nuisance check
    return f


def cohens_d(a, c):
    a, c = np.asarray(a), np.asarray(c)
    p = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(c) - 1) * c.var(ddof=1))
                / (len(a) + len(c) - 2))
    return abs(a.mean() - c.mean()) / (p + EPS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=os.path.join(ROOT, "dataset"))
    ap.add_argument("--max-side", type=int, default=1024)
    ap.add_argument("--no-write", action="store_true", help="features only")
    args = ap.parse_args()

    crops = os.path.join(args.dataset, "crops")
    out_root = os.path.join(args.dataset, "crops_norm")
    rows = []

    for label in ("esca", "healthy"):
        src = os.path.join(crops, label)
        if not os.path.isdir(src):
            continue
        dst = os.path.join(out_root, label)
        os.makedirs(dst, exist_ok=True)
        files = sorted(f for f in os.listdir(src) if f.endswith(".tif"))
        print(f"{label}: {len(files)} crops")
        for i, f in enumerate(files, 1):
            b = load_bands(os.path.join(src, f), args.max_side)
            m = valid_mask(b)
            if m.sum() < 1000:
                print(f"  {f}: too few valid pixels, skipped")
                continue
            row = {"tif": f, "label": label, "valid_frac": round(float(m.mean()), 4)}
            row.update(features(b, m))
            rows.append(row)
            if not args.no_write:
                c = chromaticity(b)
                # Chromaticity is already in [0,1] by construction, so scale
                # straight to 16-bit. Do NOT rescale by 3 to "use the range":
                # a band fraction routinely exceeds 1/3 (red reaches 0.38 on
                # Esca tissue) and would clip - destroying the very signal the
                # most discriminative feature measures.
                out = c * 65535.0
                cv2.imwrite(os.path.join(dst, f), out.astype(np.uint16)[..., ::-1],
                            [cv2.IMWRITE_TIFF_COMPRESSION, 5])
            if i % 30 == 0 or i == len(files):
                print(f"  {i}/{len(files)}")

    path = os.path.join(args.dataset, "features.csv")
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nfeatures -> {path}  ({len(rows)} crops, {len(rows[0])-3} features)")

    lab = np.array([r["label"] for r in rows])
    print(f"\n{'feature':22s} {'esca':>12s} {'healthy':>12s} {'Cohen d':>9s}")
    scored = []
    for k in rows[0]:
        if k in ("tif", "label", "valid_frac"):
            continue
        v = np.array([r[k] for r in rows])
        d = cohens_d(v[lab == "esca"], v[lab == "healthy"])
        scored.append((d, k, v[lab == "esca"].mean(), v[lab == "healthy"].mean()))
    for d, k, e, h in sorted(scored, reverse=True)[:10]:
        print(f"{k:22s} {e:12.4f} {h:12.4f} {d:9.3f}")
    nuis = [s for s in scored if s[1] == "brightness_mean"][0]
    print(f"\nnuisance check - brightness_mean d = {nuis[0]:.3f} "
          f"(low is good: the classes are not just differently lit)")


if __name__ == "__main__":
    main()
