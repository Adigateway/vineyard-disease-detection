#!/usr/bin/env python3
"""
Step 2: convert every RAW in the dataset to a 16-bit 3-band TIFF.

The unpacking/demosaic is imported from the user's survey3_raw_to_tiff.py
(MAPIR's own bit manipulation) rather than reimplemented, so there is one
copy of that logic.

TIFFs are named after the paired JPG, not the RAW, because every label and
manifest row in this project is keyed on the JPG name. The RAW and its JPG
have different stems (the RAW is sequence N-1), so converting RAW-by-RAW and
keeping RAW names would silently break the join to the labels.

Band order in the written file is 1=Red, 2=Green, 3=NIR (Survey3 RGN).
Values are linear 16-bit sensor DN, NOT reflectance.

    python convert_to_tiff.py [--classes esca healthy] [--limit N]
"""

import argparse
import csv
import importlib.util
import os
import sys

import numpy as np

# Project root = the folder containing this scripts/ directory, so the whole
# Thesis/ folder can be copied anywhere and every default still resolves.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# The MAPIR unpacking script now ships inside scripts/ so the project is
# self-contained; the old external location is kept as a fallback.
CONVERTER = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                         "survey3_raw_to_tiff.py")


def load_converter(path):
    spec = importlib.util.spec_from_file_location("survey3", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=os.path.join(ROOT, "dataset"))
    ap.add_argument("--converter", default=CONVERTER)
    ap.add_argument("--classes", nargs="+", default=["esca", "healthy"])
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    if not os.path.exists(args.converter):
        sys.exit(f"converter not found: {args.converter}")
    s3 = load_converter(args.converter)

    with open(os.path.join(args.dataset, "manifest.csv")) as fh:
        rows = list(csv.DictReader(fh))
    # The manifest covers every photo from the original split, including ones
    # later moved to setaside_triples/ or excluded/. Only convert what is
    # actually sitting in the class folder now.
    pairing = {r["jpg"]: r["raw"] for r in rows}
    by_label = {}
    for label in args.classes:
        d = os.path.join(args.dataset, label)
        present = sorted(n for n in os.listdir(d) if n.endswith(".JPG"))
        by_label[label] = [{"jpg": n, "raw": pairing.get(n, "")} for n in present]

    log = []
    for label in args.classes:
        items = [r for r in by_label.get(label, []) if r["raw"]]
        skipped = [r for r in by_label.get(label, []) if not r["raw"]]
        if args.limit:
            items = items[:args.limit]
        out_dir = os.path.join(args.dataset, "tiff", label)
        os.makedirs(out_dir, exist_ok=True)

        # Prune TIFFs whose source photo is no longer in this class folder --
        # e.g. because de-duplication moved it to setaside_triples/. Without
        # this, a stale TIFF would still be cropped and trained on.
        keep = {os.path.splitext(r["jpg"])[0] + ".tif" for r in by_label.get(label, [])}
        stale = [f for f in os.listdir(out_dir)
                 if f.endswith(".tif") and f not in keep]
        for f in stale:
            os.remove(os.path.join(out_dir, f))
            for mode in ("cir", "natural", "index"):
                pv = os.path.join(args.dataset, "tiff", f"preview_{mode}", label,
                                  f[:-4] + ".jpg")
                if os.path.exists(pv):
                    os.remove(pv)
        if stale:
            print(f"  pruned {len(stale)} TIFF(s) no longer in {label}/")

        print(f"\n=== {label}: {len(items)} RAWs -> {out_dir} ===")
        if skipped:
            print(f"  skipping {len(skipped)} JPG(s) with no RAW: "
                  + ", ".join(r["jpg"] for r in skipped))

        for i, r in enumerate(items, 1):
            stem = os.path.splitext(r["jpg"])[0]
            dst = os.path.join(out_dir, stem + ".tif")
            if os.path.exists(dst):
                continue
            src = os.path.join(args.dataset, label, r["raw"])
            try:
                bayer = s3.unpack_survey3_raw(src)
                clipped = 100.0 * float(np.mean(bayer >= 65000))
                img = s3.demosaic(bayer)          # band order 1,2,3 = R,G,NIR
                s3.save_tiff(img, dst)
                s3.copy_metadata(os.path.join(args.dataset, label, r["jpg"]), dst)
                m = s3.centre_means(img)
                log.append({"label": label, "jpg": r["jpg"], "raw": r["raw"],
                            "tif": stem + ".tif", "red": round(float(m[0]), 1),
                            "green": round(float(m[1]), 1), "nir": round(float(m[2]), 1),
                            "clipped_pct": round(clipped, 3)})
                if clipped > 1.0:
                    print(f"  [{i}/{len(items)}] {stem}  OVEREXPOSED {clipped:.1f}%")
                elif i % 20 == 0 or i == len(items):
                    print(f"  [{i}/{len(items)}] {stem}")
            except Exception as e:
                print(f"  [{i}/{len(items)}] {stem}  FAILED: {e}")

    if log:
        p = os.path.join(args.dataset, "tiff", "conversion_stats.csv")
        with open(p, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(log[0].keys()))
            w.writeheader()
            w.writerows(log)
        print(f"\nConverted {len(log)} TIFFs. Stats: {p}")
        over = [r for r in log if r["clipped_pct"] > 1.0]
        print(f"Overexposed (>1% of pixels at sensor max): {len(over)}")


if __name__ == "__main__":
    main()
