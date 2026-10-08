#!/usr/bin/env python3
"""
Render human-viewable previews from the 16-bit linear TIFFs.

The TIFFs are measurement files: linear sensor DN, band 3 = NIR. A normal
image viewer applies no gamma and puts NIR in the blue slot, which is why they
look dark and green. That is correct for data and useless for looking at.

This writes 8-bit JPEGs for inspection and for the cropping step. Previews are
for human eyes ONLY - always crop and train from the TIFFs, never from these.

  --mode cir      NIR->red, Red->green, Green->blue (vegetation pink, default)
  --mode natural  Red->red, Green->green, NIR->blue
  --mode index    (NIR-Red)/(NIR+Red) heat map
"""
import argparse, os, sys
import numpy as np, cv2

# Project root = the folder containing this scripts/ directory, so the whole
# Thesis/ folder can be copied anywhere and every default still resolves.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))



def stretch(x, lo=2, hi=98):
    a, c = np.percentile(x, (lo, hi))
    return np.clip((x - a) / max(c - a, 1e-6), 0, 1)


def render(path, mode, width):
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if im is None:
        raise ValueError("unreadable")
    h, w = im.shape[:2]
    b = cv2.resize(im[..., ::-1], (width, round(width * h / w)),
                   interpolation=cv2.INTER_AREA).astype(np.float32)
    r, g, n = b[..., 0], b[..., 1], b[..., 2]
    if mode == "index":
        idx = (n - r) / (n + r + 1e-6)
        q = np.clip((idx - np.percentile(idx, 2)) /
                    (np.percentile(idx, 98) - np.percentile(idx, 2) + 1e-6), 0, 1)
        return cv2.applyColorMap((q * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS)
    trio = [n, r, g] if mode == "cir" else [r, g, n]
    rgb = np.dstack([stretch(c) for c in trio]) ** (1 / 2.2)
    return (np.clip(rgb, 0, 1) * 255).astype(np.uint8)[..., ::-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiff", default=os.path.join(ROOT, "dataset", "tiff"))
    ap.add_argument("--mode", default="cir", choices=["cir", "natural", "index"])
    ap.add_argument("--width", type=int, default=1400)
    args = ap.parse_args()

    total = 0
    for label in ("esca", "healthy"):
        src = os.path.join(args.tiff, label)
        if not os.path.isdir(src):
            continue
        dst = os.path.join(args.tiff, f"preview_{args.mode}", label)
        os.makedirs(dst, exist_ok=True)
        tifs = sorted(f for f in os.listdir(src) if f.endswith(".tif"))
        for i, f in enumerate(tifs, 1):
            out = os.path.join(dst, f[:-4] + ".jpg")
            if os.path.exists(out):
                continue
            try:
                cv2.imwrite(out, render(os.path.join(src, f), args.mode, args.width),
                            [cv2.IMWRITE_JPEG_QUALITY, 90])
                total += 1
            except Exception as e:
                print(f"  {f} FAILED: {e}")
            if i % 40 == 0 or i == len(tifs):
                print(f"  {label}: {i}/{len(tifs)}")
    print(f"\nWrote {total} previews to {args.tiff}/preview_{args.mode}/")
    print("These are for looking at only - crop and train from the TIFFs.")


if __name__ == "__main__":
    main()
