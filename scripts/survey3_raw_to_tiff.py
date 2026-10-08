"""
Survey3 RAW -> TIFF converter for macOS / Linux / Windows.

Based on MAPIR's official script:
https://github.com/mapircamera/camera-scripts/tree/main/Convert_Survey3_RAW_To_Tiff
The RAW unpacking below is MAPIR's own bit-manipulation, kept as-is.
Changes: runs on Mac, works with NumPy 2, writes linear values directly,
optional metadata copy, and saves quick-look preview PNGs.

Usage:
    python survey3_raw_to_tiff.py  <input_folder>  <output_folder>
    python survey3_raw_to_tiff.py  <input_folder>  <output_folder>  --preview-only

Output:
    <output_folder>/tiff/      16-bit TIFFs, 3 channels (Survey3 RGN: Red, Green, NIR)
    <output_folder>/preview/   8-bit PNGs you can open in Preview
                               (false colour: NIR shown as red, so plants look red)
"""
import os
import sys
import glob
import shutil
import subprocess

import numpy as np
import cv2

WIDTH, HEIGHT = 4000, 3000
RAW_BYTES = WIDTH * HEIGHT * 12 // 8   # 12-bit packed = 18,000,000 bytes


def unpack_survey3_raw(path):
    """MAPIR's unpacking of the 12-bit packed Survey3 RAW into a 3000x4000 Bayer image."""
    data = np.fromfile(path, dtype=np.uint8)
    if data.size != RAW_BYTES:
        raise ValueError(f"unexpected size {data.size} bytes (expected {RAW_BYTES})")
    data = np.unpackbits(data)
    data = data.reshape((data.shape[0] // 4, 4))       # rows of 4 bits (nibbles)

    # swap even and odd nibbles
    temp = data[0::2].copy()
    temp2 = data[1::2].copy()
    data[0::2] = temp2
    data[1::2] = temp

    n = WIDTH * HEIGHT
    zeros = np.zeros((n, 4), dtype=np.uint8)
    packed = np.concatenate([data[0::3], zeros, data[2::3], data[1::3]], axis=1)
    udata = np.packbits(packed.reshape(-1, 1)).tobytes()
    return np.frombuffer(udata, dtype="<u2", count=n).reshape((HEIGHT, WIDTH))


def demosaic(bayer):
    """Bayer -> 3-channel image, in band order 1,2,3 (Survey3 RGN: Red, Green, NIR)."""
    # RG2BGR (not RG2RGB): checked on real Survey3 RGN field photos, where
    # RG2RGB put NIR in band 1. This order gives band1=Red, band2=Green, band3=NIR.
    return cv2.cvtColor(bayer, cv2.COLOR_BAYER_RG2BGR)   # uint16, linear


def save_tiff(img_band_order, path):
    # cv2 treats arrays as BGR, so reverse to store bands 1,2,3 in file order R,G,B
    cv2.imwrite(path, img_band_order[..., ::-1],
                [cv2.IMWRITE_TIFF_COMPRESSION, 5])   # 5 = LZW, lossless


def save_preview(img, path, max_width=1200):
    """Percentile-stretched false-colour PNG: NIR->red, Red->green, Green->blue."""
    small = cv2.resize(img, (max_width, int(max_width * HEIGHT / WIDTH)),
                       interpolation=cv2.INTER_AREA).astype(np.float32)
    out = np.zeros_like(small)
    for c in range(3):
        lo, hi = np.percentile(small[..., c], (2, 98))
        out[..., c] = np.clip((small[..., c] - lo) / max(hi - lo, 1), 0, 1)
    red, green, nir = out[..., 0], out[..., 1], out[..., 2]
    false_colour_rgb = np.dstack([nir, red, green])
    cv2.imwrite(path, (false_colour_rgb[..., ::-1] * 255).astype(np.uint8))


def centre_means(img):
    h, w = img.shape[:2]
    patch = img[h // 3: 2 * h // 3, w // 3: 2 * w // 3].reshape(-1, 3)
    return patch.mean(axis=0)


def copy_metadata(src_jpg, dst_tif):
    exiftool = shutil.which("exiftool")
    if exiftool and src_jpg:
        subprocess.run([exiftool, "-overwrite_original", "-tagsFromFile", src_jpg,
                        "-all:all", dst_tif], capture_output=True)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    preview_only = "--preview-only" in sys.argv
    if len(args) != 2:
        sys.exit("Usage: python survey3_raw_to_tiff.py <input_folder> <output_folder> [--preview-only]")
    in_dir, out_dir = args
    if not os.path.isdir(in_dir):
        sys.exit(f"Input folder not found: {in_dir}")

    tiff_dir = os.path.join(out_dir, "tiff")
    prev_dir = os.path.join(out_dir, "preview")
    if not preview_only:
        os.makedirs(tiff_dir, exist_ok=True)
    os.makedirs(prev_dir, exist_ok=True)

    raws = sorted(glob.glob(os.path.join(in_dir, "*.[rR][aA][wW]")))
    if not raws:
        sys.exit("No .RAW files found in input folder.")
    if not preview_only and not shutil.which("exiftool"):
        print("Note: exiftool not installed -> metadata not copied "
              "(optional: brew install exiftool)\n")

    print(f"Found {len(raws)} RAW files\n")
    print(f"{'file':32s} {'Red':>8s} {'Green':>8s} {'NIR':>8s} {'clipped':>9s}")
    failed = []
    for i, raw_path in enumerate(raws, 1):
        stem = os.path.splitext(os.path.basename(raw_path))[0]
        jpg = next((p for p in glob.glob(os.path.join(in_dir, stem + ".*"))
                    if p.lower().endswith((".jpg", ".jpeg"))), None)
        try:
            bayer = unpack_survey3_raw(raw_path)
            clipped = 100.0 * np.mean(bayer >= 65000)   # 12-bit max = 65520
            img = demosaic(bayer)
            if not preview_only:
                tif_path = os.path.join(tiff_dir, stem + ".tif")
                save_tiff(img, tif_path)
                copy_metadata(jpg, tif_path)
            save_preview(img, os.path.join(prev_dir, stem + ".png"))
            m = centre_means(img)
            flag = "  <-- overexposed" if clipped > 1.0 else ""
            print(f"{stem:32s} {m[0]:8.0f} {m[1]:8.0f} {m[2]:8.0f} {clipped:8.2f}%   [{i}/{len(raws)}]{flag}")
        except Exception as e:
            failed.append(stem)
            print(f"{stem:32s} FAILED: {e}")

    print(f"\nDone. {len(raws) - len(failed)} converted, {len(failed)} failed.")
    if not preview_only:
        print(f"TIFFs:    {tiff_dir}")
    print(f"Previews: {prev_dir}")
    print("\nColumns: raw (uncalibrated) centre-area means, and % of pixels at the sensor "
          "maximum.\nRaw values are NOT reflectance - compare bands only after calibration.")


if __name__ == "__main__":
    main()