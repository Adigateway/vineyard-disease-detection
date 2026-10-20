#!/usr/bin/env python3
"""
Step 1: read GPS from the EXIF of Survey3 JPGs and write a points table.

Only JPGs carry GPS; the paired .RAW files have no metadata and are ignored.
A Survey3 without a satellite fix still writes a GPS block, but filled with
zeros, so lat == lon == 0 is treated as "no fix" and reported, not plotted.

MAPIR filenames are YYYY_MMDD_HHMMSS_NNN.JPG, so sorting by name is capture
order. --start picks the first photo of the session; everything from there to
the newest photo is used.

    python extract_gps.py --start 2024_0816_000654_002.JPG
    python extract_gps.py --photos /path/to/sd/DCIM/Photo --start ... --end ...
"""

import argparse
import csv
import os
import sys

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
GPS_IFD = 0x8825


def to_degrees(dms, ref):
    deg = float(dms[0]) + float(dms[1]) / 60 + float(dms[2]) / 3600
    return -deg if ref in ("S", "W") else deg


def read_gps(path):
    """Return dict with lat/lon/alt/time, or None if there is no usable fix."""
    exif = Image.open(path).getexif()
    gps = exif.get_ifd(GPS_IFD)
    if not gps or 2 not in gps or 4 not in gps:
        return None
    lat_ref = str(gps.get(1, "N")).strip("\x00 ") or "N"
    lon_ref = str(gps.get(3, "E")).strip("\x00 ") or "E"
    lat = to_degrees(gps[2], lat_ref)
    lon = to_degrees(gps[4], lon_ref)
    if lat == 0 and lon == 0:
        return None
    alt = float(gps[6]) if 6 in gps else None
    return {"lat": lat, "lon": lon, "alt": alt,
            "timestamp": exif.get(306, "")}  # DateTime


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--photos", default=os.path.join(HERE, "photos"),
                    help="folder with the camera's JPG/RAW files")
    ap.add_argument("--start", help="first JPG to include (inclusive)")
    ap.add_argument("--end", help="last JPG to include (inclusive); default newest")
    ap.add_argument("--out", default=os.path.join(HERE, "output", "field_points.csv"))
    args = ap.parse_args()

    jpgs = sorted(f for f in os.listdir(args.photos)
                  if f.lower().endswith((".jpg", ".jpeg")) and not f.startswith("."))
    if args.start:
        if args.start not in jpgs:
            sys.exit(f"--start {args.start} not found in {args.photos}")
        jpgs = [f for f in jpgs if f >= args.start]
    if args.end:
        jpgs = [f for f in jpgs if f <= args.end]
    if not jpgs:
        sys.exit("no JPGs selected")

    rows, no_fix = [], []
    for f in jpgs:
        g = read_gps(os.path.join(args.photos, f))
        if g is None:
            no_fix.append(f)
        else:
            rows.append({"filename": f, **g})

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["filename", "lat", "lon", "alt", "timestamp"])
        w.writeheader()
        w.writerows(rows)

    print(f"{len(jpgs)} JPGs selected ({jpgs[0]} .. {jpgs[-1]})")
    print(f"{len(rows)} with GPS -> {args.out}")
    if no_fix:
        print(f"{len(no_fix)} without a GPS fix (skipped):")
        for f in no_fix[:20]:
            print("   ", f)
        if len(no_fix) > 20:
            print(f"    ... and {len(no_fix) - 20} more")
    if not rows:
        sys.exit("no photos had a GPS fix - wait for the module's LED to show a lock")


if __name__ == "__main__":
    main()
