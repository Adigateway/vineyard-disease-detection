#!/usr/bin/env python3
"""
Make a synthetic field_points.csv (vines along parallel rows, with ~2.5 m GPS
jitter) so the map can be tested before real photos exist.

    python demo_points.py --lat 49.99 --lon 8.27 --rows 6 --per-row 20
"""

import argparse
import math
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lat", type=float, default=49.9929)
    ap.add_argument("--lon", type=float, default=8.2473)
    ap.add_argument("--rows", type=int, default=6)
    ap.add_argument("--per-row", type=int, default=20)
    ap.add_argument("--row-gap", type=float, default=2.0, help="metres between rows")
    ap.add_argument("--step", type=float, default=4.0, help="metres between photos")
    ap.add_argument("--jitter", type=float, default=2.5, help="GPS error, metres (1 sigma)")
    ap.add_argument("--out", default=os.path.join(HERE, "output", "field_points.csv"))
    args = ap.parse_args()

    rng = np.random.default_rng(0)
    m_lat = 111320
    m_lon = 111320 * math.cos(math.radians(args.lat))
    rows = []
    for r in range(args.rows):
        for i in range(args.per_row):
            x = i * args.step + rng.normal(0, args.jitter)
            y = r * args.row_gap + rng.normal(0, args.jitter)
            rows.append({"filename": f"demo_{r:02d}_{i:03d}.JPG",
                         "lat": args.lat + y / m_lat, "lon": args.lon + x / m_lon,
                         "alt": None, "timestamp": ""})
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"{len(rows)} synthetic points -> {args.out}")


if __name__ == "__main__":
    main()
