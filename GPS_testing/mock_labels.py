#!/usr/bin/env python3
"""
Step 2: give every GPS point a fake Esca/healthy label, in the same columns
the real classifier will produce later (filename, lat, lon, label, p_esca).

Esca appears in patches, so labels are drawn from several infection clusters:
a few points are picked as cluster centres, and each point's chance of being
infected falls off with distance to the nearest centre. A small background
rate adds scattered isolated cases.

    python mock_labels.py                        # 4 clusters, seed 0
    python mock_labels.py --clusters 6 --radius 15 --seed 3
"""

import argparse
import math
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))


def local_metres(lat, lon):
    """Equirectangular projection around the mean point; fine over a vineyard."""
    lat0 = math.radians(lat.mean())
    x = np.radians(lon - lon.mean()) * 6371000 * math.cos(lat0)
    y = np.radians(lat - lat.mean()) * 6371000
    return np.column_stack([x, y])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--points", default=os.path.join(HERE, "output", "field_points.csv"))
    ap.add_argument("--out", default=os.path.join(HERE, "output", "predictions.csv"))
    ap.add_argument("--clusters", type=int, default=4)
    ap.add_argument("--radius", type=float, default=5.0,
                    help="metres at which infection probability has halved")
    ap.add_argument("--background", type=float, default=0.03,
                    help="chance of an isolated infection anywhere")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    df = pd.read_csv(args.points)
    rng = np.random.default_rng(args.seed)
    xy = local_metres(df["lat"].to_numpy(), df["lon"].to_numpy())

    k = min(args.clusters, len(df))
    centres = xy[rng.choice(len(df), size=k, replace=False)]
    d = np.min(np.linalg.norm(xy[:, None, :] - centres[None], axis=2), axis=1)
    p_infect = np.maximum(0.5 ** (d / args.radius), args.background)
    is_esca = rng.random(len(df)) < p_infect

    # A plausible classifier confidence: high for the predicted class, noisy.
    conf = rng.uniform(0.6, 0.98, len(df))
    df["label"] = np.where(is_esca, "esca", "healthy")
    df["p_esca"] = np.where(is_esca, conf, 1 - conf).round(3)
    df["cluster_dist_m"] = d.round(1)
    df.to_csv(args.out, index=False)

    print(f"{is_esca.sum()} / {len(df)} labelled esca "
          f"({k} clusters, radius {args.radius} m, seed {args.seed}) -> {args.out}")


if __name__ == "__main__":
    main()
