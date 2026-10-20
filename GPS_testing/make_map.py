#!/usr/bin/env python3
"""
Step 3: draw the infection map as a single self-contained HTML file.

Layers (toggle top-right):
  - Photos:   one dot per photo, red = esca, green = healthy; click for the
              thumbnail, filename and p_esca
  - Heatmap:  density of esca detections
  - Grid:     square cells coloured by % of photos in the cell that are esca;
              more honest than single dots given ~2-3 m GPS error

    python make_map.py
    python make_map.py --cell 8 --no-thumbs
"""

import argparse
import base64
import io
import math
import os

import folium
import pandas as pd
from folium.plugins import HeatMap
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
SATELLITE = ("https://server.arcgisonline.com/ArcGIS/rest/services/"
             "World_Imagery/MapServer/tile/{z}/{y}/{x}")


def thumbnail(path, width=220):
    if not os.path.exists(path):
        return ""
    im = Image.open(path).convert("RGB")
    im.thumbnail((width, width))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=70)
    return f'<img src="data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode()}" width="{im.width}"><br>'


def grid_layer(df, cell_m):
    lat0 = df["lat"].mean()
    dlat = cell_m / 111320
    dlon = cell_m / (111320 * math.cos(math.radians(lat0)))
    df = df.assign(gy=(df["lat"] // dlat).astype(int), gx=(df["lon"] // dlon).astype(int))
    layer = folium.FeatureGroup(name=f"Grid ({cell_m:g} m, % esca)", show=False)
    for (gy, gx), g in df.groupby(["gy", "gx"]):
        frac = (g["label"] == "esca").mean()
        colour = "#2e7d32" if frac == 0 else "#f9a825" if frac < 0.34 else \
                 "#ef6c00" if frac < 0.67 else "#c62828"
        folium.Rectangle(
            bounds=[[gy * dlat, gx * dlon], [(gy + 1) * dlat, (gx + 1) * dlon]],
            color=colour, weight=1, fill=True, fill_color=colour, fill_opacity=0.45,
            tooltip=f"{frac:.0%} esca ({(g['label'] == 'esca').sum()}/{len(g)} photos)",
        ).add_to(layer)
    return layer


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions", default=os.path.join(HERE, "output", "predictions.csv"))
    ap.add_argument("--photos", default=os.path.join(HERE, "photos"))
    ap.add_argument("--out", default=os.path.join(HERE, "output", "infection_map.html"))
    ap.add_argument("--cell", type=float, default=5.0, help="grid cell size in metres")
    ap.add_argument("--no-thumbs", action="store_true", help="skip embedding photo thumbnails")
    args = ap.parse_args()

    df = pd.read_csv(args.predictions)
    m = folium.Map(location=[df["lat"].mean(), df["lon"].mean()],
                   zoom_start=19, max_zoom=22, tiles=None)
    folium.TileLayer(SATELLITE, attr="Esri World Imagery", name="Satellite",
                     max_zoom=22, max_native_zoom=19).add_to(m)
    folium.TileLayer("OpenStreetMap", name="Street map", max_zoom=22, show=False,
                     max_native_zoom=19).add_to(m)

    pts = folium.FeatureGroup(name="Photos")
    for r in df.itertuples():
        esca = r.label == "esca"
        thumb = "" if args.no_thumbs else thumbnail(os.path.join(args.photos, r.filename))
        popup = (f"{thumb}<b>{r.filename}</b><br>"
                 f"{'ESCA' if esca else 'healthy'} &middot; p_esca = {r.p_esca:.2f}<br>"
                 f"{r.lat:.6f}, {r.lon:.6f}")
        folium.CircleMarker(
            [r.lat, r.lon], radius=6, weight=1, color="white",
            fill=True, fill_color="#d32f2f" if esca else "#43a047", fill_opacity=0.9,
            popup=folium.Popup(popup, max_width=260), tooltip=r.filename,
        ).add_to(pts)
    pts.add_to(m)

    esca_pts = df.loc[df["label"] == "esca", ["lat", "lon"]].values.tolist()
    if esca_pts:
        HeatMap(esca_pts, name="Esca heatmap", radius=25, blur=18,
                min_opacity=0.3, max_zoom=20, show=False).add_to(m)
    grid_layer(df, args.cell).add_to(m)

    n_esca = len(esca_pts)
    legend = f"""
    <div style="position:fixed;bottom:24px;left:24px;z-index:9999;background:white;
                padding:10px 14px;border-radius:6px;font:13px sans-serif;
                box-shadow:0 1px 4px rgba(0,0,0,.3)">
      <b>Esca survey</b><br>
      <span style="color:#d32f2f">&#9679;</span> esca: {n_esca}<br>
      <span style="color:#43a047">&#9679;</span> healthy: {len(df) - n_esca}<br>
      <span style="color:#888">{len(df)} photos &middot; {n_esca / len(df):.0%} infected</span>
    </div>"""
    m.get_root().html.add_child(folium.Element(legend))
    folium.LayerControl(collapsed=False).add_to(m)
    m.fit_bounds([[df["lat"].min(), df["lon"].min()], [df["lat"].max(), df["lon"].max()]])

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    m.save(args.out)
    print(f"map -> {args.out}")


if __name__ == "__main__":
    main()
