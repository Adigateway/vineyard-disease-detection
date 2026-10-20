# GPS_testing — infection map dry run

Tests the vineyard infection map before the season, using real GPS-tagged
Survey3 photos and **fake** (mock) Esca labels.

```
photos/  ->  extract_gps.py  ->  output/field_points.csv
         ->  mock_labels.py  ->  output/predictions.csv    (swap for the real model later)
         ->  make_map.py     ->  output/infection_map.html
```

## Run

```bash
pip install -r requirements.txt
./run.sh --demo                                   # synthetic vineyard, no photos
./run.sh 2026_1015_101500_002.JPG                 # photos/ from this one to the newest
./run.sh 2026_1015_101500_002.JPG 2026_1015_..JPG # a fixed range
CLUSTERS=6 RADIUS=8 SEED=3 ./run.sh <first.JPG>   # different infection patterns
```

Copy the camera's JPG+RAW files into `photos/` (only JPGs carry GPS).

## Collecting test photos

- Wait for the GPS module to get a lock before shooting. Photos without a fix
  have all-zero GPS and are skipped (all photos in `../Photo` are like this).
- Check the camera clock is correct; the filenames come from it and set the order.
- Aim for **80–120 photos**: 4–6 rows, ~20 photos per row, one every 3–5 m.
  The minimum is ~40. Spacing closer than the ~2–3 m GPS error adds no information.
