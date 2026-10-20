#!/usr/bin/env bash
#
# GPS -> mock labels -> map, in one go.
#
#   ./run.sh <first_photo.JPG>          use photos/ from that photo to the newest
#   ./run.sh <first_photo.JPG> <last>   ... up to a specific photo
#   ./run.sh --demo                     synthetic vineyard, no photos needed
#
# Extra options for the labels can be passed via env, e.g.
#   CLUSTERS=6 RADIUS=15 SEED=2 ./run.sh 2026_1015_101500_002.JPG

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

if [[ "${1:-}" == "--demo" ]]; then
    python3 demo_points.py
    THUMBS="--no-thumbs"
else
    [[ $# -ge 1 ]] || { sed -n '3,10p' "$0"; exit 1; }
    python3 extract_gps.py --start "$1" ${2:+--end "$2"}
    THUMBS=""
fi

python3 mock_labels.py --clusters "${CLUSTERS:-4}" --radius "${RADIUS:-5}" --seed "${SEED:-0}"
python3 make_map.py $THUMBS
open output/infection_map.html 2>/dev/null || true
