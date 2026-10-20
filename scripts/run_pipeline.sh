#!/usr/bin/env bash
#
# Run the whole Esca pipeline in order.
#
#   ./run_pipeline.sh                 run every step that still needs running
#   ./run_pipeline.sh --rebuild       wipe dataset/ and rebuild from the photos
#                                     (existing crops are preserved)
#   ./run_pipeline.sh --from 6        start at step 6
#   ./run_pipeline.sh --only 10       run just step 10
#   ./run_pipeline.sh --dry-run       print the plan, run nothing
#   ./run_pipeline.sh --skip-cnn      skip the three steps that train a network
#
# Every step is automatic and safe to re-run - nothing stops for input.
# Step 5 crops the target region geometrically (autocrop.py). To draw boxes by
# hand instead, run crop_tool.py before this script; crops that already exist
# are never overwritten.
#
# Environment knobs:  PYTHON  CROP_FRAC (default 0.6)  ABL_SEEDS (default 0 1 2 42)

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCRIPTS="$ROOT/scripts"
DATASET="$ROOT/dataset"
PY="${PYTHON:-python3}"
CROP_FRAC="${CROP_FRAC:-0.6}"      # centre fraction used by autocrop.py
ABL_SEEDS="${ABL_SEEDS:-0 1 2 42}" # training seeds for the NIR ablation

REBUILD=0; DRY=0; SKIP_CNN=0; FROM=1; ONLY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --rebuild)  REBUILD=1 ;;
    --dry-run)  DRY=1 ;;
    --skip-cnn) SKIP_CNN=1 ;;
    --from)     FROM="$2"; shift ;;
    --only)     ONLY="$2"; FROM="$2"; shift ;;
    -h|--help)  sed -n '2,20p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 1 ;;
  esac
  shift
done

say()  { printf '\n\033[1m=== %s ===\033[0m\n' "$*"; }
skip() { printf '    skipped: %s\n' "$*"; }

# Should this step run? Honours --from and --only.
want() {
  [ "$1" -ge "$FROM" ] || return 1
  [ "$ONLY" -eq 0 ] || [ "$1" -eq "$ONLY" ] || return 1
  return 0
}

run() {
  if [ "$DRY" -eq 1 ]; then printf '    would run: %s\n' "$*"; return 0; fi
  ( cd "$SCRIPTS" && "$@" )
}

# ---------------------------------------------------------------- checks ----
say "Environment"
command -v "$PY" >/dev/null || { echo "python3 not found" >&2; exit 1; }
echo "    python : $("$PY" -V 2>&1)  ($(command -v "$PY"))"
echo "    project: $ROOT"
MISSING="$("$PY" - <<'EOF'
import importlib.util
need = {"numpy":"numpy","cv2":"opencv-python","sklearn":"scikit-learn","scipy":"scipy"}
print(" ".join(p for m,p in need.items() if not importlib.util.find_spec(m)))
EOF
)"
if [ -n "$MISSING" ]; then
  echo "    MISSING: $MISSING" >&2
  echo "    install with: pip install -r '$SCRIPTS/requirements.txt'" >&2
  exit 1
fi
HAVE_TORCH="$("$PY" -c 'import importlib.util;print(1 if importlib.util.find_spec("torch") else 0)')"
if [ "$HAVE_TORCH" = "0" ]; then
  echo "    torch not installed - network steps will be skipped"
  SKIP_CNN=1
else
  "$PY" - <<'EOF' || { echo "    torch/torchvision mismatch - see requirements.txt" >&2; exit 1; }
import torch, torchvision
print(f"    torch  : {torch.__version__} / torchvision {torchvision.__version__}"
      + ("  [MPS]" if torch.backends.mps.is_available()
         else "  [CUDA]" if torch.cuda.is_available() else "  [CPU]"))
EOF
fi

for d in "$ROOT"/Photo*; do [ -d "$d" ] && echo "    photos : $(basename "$d") ($(ls "$d" | wc -l | tr -d ' ') files)"; done

# --------------------------------------------------------------- rebuild ----
if [ "$REBUILD" -eq 1 ] && [ "$DRY" -eq 0 ]; then
  say "Rebuild: clearing dataset/ (manual crops are kept)"
  BK="$(mktemp -d)"
  if [ -d "$DATASET/crops" ]; then
    cp -R "$DATASET/crops" "$BK/crops"
    echo "    preserved $(find "$BK/crops" -name '*.tif' | wc -l | tr -d ' ') crops + crop_boxes.csv"
  fi
  rm -rf "$DATASET"
  mkdir -p "$DATASET"
  [ -d "$BK/crops" ] && cp -R "$BK/crops" "$DATASET/crops"
  rm -rf "$BK"
fi

# ----------------------------------------------------------------- steps ----
want 1 && { say "1/14  Label and split the photos";      run "$PY" split_dataset.py --apply; }
want 2 && { say "2/14  One photo per vine (session 1)"
  if [ -d "$DATASET/setaside_triples" ] && [ -n "$(ls -A "$DATASET/setaside_triples" 2>/dev/null)" ]; then
    skip "already de-duplicated (setaside_triples/ is populated)"
  else
    run "$PY" dedup_triples.py --apply
  fi; }
want 3 && { say "3/14  RAW to 16-bit TIFF";              run "$PY" convert_to_tiff.py; }
want 4 && { say "4/14  Viewable previews";               run "$PY" make_previews.py --mode cir; }

want 5 && { say "5/14  Crop the target region (automatic)"
  run "$PY" autocrop.py --fraction "$CROP_FRAC"
  printf '    hand-drawn boxes, if any, are kept; see crop_tool.py to draw your own\n'; }

want 6 && { say "6/14  Normalise bands, extract features"; run "$PY" normalize_bands.py; }
want 7 && { say "7/14  Baselines + cross-validation folds"; run "$PY" baseline.py; }

if [ "$SKIP_CNN" -eq 1 ]; then
  want 8  && { say "8/14  Train ResNet-18 (raw crops)";        skip "--skip-cnn"; }
  want 9  && { say "9/14  Train ResNet-18 (normalised)";       skip "--skip-cnn"; }
  want 10 && { say "10/14 Transfer test";                      skip "--skip-cnn"; }
  want 11 && { say "11/14 Grad-CAM";                           skip "--skip-cnn"; }
else
  want 8  && { say "8/14  Train ResNet-18 (raw crops)";        run "$PY" train_resnet.py --input crops; }
  want 9  && { say "9/14  Train ResNet-18 (normalised, ablation)"; run "$PY" train_resnet.py --input crops_norm; }
  want 10 && { say "10/14 Transfer test: train session 1, test session 2"
    if [ "$(ls -d "$ROOT"/Photo* 2>/dev/null | wc -l | tr -d ' ')" -lt 2 ]; then
      skip "needs two capture sessions (Photo/ and Photo_2/)"
    else
      run "$PY" transfer_test.py
    fi; }
  want 11 && { say "11/14 Grad-CAM: where the model looks";    run "$PY" gradcam.py --input crops; }
fi

want 12 && { say "12/14 Failure analysis";                     run "$PY" failure_analysis.py; }

if [ "$SKIP_CNN" -eq 1 ]; then
  want 13 && { say "13/14 NIR ablation: does the extra band help? (network)"; skip "--skip-cnn"; }
else
  want 13 && { say "13/14 NIR ablation: does the extra band help? (network)"
    run "$PY" ablation_nir.py --seeds $ABL_SEEDS; }
fi
want 14 && { say "14/14 NIR ablation: same question, classical models"
  run "$PY" ablation_nir_features.py; }

# --------------------------------------------------------------- summary ----
if [ "$DRY" -eq 0 ]; then
  say "Done"
  printf '    dataset : %s\n' "$DATASET"
  for f in baseline_results.json resnet_results_crops.json transfer_results.json \
           failure_analysis.csv features.csv cv_folds.csv \
           ablation_nir.json ablation_nir_features.json; do
    [ -f "$DATASET/$f" ] && printf '    %-28s %s\n' "$f" "ok"
  done
  printf '\n    Headline numbers:\n'
  "$PY" - "$DATASET" <<'EOF' 2>/dev/null || true
import json, os, sys
d = sys.argv[1]
def grab(f, key=None):
    p = os.path.join(d, f)
    return json.load(open(p)) if os.path.exists(p) else None
b = grab("baseline_results.json"); r = grab("resnet_results_crops.json"); t = grab("transfer_results.json")
if b:
    for k in ("B1 NDVI-style threshold", "B3 logistic regression"):
        if k in b: print(f"      {k:30s} {b[k]['ba_mean']:.3f} +- {b[k]['ba_std']:.3f}")
if r: print(f"      {'ResNet-18 (5-fold)':30s} {r['ba_mean']:.3f} +- {r['ba_std']:.3f}")
if t:
    print("      --- transfer, train s1 / test s2 ---")
    for k, v in t.items(): print(f"      {k:30s} {v['ba']:.3f}")
EOF
fi
