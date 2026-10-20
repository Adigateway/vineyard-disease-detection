# Vineyard disease detection — Esca from multispectral imagery

Detecting **Esca**, a fungal trunk disease of grapevines, from Red/Green/near-infrared
photographs of individual leaves — and measuring whether a learned model does better
than the spectral threshold a conventional tool would use.

Built as the perception component of an autonomous vineyard survey: a rover that
drives the rows, photographs the canopy, and returns a map of where the disease is.

---

## The disease

| Normal colour | As the camera records it |
|---|---|
| ![Esca leaf in natural colour](docs/images/esca_rgb.jpg) | ![The same disease in false colour](docs/images/esca_cir.jpg) |

The fungus blocks the vine's water-conducting tissue, so leaf tissue between the
veins dies while the veins stay green — the characteristic *tiger stripe*. Infected
vines decline over several seasons and die. There is no chemical cure, so the only
practical response is early detection and removal.

The camera is a **MAPIR Survey3W RGN**: it records Red, Green and near-infrared, and
has no blue channel. Dying tissue loses chlorophyll, which changes how it reflects
red and infrared light before the damage is obvious to the eye. In the right-hand
image infrared is displayed as red, so healthy vegetation appears pink.

---

## Results

### Cross-validated on all 169 crops

![Balanced accuracy by method](docs/images/results_cv.png)

| Method | What it sees per leaf | Balanced accuracy | Esca F1 |
|---|---|---|---|
| Index threshold, `(NIR−Red)/(NIR+Red)` | 1 number | 0.785 ± 0.071 | 0.696 |
| Single-feature threshold | 1 number | 0.849 ± 0.026 | 0.776 |
| Logistic regression | 29 numbers | 0.842 ± 0.014 | 0.778 |
| Random forest | 29 numbers | 0.854 ± 0.054 | 0.798 |
| **ResNet-18, fine-tuned** | **the whole image** | **0.953 ± 0.026** | **0.942** |

The ordering follows the information available. A threshold sees one averaged number,
the classical classifiers see 29 summary statistics, the network sees the spatial
pattern — where the damage sits and what shape it takes.

![Confusion matrices by session](docs/images/confusion.png)

Performance is consistent across both capture dates, with no false alarms at all in
session 2.

### The main finding: thresholds do not survive a change of day

![Transfer test](docs/images/results_transfer.png)

Cross-validation mixes both sessions together, so a model can learn from October data
while being tested on it. This removes that entirely — **train on session 1 only, test
on session 2 only**. Nothing from session 2 is used in training: not the folds, the
feature scaling, the threshold cut-off, or the channel statistics.

| Method | Balanced accuracy | False alarms (of 22 healthy) |
|---|---|---|
| Index threshold | 0.600 | 15 |
| Best-feature threshold | 0.623 | 14 |
| Logistic regression | 0.616 | 13 |
| **ResNet-18** | **0.807 ± 0.054** | **3** |

All three classical methods fall to near chance (0.500) and flag roughly two-thirds of
the healthy vines as diseased. The network holds.

### Why the baselines fail

![Spectral drift between sessions](docs/images/spectral_drift.png)

Fifteen days later, **healthy leaves sit where diseased leaves sat**. Late-season
senescence reddens the whole canopy, so absolute reflectance shifts for healthy and
diseased leaves alike. A cut-off fitted in September puts 14 of 22 healthy leaves on
the Esca side of the line.

The rule did not break — the thing it measures moved underneath it. The network reads
*where* damage sits and *what shape* it takes rather than an absolute reflectance
value, so the shift does not move its decision.

This is the central argument for a learned model over a fixed threshold, and for
autonomy: nobody can re-tune a cut-off every fortnight.

### What the model actually looks at

![Grad-CAM attention maps](docs/images/gradcam.jpg)

Grad-CAM runs each crop forward, then runs the Esca score *backwards* to find which
internal features raised it, and projects that back onto the leaf. Each map here comes
from the fold model that never trained on that leaf.

On Esca leaves, **39.6% of the response falls on discoloured tissue occupying 31% of
the image**, and under 4% on sky. The result is not a background or lighting shortcut.

### Does the near-infrared band earn its place?

The camera's selling point is the extra band. The honest test is not whether the
model works, but whether the same model would do as well without NIR. Both arms
train on identical folds with identical seeds, so the band is the only difference;
NIR is *replaced* rather than deleted, because ResNet's first layer needs three
channels and changing the architecture would not be a like-for-like comparison.

| ResNet-18, 4 seeds x 5 folds | Balanced accuracy | Esca F1 |
|---|---|---|
| **Red + Green + NIR** | **0.939 ± 0.015** | 0.923 |
| Red + Green, NIR replaced by Green | 0.921 ± 0.011 | 0.900 |
| Red + Green, NIR zero-filled | 0.920 ± 0.020 | 0.902 |

Paired over 20 folds: **+0.018, 95% CI [−0.003, +0.039], p = 0.094, d = 0.39.**
McNemar on the per-image majority vote: 6 images only the full model classified
correctly, 2 only the visible model, p = 0.29.

**NIR contributes little here.** The interval includes zero, so no gain is
demonstrated — but it also stops at +0.039, which bounds how large any gain could
be. The same question put to the classical models agrees: random forest +0.039
(p = 0.003), best-feature threshold +0.025 (p = 0.031), logistic regression −0.008
(null). Three model families, one small effect.

The likely reason is in the labels. Vines were labelled by eye from visible
tiger-stripe symptoms, so the ground truth is defined by what is visible. NIR can
only help on cases where it disagrees with the eye, and by construction this
dataset contains none.

Two things this does **not** show: that NIR is useless in general, and that it
cannot help across sessions. Both arms here are scored under cross-validation.
The transfer setting, where illumination and senescence shift, is where band
ratios would be expected to hold up and raw colour to drift — that test is still
to run.

### Cropping is automatic

Tested in the transfer setting, averaged over four training seeds:

| What the model is given | Balanced accuracy | Range |
|---|---|---|
| Hand-cropped leaf (what it was trained on) | 0.807 ± 0.055 | 0.713 – 0.844 |
| **Automatic centre crop, middle 60% of frame** | **0.815 ± 0.052** | 0.769 – 0.902 |
| Whole frame, no cropping | 0.684 ± 0.022 | 0.658 – 0.719 |

A fixed geometric crop performs the same as hand-drawn boxes — the gap is far smaller
than the variation between training runs, so the claim is *no worse*, not *better*.
But cropping itself still matters: whole frames drop to 0.684.

This is why step 5 is `autocrop.py` and the pipeline runs unattended end to end.
Without it a rover would need a leaf-detection stage before any of this could be
deployed; with it, the mount geometry does the work.

---

## How it works

```
Photo/, Photo_2/             original camera files, never modified
  │
  ├─ 1  split_dataset.py     match RAW/JPG pairs, apply the Esca labels
  ├─ 2  dedup_triples.py     reduce repeat shots to one photo per vine
  ├─ 3  convert_to_tiff.py   unpack 12-bit RAW into 16-bit TIFF (R, G, NIR)
  ├─ 4  make_previews.py     human-viewable renderings
  ├─ 5  autocrop.py          isolate the target region, geometrically
  ├─ 6  normalize_bands.py   cancel illumination, extract 29 features
  ├─ 7  baseline.py          classical methods + the cross-validation folds
  ├─ 8  train_resnet.py      fine-tune ResNet-18
  ├─ 9  transfer_test.py     train session 1, test session 2
  ├─ 10 gradcam.py           attention maps and their quantification
  ├─ 11 failure_analysis.py  characterise every error
  ├─ 12 ablation_nir.py      is the NIR band doing any work? (network)
  └─ 13 ablation_nir_features.py   the same question, classical models

crop_tool.py draws boxes by hand instead of step 5. It is kept for inspecting
individual photographs; the pipeline no longer needs it.
```

Three stages deserve a note:

**The RAW file is not a picture.** The camera writes 12-bit packed sensor values —
18,000,000 bytes for 12,000,000 pixels. Stage 3 unpacks these into a TIFF whose three
channels hold Red, Green and near-infrared *measurements*, not colours.

**Cropping removes a shortcut.** A full photograph is mostly healthy canopy and sky.
Trained on whole frames, a model can separate the classes using the background instead
of the disease.

**Normalisation removes the lighting.** Each pixel is divided by its own band total.
Sunlight scales all three bands together, so it cancels while the spectral shape — where
the disease signal lives — survives. Brightness varied 4.5× across the first session.

---

## Running it

Every script resolves its paths from the location of `scripts/`, so the whole folder
can be copied anywhere and run without editing anything.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r scripts/requirements.txt
```

`torch` and `torchvision` versions must match (2.6.0 with 0.21.0). A mismatch fails
with `operator torchvision::nms does not exist`.

One command runs everything:

```bash
cd scripts
./run_pipeline.sh
```

It checks the environment and runs every stage in order. Nothing stops for input.

```
./run_pipeline.sh              run whatever still needs running
./run_pipeline.sh --rebuild    wipe dataset/ and rebuild (existing crops are kept)
./run_pipeline.sh --from 6     start at a given stage
./run_pipeline.sh --only 10    run one stage
./run_pipeline.sh --dry-run    print the plan, run nothing
./run_pipeline.sh --skip-cnn   skip the stages that train a network

CROP_FRAC=0.5 ./run_pipeline.sh        tighter automatic crop (default 0.6)
ABL_SEEDS="0 1" ./run_pipeline.sh      fewer seeds in the NIR ablation
```

Roughly: conversion 5 min, cropping seconds, ResNet training 15 min per input
variant, the NIR ablation 30 min, everything else under a minute. Uses Apple-silicon GPU or
CUDA automatically, otherwise CPU.

---

## The dataset

| | Session 1 | Session 2 |
|---|---|---|
| Date | 21 September | 6 October |
| Camera files | 456 | 84 |
| Photographs | 227 | 41 |
| After one-per-vine reduction | 152 | 39 |
| Usable crops | 130 (20 rejected) | 39 (none rejected) |

**169 crops in total: 54 Esca, 115 healthy.**

The binding constraint is **sample independence** — every crop comes from a different
vine. The first 35 vines were photographed three times each, and those repeats were
reduced to one. If two photographs of one vine fell on opposite sides of a train/test
split, the model would be evaluated on a leaf it had already seen.

Session 2 was shot one leaf per vine by design, with a calibration target and more
even lighting (brightness varied 2.3× against 4.5×).

### Labels

`scripts/esca_list.txt` holds the Esca photographs, one per line as `<time> <sequence>`,
transcribed from field notes. `scripts/exclude_list.txt` holds photographs belonging to
neither class — calibration-target frames, and extra shots of a vine already represented.

The camera's counter resets several times per session, so a sequence number alone is
ambiguous; time and sequence together identify a photograph. The matcher refuses an
ambiguous match rather than guessing.

---

## Method notes

**Evaluation.** 5-fold cross-validation, stratified so each fold holds the same Esca
share, and *grouped* so two photographs of one vine cannot straddle the split. Every
crop is predicted exactly once, by the one model that did not have it in training —
which is why the pooled confusion matrix covers all 169. Threshold cut-offs, feature
scaling and per-channel statistics are fitted inside the training folds only.

**Metric.** Balanced accuracy — the mean of the two class recalls. With 115 healthy
against 54 Esca, a model that always predicts "healthy" scores 68% on plain accuracy
but 50% on balanced accuracy. Esca F1 is reported alongside.

**Imbalance** is handled by class-weighted loss (Esca errors count ≈2.1–2.5× depending
on the fold) and `class_weight="balanced"` in the classical models. No oversampling or
synthetic data: duplicating 54 real leaves invites memorisation, and interpolating
between them would invent spectra no real plant produces.

**Model.** ResNet-18 pretrained on ImageNet, backbone frozen except `layer4` and a new
2-class head. Input is the crop itself — a 3 × 224 × 224 tensor whose channels are Red,
Green and NIR — not the 29 features, which go only to the classical baselines.
Geometric augmentation only (crop, flips, rotation): **no colour jitter**, because the
channels are band measurements and perturbing them independently would destroy the
spectral relationship the disease lives in. AdamW, 1e-4 on the backbone and 1e-3 on the
head, cosine schedule, fixed 30 epochs. Seed 42 throughout.

---

## Limitations

- **169 crops is small.** Each test fold holds 10–11 Esca leaves, so one
  misclassification moves Esca F1 by roughly 0.02. All figures carry their spread.
- **Two sessions, one site.** Generalisation to other cultivars, regions or cameras is
  untested. The transfer test shows it survives 15 days and a change of lighting; it
  says nothing about a different vineyard.
- **No radiometric calibration on session 1.** Values are relative, not reflectance, so
  the index cannot be compared against published NDVI thresholds. A calibration target
  was used in session 2.
- **The transfer test set is 39 crops**, 17 of them Esca. The direction is solid; the
  exact value is approximate.
- **Uneven lighting is the dominant remaining error source**: accuracy is 0.985 on
  evenly lit leaves against 0.908 on uneven ones. Every error in the pooled run sits
  above the 75th percentile for illumination unevenness.

---

## What is not in this repository

The source photographs (5.5 GB) and all derived data (18 GB) are excluded — they are far
too large for git. So are the trained model weights (640 MB).

Everything regenerates from `Photo/` and `Photo_2/` by running the pipeline. The label
lists, the cross-validation fold assignment, the extracted features and all result files
*are* tracked, in `results/`, so the published numbers can be checked without rerunning
anything.

---

## Repository layout

```
scripts/        the pipeline stages, the runner, and the label lists
results/        features, fold assignment, and every result file
docs/images/    figures used in this README
GPS_testing/    georeferencing the predictions onto a field map
README.md
```

---

## Credits and provenance

`scripts/survey3_raw_to_tiff.py` adapts MAPIR's official RAW unpacking from
[mapircamera/camera-scripts](https://github.com/mapircamera/camera-scripts/tree/main/Convert_Survey3_RAW_To_Tiff);
the bit manipulation is theirs, adapted to run on macOS and NumPy 2.

ResNet-18 starts from torchvision's ImageNet-pretrained weights
(`ResNet18_Weights.IMAGENET1K_V1`) and is fine-tuned, not trained from scratch.

Grad-CAM is implemented directly from the method
([Selvaraju et al., 2017](https://arxiv.org/abs/1610.02391)) rather than taken from a
package. Cross-validation, the metrics and the classical baselines use scikit-learn.

Everything else was written for this project.

---

## Status

Detection is built and verified. Mapping is next, then the rover.

- **Done** — full pipeline, two capture sessions, 0.953 cross-validated, 0.807 on an
  entirely unseen session, model attention verified on diseased tissue, automatic
  cropping shown to work.
- **Next** — a GPS-tagged survey walk, then the first infection map of the block.
  Inference only, using the model exactly as it stands.
- **Then** — camera mount, rover control and waypoint navigation, onboard inference on
  a Jetson, and the map delivered live to an application or dashboard.
