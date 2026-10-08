#!/usr/bin/env python3
"""
Step 3: crop the target leaf from each photo.

You see the CIR preview (human-viewable) and drag a box around the target leaf.
The crop is cut from the 16-bit linear TIFF, never from the preview, so band
values are preserved exactly for the Step 4-5 band ratios.

  python crop_tool.py                 # crop everything not yet done
  python crop_tool.py --class esca    # one class only
  python crop_tool.py --list          # show progress, open no window
  python crop_tool.py --redo          # start over, ignoring saved boxes

Controls
  drag              draw a box round the leaf
  ENTER / SPACE     save the crop and move on
  r                 clear the box and redraw
  s                 skip this photo for now (revisit later)
  x                 reject it (blurry / badly backlit) - excluded from the set
  b                 go back one photo
  q                 quit, keeping progress

Progress is written to crops/crop_boxes.csv after every photo, so quitting or
crashing loses nothing. Re-running resumes where you left off.
"""
import argparse
import csv
import os
import sys

import cv2
import numpy as np

# Project root = the folder containing this scripts/ directory, so the whole
# Thesis/ folder can be copied anywhere and every default still resolves.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


MIN_BOX = 40          # smallest allowed box, in display pixels
BAR = 74              # height of the instruction bar


def load_boxes(path):
    if not os.path.exists(path):
        return {}
    with open(path) as fh:
        return {r["tif"]: r for r in csv.DictReader(fh)}


def save_boxes(path, boxes):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cols = ["tif", "label", "status", "x0", "y0", "x1", "y1", "w", "h"]
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols)
        wr.writeheader()
        for r in boxes.values():
            wr.writerow({c: r.get(c, "") for c in cols})
    os.replace(tmp, path)


def build_jobs(tiff_root, classes):
    jobs = []
    for label in classes:
        d = os.path.join(tiff_root, label)
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            if f.endswith(".tif"):
                jobs.append((label, f))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=os.path.join(ROOT, "dataset"))
    ap.add_argument("--classes", nargs="+", default=["esca", "healthy"])
    ap.add_argument("--display-width", type=int, default=1150)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--redo", action="store_true")
    args = ap.parse_args()

    tiff_root = os.path.join(args.dataset, "tiff")
    prev_root = os.path.join(tiff_root, "preview_cir")
    crops_root = os.path.join(args.dataset, "crops")
    csv_path = os.path.join(crops_root, "crop_boxes.csv")

    if not os.path.isdir(prev_root):
        sys.exit(f"no previews at {prev_root} - run make_previews.py first")

    jobs = build_jobs(tiff_root, args.classes)
    boxes = {} if args.redo else load_boxes(csv_path)

    done = sum(1 for j in jobs if boxes.get(j[1], {}).get("status") == "ok")
    rej = sum(1 for j in jobs if boxes.get(j[1], {}).get("status") == "rejected")
    todo = [j for j in jobs if boxes.get(j[1], {}).get("status") not in ("ok", "rejected")]

    print(f"total {len(jobs)}   cropped {done}   rejected {rej}   remaining {len(todo)}")
    if args.list:
        for label, f in todo[:20]:
            print(f"  todo  {label:8s} {f}")
        if len(todo) > 20:
            print(f"  ... and {len(todo) - 20} more")
        return
    if not todo:
        print("Nothing left to crop.")
        return

    state = {"p0": None, "p1": None, "drag": False}

    def on_mouse(event, x, y, flags, _):
        y -= BAR
        if event == cv2.EVENT_LBUTTONDOWN:
            state.update(p0=(x, y), p1=(x, y), drag=True)
        elif event == cv2.EVENT_MOUSEMOVE and state["drag"]:
            state["p1"] = (x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            state.update(p1=(x, y), drag=False)

    win = "crop the target leaf"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)

    i = 0
    while 0 <= i < len(todo):
        label, tif = todo[i]
        prev_path = os.path.join(prev_root, label, tif[:-4] + ".jpg")
        prev = cv2.imread(prev_path)
        if prev is None:
            print(f"missing preview for {tif}, skipping")
            i += 1
            continue

        ph, pw = prev.shape[:2]
        dw = args.display_width
        dh = round(dw * ph / pw)
        disp = cv2.resize(prev, (dw, dh), interpolation=cv2.INTER_AREA)
        state.update(p0=None, p1=None, drag=False)

        while True:
            canvas = np.zeros((dh + BAR, dw, 3), np.uint8)
            canvas[BAR:] = disp
            n_ok = sum(1 for r in boxes.values() if r.get("status") == "ok")
            cv2.putText(canvas, f"[{i+1}/{len(todo)}]  {label.upper()}  {tif[10:23]}"
                        f"   saved:{n_ok}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(canvas, "drag=box   ENTER=save   r=redo   s=skip   "
                        "x=reject   b=back   q=quit", (10, 52),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (150, 220, 150), 1, cv2.LINE_AA)
            if state["p0"] and state["p1"]:
                (ax, ay), (bx, by) = state["p0"], state["p1"]
                cv2.rectangle(canvas, (ax, ay + BAR), (bx, by + BAR), (0, 255, 0), 2)
                cv2.putText(canvas, f"{abs(bx-ax)}x{abs(by-ay)}",
                            (min(ax, bx), max(ay, by) + BAR + 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
            cv2.imshow(win, canvas)
            k = cv2.waitKey(20) & 0xFF

            if k in (13, 32):                                  # ENTER / SPACE
                if not (state["p0"] and state["p1"]):
                    print("  draw a box first")
                    continue
                (ax, ay), (bx, by) = state["p0"], state["p1"]
                x0, x1 = sorted((max(0, min(ax, dw)), max(0, min(bx, dw))))
                y0, y1 = sorted((max(0, min(ay, dh)), max(0, min(by, dh))))
                if x1 - x0 < MIN_BOX or y1 - y0 < MIN_BOX:
                    print(f"  box too small (min {MIN_BOX}px) - redraw")
                    continue
                src = cv2.imread(os.path.join(tiff_root, label, tif), cv2.IMREAD_UNCHANGED)
                sx, sy = src.shape[1] / dw, src.shape[0] / dh
                X0, X1 = int(round(x0 * sx)), int(round(x1 * sx))
                Y0, Y1 = int(round(y0 * sy)), int(round(y1 * sy))
                crop = src[Y0:Y1, X0:X1]
                out_dir = os.path.join(crops_root, label)
                os.makedirs(out_dir, exist_ok=True)
                cv2.imwrite(os.path.join(out_dir, tif), crop,
                            [cv2.IMWRITE_TIFF_COMPRESSION, 5])
                boxes[tif] = {"tif": tif, "label": label, "status": "ok",
                              "x0": X0, "y0": Y0, "x1": X1, "y1": Y1,
                              "w": X1 - X0, "h": Y1 - Y0}
                save_boxes(csv_path, boxes)
                print(f"  saved {tif}  {X1-X0}x{Y1-Y0}px")
                i += 1
                break
            elif k == ord('r'):
                state.update(p0=None, p1=None, drag=False)
            elif k == ord('s'):
                i += 1
                break
            elif k == ord('x'):
                boxes[tif] = {"tif": tif, "label": label, "status": "rejected"}
                save_boxes(csv_path, boxes)
                print(f"  rejected {tif}")
                i += 1
                break
            elif k == ord('b'):
                i = max(0, i - 1)
                break
            elif k == ord('q'):
                cv2.destroyAllWindows()
                save_boxes(csv_path, boxes)
                n_ok = sum(1 for r in boxes.values() if r.get("status") == "ok")
                print(f"\nStopped. {n_ok} crops saved to {crops_root}")
                print(f"Boxes: {csv_path}  - re-run to carry on.")
                return

    cv2.destroyAllWindows()
    save_boxes(csv_path, boxes)
    n_ok = sum(1 for r in boxes.values() if r.get("status") == "ok")
    n_rej = sum(1 for r in boxes.values() if r.get("status") == "rejected")
    print(f"\nFinished. {n_ok} crops, {n_rej} rejected -> {crops_root}")


if __name__ == "__main__":
    main()
