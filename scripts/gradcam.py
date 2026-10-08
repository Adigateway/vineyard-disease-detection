#!/usr/bin/env python3
"""
Step 7a: Grad-CAM - where does the ResNet actually look?

Each crop is explained with the fold model that did NOT train on it, so the
heatmaps describe genuine held-out behaviour rather than memorisation.

Beyond pictures, this measures attention quantitatively. Each crop is split by
its own spectral data into:
    sky/bright   brightest 2% by total DN
    shadow       darkest 5%
    veg-high-red vegetation whose red fraction is in its top third  (disease-like)
    veg-normal   the rest of the vegetation

If the model learned the disease, Grad-CAM mass should concentrate on
veg-high-red. If it learned the scene, it will sit on sky, shadow or soil.
"""
import argparse, csv, json, os
import numpy as np, cv2, torch
import torch.nn as nn
from torchvision.models import resnet18
from torchvision.transforms import v2

# Project root = the folder containing this scripts/ directory, so the whole
# Thesis/ folder can be copied anywhere and every default still resolves.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


SIZE, LOAD = 224, 256


def build(path, device):
    m = resnet18(weights=None)
    m.fc = nn.Linear(512, 2)
    m.load_state_dict(torch.load(path, map_location=device))
    return m.to(device).eval()


def gradcam(model, x, cls):
    """Grad-CAM at layer4 for class `cls`. x: (1,3,H,W) on device."""
    acts, grads = {}, {}
    h1 = model.layer4.register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
    h2 = model.layer4.register_full_backward_hook(
        lambda m, gi, go: grads.__setitem__("g", go[0]))
    model.zero_grad()
    out = model(x)
    out[0, cls].backward()
    h1.remove(); h2.remove()
    a, g = acts["a"][0], grads["g"][0]              # (C,h,w)
    w = g.mean(dim=(1, 2), keepdim=True)
    cam = torch.relu((w * a).sum(0))
    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)
    return cam.detach().cpu().numpy(), int(out.argmax(1).item())


def regions(bands224):
    """Split a 224x224x3 band array into interpretable regions."""
    tot = bands224.sum(2)
    sky = tot >= np.percentile(tot, 98)
    shadow = tot <= np.percentile(tot, 5)
    veg = ~(sky | shadow)
    chrom_r = bands224[..., 0] / (tot + 1e-6)
    thr = np.percentile(chrom_r[veg], 66.7) if veg.sum() else 1.0
    return {"sky/bright": sky, "shadow": shadow,
            "veg-high-red": veg & (chrom_r >= thr),
            "veg-normal": veg & (chrom_r < thr)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=os.path.join(ROOT, "dataset"))
    ap.add_argument("--input", default="crops")
    ap.add_argument("--overlays", type=int, default=12)
    args = ap.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    rows = list(csv.DictReader(open(os.path.join(args.dataset, "cv_folds.csv"))))
    res = json.load(open(os.path.join(args.dataset, f"resnet_results_{args.input}.json")))
    preds = res["predictions"]

    # reload images exactly as training did
    imgs, meta = [], []
    for r in rows:
        p = os.path.join(args.dataset, args.input, r["label"], r["tif"])
        im = cv2.imread(p, cv2.IMREAD_UNCHANGED)[..., ::-1].astype(np.float32) / 65535.0
        imgs.append(cv2.resize(im, (LOAD, LOAD), interpolation=cv2.INTER_AREA))
        meta.append((r["tif"], r["label"], int(r["fold"])))
    imgs = np.stack(imgs)
    fold_id = np.array([m[2] for m in meta])

    crop = v2.CenterCrop(SIZE)
    out_dir = os.path.join(args.dataset, "gradcam", args.input)
    os.makedirs(out_dir, exist_ok=True)

    tally = {k: [] for k in ("sky/bright", "shadow", "veg-high-red", "veg-normal")}
    per_img, saved = [], 0
    for f in sorted(set(int(x) for x in fold_id)):
        model = build(os.path.join(args.dataset, f"resnet18_{args.input}_fold{f}.pt"), device)
        tr = np.where(fold_id != f)[0]
        mean = torch.tensor(imgs[tr].mean((0, 1, 2)), dtype=torch.float32).view(3, 1, 1)
        std = torch.tensor(imgs[tr].std((0, 1, 2)) + 1e-6, dtype=torch.float32).view(3, 1, 1)
        for i in np.where(fold_id == f)[0]:
            tif, label, _ = meta[i]
            t = crop(torch.from_numpy(imgs[i]).permute(2, 0, 1))
            x = ((t - mean) / std).unsqueeze(0).to(device)
            cls = 1 if label == "esca" else 0
            cam, pred = gradcam(model, x, cls)
            cam = cv2.resize(cam, (SIZE, SIZE))
            b224 = t.permute(1, 2, 0).numpy()
            reg = regions(b224)
            total = cam.sum() + 1e-8
            share = {k: float(cam[m].sum() / total) for k, m in reg.items()}
            area = {k: float(m.mean()) for k, m in reg.items()}
            for k in tally:
                tally[k].append((share[k], area[k], label, pred == cls))
            per_img.append({"tif": tif, "label": label, "correct": bool(pred == cls),
                            **{f"share_{k}": round(share[k], 4) for k in share}})

            if label == "esca" and saved < args.overlays:
                disp = b224 / (b224.max() + 1e-6)
                for c in range(3):
                    lo, hi = np.percentile(disp[..., c], (2, 98))
                    disp[..., c] = np.clip((disp[..., c] - lo) / max(hi - lo, 1e-6), 0, 1)
                cir = np.dstack([disp[..., 2], disp[..., 0], disp[..., 1]]) ** (1 / 2.2)
                hm = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET) / 255.0
                ov = 0.55 * cir[..., ::-1] + 0.45 * hm
                pair = np.hstack([(cir[..., ::-1] * 255).astype(np.uint8),
                                  (np.clip(ov, 0, 1) * 255).astype(np.uint8)])
                pair = cv2.copyMakeBorder(pair, 26, 0, 0, 0, cv2.BORDER_CONSTANT, value=0)
                cv2.putText(pair, f"{tif[10:23]}  {'OK' if pred == cls else 'MISSED'}",
                            (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                cv2.imwrite(os.path.join(out_dir, f"{tif[:-4]}.jpg"), pair,
                            [cv2.IMWRITE_JPEG_QUALITY, 92])
                saved += 1

    print(f"Grad-CAM over {len(per_img)} crops (held-out model per crop)\n")
    print(f"{'region':14s} {'% of area':>10s} {'% of attention':>15s} {'ratio':>7s}")
    for k in tally:
        sh = np.array([t[0] for t in tally[k]]); ar = np.array([t[1] for t in tally[k]])
        print(f"{k:14s} {100*ar.mean():9.1f}% {100*sh.mean():14.1f}% {sh.mean()/ar.mean():7.2f}")
    print("\nratio > 1 means the model attends there MORE than its size warrants.")

    esca = [p for p in per_img if p["label"] == "esca"]
    heal = [p for p in per_img if p["label"] == "healthy"]
    print(f"\nattention on veg-high-red:  esca {100*np.mean([p['share_veg-high-red'] for p in esca]):.1f}%"
          f"   healthy {100*np.mean([p['share_veg-high-red'] for p in heal]):.1f}%")
    print(f"attention on sky/bright:    esca {100*np.mean([p['share_sky/bright'] for p in esca]):.1f}%"
          f"   healthy {100*np.mean([p['share_sky/bright'] for p in heal]):.1f}%")

    with open(os.path.join(args.dataset, f"gradcam_attention_{args.input}.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(per_img[0].keys())); w.writeheader(); w.writerows(per_img)
    print(f"\noverlays -> {out_dir}  ({saved})")


if __name__ == "__main__":
    main()
