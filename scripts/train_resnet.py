#!/usr/bin/env python3
"""
Step 6: fine-tune a pretrained ResNet-18 on the 3-band crops.

Uses the SAME folds as the Step 5 baseline (dataset/cv_folds.csv), so the
headline comparison is like for like.

Choices forced by having only 130 images:
  * backbone frozen except layer4 + fc - full fine-tuning overfits at this size
  * geometric augmentation only. NO colour jitter: the three channels are
    Red/Green/NIR band fractions, and perturbing them independently would
    destroy the exact spectral relationship the disease lives in
  * a fixed epoch count, not early stopping. With no separate validation set,
    stopping on the test fold would leak it into the result
  * class-weighted loss for the 37/93 imbalance

    python train_resnet.py                  # normalised (chromaticity) input
    python train_resnet.py --input crops    # raw crops, as an ablation
"""
import argparse, csv, json, os, random
import numpy as np, cv2, torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision.models import resnet18, ResNet18_Weights
from torchvision.transforms import v2
from sklearn.metrics import balanced_accuracy_score, f1_score, confusion_matrix

# Project root = the folder containing this scripts/ directory, so the whole
# Thesis/ folder can be copied anywhere and every default still resolves.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


SEED = 42
SIZE = 224
LOAD = 256


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    torch.mps.manual_seed(s) if torch.backends.mps.is_available() else None


class Crops(Dataset):
    def __init__(self, imgs, labels, train, mean, std):
        self.imgs, self.labels, self.train = imgs, labels, train
        self.mean, self.std = mean, std
        self.aug = v2.Compose([
            v2.RandomResizedCrop(SIZE, scale=(0.7, 1.0), ratio=(0.85, 1.18), antialias=True),
            v2.RandomHorizontalFlip(), v2.RandomVerticalFlip(),
            v2.RandomRotation(20),
        ])
        self.evl = v2.CenterCrop(SIZE)

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        x = torch.from_numpy(self.imgs[i]).permute(2, 0, 1)
        x = self.aug(x) if self.train else self.evl(x)
        return (x - self.mean) / self.std, self.labels[i]


def build_model(device):
    m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    for p in m.parameters():
        p.requires_grad = False
    for p in m.layer4.parameters():
        p.requires_grad = True
    m.fc = nn.Linear(512, 2)
    return m.to(device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=os.path.join(ROOT, "dataset"))
    ap.add_argument("--input", default="crops_norm", choices=["crops_norm", "crops"])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()

    seed_all(SEED)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    folds = list(csv.DictReader(open(os.path.join(args.dataset, "cv_folds.csv"))))
    print(f"device {device} | input {args.input} | {len(folds)} crops "
          f"| {len(set(r['fold'] for r in folds))} folds")

    print("loading crops into memory...")
    imgs, labels, names, fold_id = [], [], [], []
    for r in folds:
        p = os.path.join(args.dataset, args.input, r["label"], r["tif"])
        im = cv2.imread(p, cv2.IMREAD_UNCHANGED)[..., ::-1].astype(np.float32) / 65535.0
        imgs.append(cv2.resize(im, (LOAD, LOAD), interpolation=cv2.INTER_AREA))
        labels.append(1 if r["label"] == "esca" else 0)
        names.append(r["tif"]); fold_id.append(int(r["fold"]))
    imgs = np.stack(imgs); labels = np.array(labels); fold_id = np.array(fold_id)

    all_ba, all_f1, cm_tot = [], [], np.zeros((2, 2), int)
    preds_out = {}
    for f in sorted(int(x) for x in set(fold_id)):
        seed_all(SEED + f)
        tr, te = np.where(fold_id != f)[0], np.where(fold_id == f)[0]
        # channel stats from the TRAINING fold only
        mean = torch.tensor(imgs[tr].mean((0, 1, 2)), dtype=torch.float32).view(3, 1, 1)
        std = torch.tensor(imgs[tr].std((0, 1, 2)) + 1e-6, dtype=torch.float32).view(3, 1, 1)

        dtr = DataLoader(Crops(imgs[tr], labels[tr], True, mean, std),
                         batch_size=args.batch, shuffle=True, drop_last=False)
        dte = DataLoader(Crops(imgs[te], labels[te], False, mean, std),
                         batch_size=args.batch)

        model = build_model(device)
        w = torch.tensor([1.0, (labels[tr] == 0).sum() / max((labels[tr] == 1).sum(), 1)],
                         dtype=torch.float32, device=device)
        crit = nn.CrossEntropyLoss(weight=w)
        opt = torch.optim.AdamW([
            {"params": model.layer4.parameters(), "lr": 1e-4},
            {"params": model.fc.parameters(), "lr": 1e-3}], weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

        for ep in range(args.epochs):
            model.train()
            for xb, yb in dtr:
                xb, yb = xb.to(device), yb.to(device)
                opt.zero_grad()
                loss = crit(model(xb), yb)
                loss.backward(); opt.step()
            sched.step()

        model.eval()
        P, Y = [], []
        with torch.no_grad():
            for xb, yb in dte:
                P.append(model(xb.to(device)).argmax(1).cpu().numpy()); Y.append(yb.numpy())
        P, Y = np.concatenate(P), np.concatenate(Y)
        for i, idx in enumerate(te):
            preds_out[names[idx]] = {"true": int(Y[i]), "pred": int(P[i]), "fold": int(f)}
        ba, f1 = balanced_accuracy_score(Y, P), f1_score(Y, P, zero_division=0)
        cm_tot += confusion_matrix(Y, P, labels=[0, 1])
        all_ba.append(ba); all_f1.append(f1)
        print(f"  fold {f}: n={len(te):3d}  balanced acc {ba:.3f}  Esca F1 {f1:.3f}")
        torch.save(model.state_dict(),
                   os.path.join(args.dataset, f"resnet18_{args.input}_fold{f}.pt"))

    ba, f1 = np.array(all_ba), np.array(all_f1)
    print(f"\nResNet-18 ({args.input}):  balanced acc {ba.mean():.3f} +- {ba.std():.3f}"
          f"   Esca F1 {f1.mean():.3f} +- {f1.std():.3f}")
    print(f"pooled confusion (rows true healthy/esca):\n"
          f"  healthy [{cm_tot[0,0]:3d} {cm_tot[0,1]:3d}]\n  esca    [{cm_tot[1,0]:3d} {cm_tot[1,1]:3d}]")

    with open(os.path.join(args.dataset, f"resnet_results_{args.input}.json"), "w") as fh:
        json.dump({"ba_mean": float(ba.mean()), "ba_std": float(ba.std()),
                   "f1_mean": float(f1.mean()), "f1_std": float(f1.std()),
                   "ba_folds": ba.tolist(), "f1_folds": f1.tolist(),
                   "confusion": cm_tot.tolist(), "predictions": preds_out}, fh, indent=2)
    print(f"-> {args.dataset}/resnet_results_{args.input}.json")


if __name__ == "__main__":
    main()
