#!/usr/bin/env python3
"""
Transfer test: train on session 1, test on session 2.

This is the question five-fold cross-validation cannot answer - does the model
hold up on vines, lighting and a day it has never seen? Train and test here are
separated by capture session, not by a random split, so nothing about session 2
is available during training (not the folds, not the feature scaling, not the
threshold cut-off, not the channel statistics).

    python transfer_test.py              # all methods
    python transfer_test.py --skip-cnn   # baselines only, no training
"""
import argparse, csv, json, os, random
import numpy as np, cv2, torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import balanced_accuracy_score, f1_score, confusion_matrix

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEED, SIZE, LOAD = 42, 224, 256
TRAIN_SESSION, TEST_SESSION = "Photo", "Photo_2"
PRESPECIFIED = "index_nr_mean"


def report(name, y, p):
    cm = confusion_matrix(y, p, labels=[0, 1])
    print(f"{name:28s} bal.acc {balanced_accuracy_score(y,p):.3f}   "
          f"Esca F1 {f1_score(y,p,zero_division=0):.3f}   "
          f"healthy[{cm[0,0]:3d} {cm[0,1]:3d}] esca[{cm[1,0]:3d} {cm[1,1]:3d}]")
    return {"ba": float(balanced_accuracy_score(y, p)),
            "f1": float(f1_score(y, p, zero_division=0)), "cm": cm.tolist()}


def best_threshold(v, y):
    best = (-1.0, 0.0, 1)
    for t in np.unique(v):
        for s in (1, -1):
            ba = balanced_accuracy_score(y, ((v * s) >= (t * s)).astype(int))
            if ba > best[0]:
                best = (ba, t, s)
    return best[1], best[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=os.path.join(ROOT, "dataset"))
    ap.add_argument("--input", default="crops")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--skip-cnn", action="store_true")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    man = {r["jpg"].replace(".JPG", ".tif"): r["session"]
           for r in csv.DictReader(open(os.path.join(args.dataset, "manifest.csv")))}
    rows = list(csv.DictReader(open(os.path.join(args.dataset, "features.csv"))))
    names = [k for k in rows[0] if k not in ("tif", "label", "valid_frac")]
    sess = np.array([man.get(r["tif"], "?") for r in rows])
    X = np.array([[float(r[k]) for k in names] for r in rows])
    y = np.array([1 if r["label"] == "esca" else 0 for r in rows])
    tr, te = sess == TRAIN_SESSION, sess == TEST_SESSION

    print(f"train on {TRAIN_SESSION}: {tr.sum()} crops ({y[tr].sum()} esca, {(1-y[tr]).sum()} healthy)")
    print(f"test  on {TEST_SESSION}: {te.sum()} crops ({y[te].sum()} esca, {(1-y[te]).sum()} healthy)\n")

    out = {}
    j = names.index(PRESPECIFIED)
    t, s = best_threshold(X[tr, j], y[tr])
    out["B1 index threshold"] = report("B1 index threshold", y[te],
                                       ((X[te, j] * s) >= (t * s)).astype(int))
    scores = []
    for k in range(X.shape[1]):
        tk, sk = best_threshold(X[tr, k], y[tr])
        scores.append((balanced_accuracy_score(y[tr], ((X[tr, k]*sk) >= (tk*sk)).astype(int)), k, tk, sk))
    _, k, tk, sk = max(scores)
    out["B2 best-feature threshold"] = report(f"B2 threshold ({names[k]})", y[te],
                                              ((X[te, k] * sk) >= (tk * sk)).astype(int))
    lr = make_pipeline(StandardScaler(), LogisticRegression(
        max_iter=2000, class_weight="balanced", random_state=SEED))
    lr.fit(X[tr], y[tr])
    out["B3 logistic regression"] = report("B3 logistic regression", y[te], lr.predict(X[te]))

    if args.skip_cnn:
        json.dump(out, open(os.path.join(args.dataset, "transfer_results.json"), "w"), indent=2)
        return

    sd = args.seed
    random.seed(sd); np.random.seed(sd); torch.manual_seed(sd)
    from torchvision.models import resnet18, ResNet18_Weights
    from torchvision.transforms import v2
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    imgs = []
    for r in rows:
        p = os.path.join(args.dataset, args.input, r["label"], r["tif"])
        im = cv2.imread(p, cv2.IMREAD_UNCHANGED)[..., ::-1].astype(np.float32) / 65535.0
        imgs.append(cv2.resize(im, (LOAD, LOAD), interpolation=cv2.INTER_AREA))
    imgs = np.stack(imgs)
    mean = torch.tensor(imgs[tr].mean((0, 1, 2)), dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(imgs[tr].std((0, 1, 2)) + 1e-6, dtype=torch.float32).view(3, 1, 1)

    aug = v2.Compose([v2.RandomResizedCrop(SIZE, scale=(0.7, 1.0), ratio=(0.85, 1.18), antialias=True),
                      v2.RandomHorizontalFlip(), v2.RandomVerticalFlip(), v2.RandomRotation(20)])
    ctr = v2.CenterCrop(SIZE)

    class DS(torch.utils.data.Dataset):
        def __init__(self, idx, train):
            self.idx, self.train = np.where(idx)[0], train
        def __len__(self): return len(self.idx)
        def __getitem__(self, i):
            k = self.idx[i]
            x = torch.from_numpy(imgs[k]).permute(2, 0, 1)
            x = aug(x) if self.train else ctr(x)
            return (x - mean) / std, int(y[k])

    m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    for p_ in m.parameters(): p_.requires_grad = False
    for p_ in m.layer4.parameters(): p_.requires_grad = True
    m.fc = nn.Linear(512, 2); m = m.to(dev)
    w = torch.tensor([1.0, (y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1)],
                     dtype=torch.float32, device=dev)
    crit = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW([{"params": m.layer4.parameters(), "lr": 1e-4},
                             {"params": m.fc.parameters(), "lr": 1e-3}], weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    dl = DataLoader(DS(tr, True), batch_size=16, shuffle=True)
    for _ in range(args.epochs):
        m.train()
        for xb, yb in dl:
            xb, yb = xb.to(dev), yb.to(dev)
            opt.zero_grad(); crit(m(xb), yb).backward(); opt.step()
        sch.step()
    m.eval(); P = []
    with torch.no_grad():
        for xb, _ in DataLoader(DS(te, False), batch_size=16):
            P.append(m(xb.to(dev)).argmax(1).cpu().numpy())
    out["R2 ResNet-18"] = report("R2 ResNet-18", y[te], np.concatenate(P))
    torch.save(m.state_dict(), os.path.join(args.dataset, f"resnet18_transfer_seed{sd}.pt"))
    json.dump(out, open(os.path.join(args.dataset, "transfer_results.json"), "w"), indent=2)
    print(f"\n-> {args.dataset}/transfer_results.json")


if __name__ == "__main__":
    main()
