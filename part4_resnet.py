# Part 4: trains ResNet-18 on the five input types, three seeds each
import os
import json
import time
import argparse

import numpy as np
import pandas as pd
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

import common as c
import models as m

OUT = os.path.join(c.OUT_DIR, "part4_resnet")
UNET_MASK_DIR = os.path.join(c.CACHE_DIR, "unet_mask")
INPUTS = ["raw", "stain_norm", "dip_mask", "unet_mask", "rgb_mask"]
NICE = {"raw": "Raw patch", "stain_norm": "Stain normalized", "dip_mask": "Otsu mask",
        "unet_mask": "U-Net mask", "rgb_mask": "Raw patch + Otsu mask"}
SEEDS = [1, 2, 3]
SIZE = 224
BATCH_SIZE = 32
MAX_EPOCHS = 40
PATIENCE = 8
LR = 1e-4


def load_input(name, img_dir, kind):
    if kind in ("raw", "rgb_mask"):
        img = c.read_rgb(os.path.join(img_dir, name + ".tif"))
    if kind == "raw":
        return m.image_tensor(img, SIZE)
    if kind == "rgb_mask":
        _, mask = c.load_cached(name)
        return torch.cat([m.image_tensor(img, SIZE), m.mask_tensor(mask, SIZE) * 2 - 1])
    norm, mask = c.load_cached(name)
    if kind == "stain_norm":
        return m.image_tensor(norm, SIZE)
    if kind == "unet_mask":
        mask = cv2.imread(os.path.join(UNET_MASK_DIR, name + ".png"), cv2.IMREAD_GRAYSCALE)
    # masks are given to the network as a gray 3-channel image
    return m.image_tensor(cv2.cvtColor(mask, cv2.COLOR_GRAY2RGB), SIZE)


class PatchDataset(Dataset):
    def __init__(self, df, img_dir, kind, train=False):
        self.names, self.y = list(df["name"]), df["y"].values.astype(np.float32)
        self.img_dir, self.kind, self.train = img_dir, kind, train

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        x = load_input(self.names[i], self.img_dir, self.kind)
        if self.train:
            x = m.augment(x)[0]
        return x, self.y[i]


def predict(model, loader):
    model.eval()
    preds = []
    with torch.no_grad():
        for x, _ in loader:
            preds.append(model(x.to(m.DEVICE)).squeeze(1).cpu().numpy())
    return np.concatenate(preds)


def train_one(kind, seed, fit, held, val):
    m.set_seed(seed)
    run_dir = os.path.join(OUT, f"{kind}_seed{seed}")
    os.makedirs(run_dir, exist_ok=True)

    train_loader = DataLoader(PatchDataset(fit, c.TRAIN_DIR, kind, train=True), batch_size=BATCH_SIZE,
                              shuffle=True, num_workers=4)
    held_loader = DataLoader(PatchDataset(held, c.TRAIN_DIR, kind), batch_size=BATCH_SIZE, num_workers=4)
    val_loader = DataLoader(PatchDataset(val, c.VAL_DIR, kind), batch_size=BATCH_SIZE, num_workers=4)

    model = m.build_resnet(4 if kind == "rgb_mask" else 3).to(m.DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=2)
    loss_fn = nn.MSELoss()

    best, best_state, wait, history = 1e9, None, 0, []
    t0 = time.time()
    for epoch in range(1, MAX_EPOCHS + 1):
        start = time.time()
        model.train()
        total = 0
        for x, y in train_loader:
            x, y = x.to(m.DEVICE), y.to(m.DEVICE)
            loss = loss_fn(model(x).squeeze(1), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(x)

        # held-out patients decide the learning rate drops and early stopping
        held_mse = float(np.mean((predict(model, held_loader) - held["y"].values) ** 2))
        sched.step(held_mse)
        history.append({"epoch": epoch, "train_mse": total / len(fit), "held_out_mse": held_mse,
                        "lr": opt.param_groups[0]["lr"], "seconds": round(time.time() - start)})
        print(f"  epoch {epoch}  train MSE {total / len(fit):.4f}  held-out MSE {held_mse:.4f}  "
              f"({time.time() - start:.0f}s)")
        if held_mse < best:
            best, wait = held_mse, 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE:
                print("  early stopping")
                break
    minutes = (time.time() - t0) / 60

    model.load_state_dict(best_state)
    if seed == SEEDS[0]:
        # one model per input is kept for Grad-CAM in part 6
        torch.save(best_state, os.path.join(run_dir, "resnet18.pt"))
    pd.DataFrame(history).to_csv(os.path.join(run_dir, "training_history.csv"), index=False)

    p_val = predict(model, val_loader)
    pd.DataFrame({"name": val["name"], "slide": val["slide"], "y": val["y"], "pred": p_val}).to_csv(
        os.path.join(run_dir, "val_predictions.csv"), index=False)

    h = pd.DataFrame(history)
    result = {"input": kind, "seed": seed, "epochs_run": len(h),
              "best_epoch": int(h.loc[h["held_out_mse"].idxmin(), "epoch"]),
              "best_held_out_mse": round(best, 4), "training_minutes": round(minutes, 1)}
    result.update({k: round(v, 4) for k, v in c.metrics(val["y"].values, p_val).items()})
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(result, f, indent=2)
    return result


def plot_curves():
    fig, ax = plt.subplots(figsize=(6, 4))
    for kind in INPUTS:
        path = os.path.join(OUT, f"{kind}_seed{SEEDS[0]}", "training_history.csv")
        if os.path.exists(path):
            h = pd.read_csv(path)
            ax.plot(h["epoch"], h["held_out_mse"], label=NICE[kind])
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean squared error (held-out patients)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "training_curves.png"), dpi=200)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", nargs="+", default=INPUTS, choices=INPUTS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args, _ = parser.parse_known_args()

    os.makedirs(OUT, exist_ok=True)
    print("device:", m.DEVICE)
    train, val = c.load_labels()
    fit, held = c.internal_split(train)

    for kind in args.input:
        for seed in args.seeds:
            done = os.path.join(OUT, f"{kind}_seed{seed}", "summary.json")
            if os.path.exists(done):
                print(f"{kind} seed {seed} already done, skipping")
                continue
            print(f"training {kind}, seed {seed}")
            r = train_one(kind, seed, fit, held, val)
            print(f"{kind} seed {seed}: PK {r['PK']:.3f}  ICC(3,1) {r['ICC(3,1)']:.3f}  "
                  f"ICC(2,1) {r['ICC(2,1)']:.3f}  MSE {r['MSE']:.4f}  ({r['training_minutes']} min)")

    # collect every finished run
    runs = []
    for kind in INPUTS:
        for seed in SEEDS:
            path = os.path.join(OUT, f"{kind}_seed{seed}", "summary.json")
            if os.path.exists(path):
                runs.append(json.load(open(path)))
    runs = pd.DataFrame(runs)
    runs.to_csv(os.path.join(OUT, "all_runs.csv"), index=False)

    cols = ["PK", "ICC(3,1)", "ICC(2,1)", "MSE", "training_minutes"]
    summary = runs.groupby("input", sort=False)[cols].agg(["mean", "std"]).round(4)
    summary["seeds"] = runs.groupby("input", sort=False).size()
    summary.to_csv(os.path.join(OUT, "summary_by_input.csv"))
    print(summary.to_string())

    print("total training time (minutes):", round(runs["training_minutes"].sum(), 1))
    plot_curves()
    print("done, outputs in", OUT)


if __name__ == "__main__":
    main()
