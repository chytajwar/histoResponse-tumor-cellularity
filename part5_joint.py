# Part 5: trains the joint model, mask and cellularity; --no-seg drops the mask loss
import os
import sys
import json
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

import common as c
import models as m
from part3_unet import dice, iou, hematoxylin_mask, load_unet_mask

# control run: python part5_joint.py --no-seg (same network, cellularity loss only)
NO_SEG = "--no-seg" in sys.argv
OUT = os.path.join(c.OUT_DIR, "part5_joint_no_seg" if NO_SEG else "part5_joint")
# same settings as the U-Net in part 3; early stopping on held-out MSE like part 4
SEEDS = [1, 2, 3]
SIZE = 256
BATCH_SIZE = 16
MAX_EPOCHS = 40
PATIENCE = 8
LR = 1e-4
SEG_WEIGHT = 0.0 if NO_SEG else 1.0
REG_WEIGHT = 1.0


class JointUNet(m.UNet):
    # the part 3 U-Net with a second head on the bottleneck that predicts cellularity
    def __init__(self, base=32):
        super().__init__(base=base)
        self.reg_head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                      nn.Linear(base * 16, 128), nn.ReLU(inplace=True), nn.Dropout(0.3),
                                      nn.Linear(128, 1), nn.Sigmoid())

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))
        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.out_conv(d1), self.reg_head(b).squeeze(1)


class JointDataset(Dataset):
    # stain normalized patch -> (Otsu mask, cellularity)
    def __init__(self, df, train=False):
        self.names, self.y = list(df["name"]), df["y"].values.astype(np.float32)
        self.train = train

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        norm, mask = c.load_cached(self.names[i])
        x, t = m.image_tensor(norm, SIZE), m.mask_tensor(mask, SIZE)
        if self.train:
            x, t = m.augment(x, t)
        return x, t, self.y[i]


def predict(model, loader):
    model.eval()
    preds, dices = [], []
    with torch.no_grad():
        for x, t, _ in loader:
            logits, y = model(x.to(m.DEVICE))
            preds.append(y.cpu().numpy())
            seg = (torch.sigmoid(logits) > 0.5).cpu().numpy()
            dices += [dice(p, q) for p, q in zip(seg, t.numpy() > 0)]
    return np.concatenate(preds), float(np.mean(dices))


def joint_mask(model, name):
    # predict at 256 x 256, then resize back to the original patch size (as in part 3)
    norm, _ = c.load_cached(name)
    with torch.no_grad():
        logits, _ = model(m.image_tensor(norm, SIZE)[None].to(m.DEVICE))
        logits = F.interpolate(logits, size=norm.shape[:2], mode="bilinear", align_corners=False)
    return (torch.sigmoid(logits)[0, 0] > 0.5).cpu().numpy()


def train_one(seed, fit, held, val):
    m.set_seed(seed)
    run_dir = os.path.join(OUT, f"joint_seed{seed}")
    os.makedirs(run_dir, exist_ok=True)

    train_loader = DataLoader(JointDataset(fit, train=True), batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    held_loader = DataLoader(JointDataset(held), batch_size=BATCH_SIZE, num_workers=4)
    val_loader = DataLoader(JointDataset(val), batch_size=BATCH_SIZE, num_workers=4)

    model = JointUNet().to(m.DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=2)
    mse = nn.MSELoss()

    best, best_state, wait, history = 1e9, None, 0, []
    t0 = time.time()
    for epoch in range(1, MAX_EPOCHS + 1):
        start = time.time()
        model.train()
        seg_total, reg_total = 0, 0
        for x, t, y in train_loader:
            x, t, y = x.to(m.DEVICE), t.to(m.DEVICE), y.to(m.DEVICE)
            logits, pred = model(x)
            seg_loss = F.binary_cross_entropy_with_logits(logits, t) + m.dice_loss(logits, t)
            reg_loss = mse(pred, y)
            loss = SEG_WEIGHT * seg_loss + REG_WEIGHT * reg_loss
            opt.zero_grad()
            loss.backward()
            opt.step()
            seg_total += seg_loss.item() * len(x)
            reg_total += reg_loss.item() * len(x)

        # held-out patients: cellularity MSE decides the learning rate drops and early stopping
        p_held, held_dice = predict(model, held_loader)
        held_mse = float(np.mean((p_held - held["y"].values) ** 2))
        sched.step(held_mse)
        history.append({"epoch": epoch, "train_seg_loss": seg_total / len(fit), "train_mse": reg_total / len(fit),
                        "held_out_mse": held_mse, "held_out_dice": held_dice,
                        "lr": opt.param_groups[0]["lr"], "seconds": round(time.time() - start)})
        print(f"  epoch {epoch}  train seg loss {seg_total / len(fit):.4f}  train MSE {reg_total / len(fit):.4f}  "
              f"held-out MSE {held_mse:.4f}  held-out Dice {held_dice:.3f}  ({time.time() - start:.0f}s)")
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
        torch.save(best_state, os.path.join(run_dir, "joint.pt"))
    pd.DataFrame(history).to_csv(os.path.join(run_dir, "training_history.csv"), index=False)

    p_val, _ = predict(model, val_loader)
    pd.DataFrame({"name": val["name"], "slide": val["slide"], "y": val["y"], "pred": p_val}).to_csv(
        os.path.join(run_dir, "val_predictions.csv"), index=False)

    # the joint model's mask on the validation set, against the Otsu mask, the part 3 U-Net and hematoxylin
    rows = []
    model.eval()
    if SEG_WEIGHT > 0:
        for name in val["name"]:
            norm, dip = c.load_cached(name)
            jm, dip, un, hem = joint_mask(model, name), dip > 0, load_unet_mask(name) > 0, hematoxylin_mask(norm) > 0
            rows.append({"name": name, "vs_dip_dice": dice(jm, dip), "vs_dip_iou": iou(jm, dip),
                         "vs_unet_dice": dice(jm, un), "vs_unet_iou": iou(jm, un),
                         "vs_hem_dice": dice(jm, hem), "vs_hem_iou": iou(jm, hem), "mask_fraction": jm.mean()})
        masks = pd.DataFrame(rows)
        masks.round(4).to_csv(os.path.join(run_dir, "mask_scores_validation.csv"), index=False)

    h = pd.DataFrame(history)
    result = {"model": "joint" if SEG_WEIGHT > 0 else "no_seg", "seed": seed, "epochs_run": len(h),
              "best_epoch": int(h.loc[h["held_out_mse"].idxmin(), "epoch"]),
              "best_held_out_mse": round(best, 4), "training_minutes": round(minutes, 1),
              "gpu": torch.cuda.get_device_name(m.DEVICE) if m.DEVICE.type == "cuda" else "cpu"}
    result.update({k: round(v, 4) for k, v in c.metrics(val["y"].values, p_val).items()})
    if SEG_WEIGHT > 0:
        result.update({k: round(masks[k].mean(), 4) for k in masks.columns if k != "name"})
    with open(os.path.join(run_dir, "summary.json"), "w") as f:
        json.dump(result, f, indent=2)
    return result, model


def plot_curves():
    n = 2 if SEG_WEIGHT > 0 else 1
    fig, ax = plt.subplots(1, n, figsize=(5 * n, 4), squeeze=False)
    ax = ax[0]
    for seed in SEEDS:
        path = os.path.join(OUT, f"joint_seed{seed}", "training_history.csv")
        if os.path.exists(path):
            h = pd.read_csv(path)
            ax[0].plot(h["epoch"], h["held_out_mse"], label=f"Seed {seed}")
            if n == 2:
                ax[1].plot(h["epoch"], h["held_out_dice"], label=f"Seed {seed}")
    ax[0].set_ylabel("Mean squared error (held-out patients)")
    if n == 2:
        ax[1].set_ylabel("Dice with Otsu mask (held-out patients)")
    for a in ax:
        a.set_xlabel("Epoch")
        a.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "training_curves.png"), dpi=200)
    plt.close()


def plot_examples(model, val):
    picks = [val.iloc[(val["y"] - t).abs().argmin()] for t in [0.05, 0.5, 0.9]]
    fig, ax = plt.subplots(3, 4, figsize=(12, 9))
    for i, row in enumerate(picks):
        norm, dip = c.load_cached(row["name"])
        imgs = [norm, dip, load_unet_mask(row["name"]), joint_mask(model, row["name"])]
        for j, img in enumerate(imgs):
            ax[i, j].imshow(img, cmap=None if j == 0 else "gray")
            ax[i, j].set_xticks([])
            ax[i, j].set_yticks([])
        ax[i, 0].set_ylabel(f"{row['name']}\ncellularity = {row['y']:.2f}")
    titles = ["Stain normalized patch", "Otsu mask", "U-Net mask (part 3)", "Joint model mask"]
    for j, t in enumerate(titles):
        ax[0, j].set_title(t)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "mask_examples.png"), dpi=200)
    plt.close()


def main():
    os.makedirs(OUT, exist_ok=True)
    print("device:", m.DEVICE, " mask loss weight:", SEG_WEIGHT)
    train, val = c.load_labels()
    fit, held = c.internal_split(train)

    for seed in SEEDS:
        if os.path.exists(os.path.join(OUT, f"joint_seed{seed}", "summary.json")):
            print(f"seed {seed} already done, skipping")
            continue
        print(f"training joint model, seed {seed}")
        r, model = train_one(seed, fit, held, val)
        print(f"seed {seed}: PK {r['PK']:.3f}  ICC(3,1) {r['ICC(3,1)']:.3f}  ICC(2,1) {r['ICC(2,1)']:.3f}  "
              f"MSE {r['MSE']:.4f}  ({r['training_minutes']} min)")
        if seed == SEEDS[0] and SEG_WEIGHT > 0:
            plot_examples(model, val)

    runs = pd.DataFrame([json.load(open(os.path.join(OUT, f"joint_seed{s}", "summary.json")))
                         for s in SEEDS if os.path.exists(os.path.join(OUT, f"joint_seed{s}", "summary.json"))])
    runs.to_csv(os.path.join(OUT, "all_runs.csv"), index=False)
    cols = ["PK", "ICC(3,1)", "ICC(2,1)", "MSE", "vs_dip_dice", "vs_dip_iou", "vs_unet_dice", "vs_unet_iou",
            "vs_hem_dice", "vs_hem_iou", "best_epoch", "training_minutes"]
    cols = [k for k in cols if k in runs.columns]
    summary = runs[cols].agg(["mean", "std"]).round(4)
    summary.to_csv(os.path.join(OUT, "summary.csv"))
    print(summary.T.to_string())

    print("total training time (minutes):", round(runs["training_minutes"].sum(), 1))
    plot_curves()
    print("done, outputs in", OUT)


if __name__ == "__main__":
    main()
