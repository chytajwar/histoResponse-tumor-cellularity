# Part 3: trains the U-Net to reproduce the Otsu mask and saves its predicted masks
import os
import json
import time

import numpy as np
import pandas as pd
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from skimage.color import rgb2hed
from skimage.filters import threshold_otsu
from scipy.stats import spearmanr

import common as c
import models as m

OUT = os.path.join(c.OUT_DIR, "part3_unet")
UNET_MASK_DIR = os.path.join(c.CACHE_DIR, "unet_mask")
SIZE = 256
BATCH_SIZE = 16
MAX_EPOCHS = 40
PATIENCE = 8
LR = 1e-4


class MaskDataset(Dataset):
    # stain normalized patch -> Otsu mask (the U-Net learns to copy the Otsu mask)
    def __init__(self, names, train=False):
        self.names = list(names)
        self.train = train

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        norm, mask = c.load_cached(self.names[i])
        x, y = m.image_tensor(norm, SIZE), m.mask_tensor(mask, SIZE)
        if self.train:
            x, y = m.augment(x, y)
        return x, y


def dice(a, b):
    total = a.sum() + b.sum()
    return 1.0 if total == 0 else 2 * np.logical_and(a, b).sum() / total


def iou(a, b):
    union = np.logical_or(a, b).sum()
    return 1.0 if union == 0 else np.logical_and(a, b).sum() / union


def hematoxylin_mask(img_rgb):
    # independent reference: Otsu on the hematoxylin channel from color deconvolution
    h = rgb2hed(img_rgb)[:, :, 0]
    mask = (h > threshold_otsu(h)).astype(np.uint8) * 255
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def train_unet(fit_names, held_names):
    m.set_seed(c.SEED)
    train_loader = DataLoader(MaskDataset(fit_names, train=True), batch_size=BATCH_SIZE,
                              shuffle=True, num_workers=4)
    held_loader = DataLoader(MaskDataset(held_names), batch_size=BATCH_SIZE, num_workers=4)

    model = m.UNet().to(m.DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2)

    best, best_state, wait, history = -1, None, 0, []
    t0 = time.time()
    for epoch in range(1, MAX_EPOCHS + 1):
        start = time.time()
        model.train()
        total = 0
        for x, y in train_loader:
            x, y = x.to(m.DEVICE), y.to(m.DEVICE)
            logits = model(x)
            loss = F.binary_cross_entropy_with_logits(logits, y) + m.dice_loss(logits, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(x)
        train_loss = total / len(train_loader.dataset)

        # Dice against the Otsu mask on the 5 held-out patients, used for early stopping
        model.eval()
        scores = []
        with torch.no_grad():
            for x, y in held_loader:
                pred = (torch.sigmoid(model(x.to(m.DEVICE))) > 0.5).cpu().numpy()
                scores += [dice(p, t) for p, t in zip(pred, y.numpy() > 0)]
        held_dice = float(np.mean(scores))
        sched.step(held_dice)

        history.append({"epoch": epoch, "train_loss": train_loss, "held_out_dice": held_dice,
                        "lr": opt.param_groups[0]["lr"], "seconds": round(time.time() - start)})
        print(f"epoch {epoch}  train loss {train_loss:.4f}  held-out Dice {held_dice:.4f}  "
              f"({time.time() - start:.0f}s)")
        if held_dice > best:
            best, wait = held_dice, 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE:
                print("early stopping")
                break

    h = pd.DataFrame(history)
    summary = {"epochs_run": len(h), "best_epoch": int(h.loc[h["held_out_dice"].idxmax(), "epoch"]),
               "best_held_out_dice": round(best, 4), "max_epochs": MAX_EPOCHS, "patience": PATIENCE,
               "start_lr": LR, "batch_size": BATCH_SIZE, "image_size": SIZE,
               "training_minutes": round((time.time() - t0) / 60, 1), "gpu": torch.cuda.get_device_name(m.DEVICE) if m.DEVICE.type == "cuda" else "cpu"}
    print(summary)
    with open(os.path.join(OUT, "training_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    model.load_state_dict(best_state)
    torch.save(best_state, os.path.join(OUT, "unet.pt"))
    pd.DataFrame(history).to_csv(os.path.join(OUT, "training_history.csv"), index=False)
    return model, history


def predict_masks(model, names):
    # predict at 256 x 256, then resize back to the original patch size
    model.eval()
    with torch.no_grad():
        for name in names:
            norm, _ = c.load_cached(name)
            x = m.image_tensor(norm, SIZE)[None].to(m.DEVICE)
            logits = F.interpolate(model(x), size=norm.shape[:2], mode="bilinear", align_corners=False)
            mask = (torch.sigmoid(logits)[0, 0] > 0.5).cpu().numpy().astype(np.uint8) * 255
            cv2.imwrite(os.path.join(UNET_MASK_DIR, name + ".png"), mask)


def load_unet_mask(name):
    return cv2.imread(os.path.join(UNET_MASK_DIR, name + ".png"), cv2.IMREAD_GRAYSCALE)


def plot_history(history):
    h = pd.DataFrame(history)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
    ax[0].plot(h["epoch"], h["train_loss"])
    ax[0].set_ylabel("Training loss (cross-entropy + Dice)")
    ax[1].plot(h["epoch"], h["held_out_dice"], color="tab:orange")
    ax[1].set_ylabel("Dice with Otsu mask (held-out patients)")
    for a in ax:
        a.set_xlabel("Epoch")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "training_curve.png"), dpi=200)
    plt.close()


def plot_examples(val):
    picks = [val.iloc[(val["y"] - t).abs().argmin()] for t in [0.05, 0.5, 0.9]]
    fig, ax = plt.subplots(3, 4, figsize=(12, 9))
    for i, row in enumerate(picks):
        norm, dip = c.load_cached(row["name"])
        imgs = [norm, dip, load_unet_mask(row["name"]), hematoxylin_mask(norm)]
        for j, img in enumerate(imgs):
            ax[i, j].imshow(img, cmap=None if j == 0 else "gray")
            ax[i, j].set_xticks([])
            ax[i, j].set_yticks([])
        ax[i, 0].set_ylabel(f"{row['name']}\ncellularity = {row['y']:.2f}")
    titles = ["Stain normalized patch", "Otsu mask", "U-Net mask", "Hematoxylin mask (reference)"]
    for j, t in enumerate(titles):
        ax[0, j].set_title(t)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "mask_examples.png"), dpi=200)
    plt.close()


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(UNET_MASK_DIR, exist_ok=True)
    print("device:", m.DEVICE)

    train, val = c.load_labels()
    fit, held = c.internal_split(train)

    model_path = os.path.join(OUT, "unet.pt")
    if os.path.exists(model_path):
        print("loading trained U-Net from", model_path)
        model = m.UNet().to(m.DEVICE)
        model.load_state_dict(torch.load(model_path, map_location=m.DEVICE))
    else:
        model, history = train_unet(fit["name"], held["name"])
        plot_history(history)

    print("saving U-Net masks for all patches")
    predict_masks(model, list(train["name"]) + list(val["name"]))

    # U-Net vs Otsu mask on the held-out patients: how well the U-Net learned to copy it
    rows = []
    for name in held["name"]:
        _, dip = c.load_cached(name)
        un = load_unet_mask(name)
        rows.append({"dice": dice(un > 0, dip > 0), "iou": iou(un > 0, dip > 0)})
    held_scores = pd.DataFrame(rows)

    # all 185 validation patches: both masks against the hematoxylin reference
    per_patch = []
    for _, row in val.iterrows():
        norm, dip = c.load_cached(row["name"])
        un, hem = load_unet_mask(row["name"]) > 0, hematoxylin_mask(norm) > 0
        dip = dip > 0
        per_patch.append({"name": row["name"], "slide": row["slide"], "y": row["y"],
                          "dip_vs_hem_dice": dice(dip, hem), "dip_vs_hem_iou": iou(dip, hem),
                          "unet_vs_hem_dice": dice(un, hem), "unet_vs_hem_iou": iou(un, hem),
                          "unet_vs_dip_dice": dice(un, dip), "unet_vs_dip_iou": iou(un, dip),
                          "dip_fraction": dip.mean(), "unet_fraction": un.mean(), "hem_fraction": hem.mean()})
    per_patch = pd.DataFrame(per_patch)
    per_patch.round(4).to_csv(os.path.join(OUT, "mask_scores_validation.csv"), index=False)

    table = [
        ("U-Net vs Otsu mask", "Held-out patients", len(held_scores), held_scores["dice"], held_scores["iou"]),
        ("U-Net vs Otsu mask", "Official validation set", len(per_patch), per_patch["unet_vs_dip_dice"], per_patch["unet_vs_dip_iou"]),
        ("Otsu mask vs hematoxylin mask", "Official validation set", len(per_patch), per_patch["dip_vs_hem_dice"], per_patch["dip_vs_hem_iou"]),
        ("U-Net vs hematoxylin mask", "Official validation set", len(per_patch), per_patch["unet_vs_hem_dice"], per_patch["unet_vs_hem_iou"]),
    ]
    table = pd.DataFrame([{"comparison": a, "patches from": b, "patches": n,
                           "Dice mean": round(d.mean(), 3), "Dice sd": round(d.std(), 3),
                           "IoU mean": round(j.mean(), 3), "IoU sd": round(j.std(), 3)} for a, b, n, d, j in table])
    table.to_csv(os.path.join(OUT, "mask_quality.csv"), index=False)
    print(table.to_string(index=False))

    # does the share of the patch covered by each mask follow the true cellularity?
    corr = {k: round(spearmanr(per_patch[k + "_fraction"], per_patch["y"])[0], 3) for k in ["dip", "unet", "hem"]}
    print("Spearman correlation of mask fraction with cellularity (validation):", corr)
    with open(os.path.join(OUT, "mask_fraction_correlation.json"), "w") as f:
        json.dump(corr, f, indent=2)

    plot_examples(val)
    print("done, outputs in", OUT)


if __name__ == "__main__":
    main()
