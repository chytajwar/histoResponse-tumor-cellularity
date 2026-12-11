# Part 1: stain normalizes every patch, builds the Otsu mask and caches both
import os
import json
from multiprocessing import Pool

import numpy as np
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import common as c

OUT = os.path.join(c.OUT_DIR, "part1_preprocess")


def process(args):
    # normalize one patch and make its mask; skipped if already saved from an earlier run
    name, img_dir = args
    norm_path, mask_path = c.cache_paths(name)
    if os.path.exists(norm_path) and os.path.exists(mask_path):
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
    else:
        img = c.read_rgb(os.path.join(img_dir, name + ".tif"))
        norm = c.macenko(img)
        mask = c.nuclear_mask(norm)
        cv2.imwrite(norm_path, cv2.cvtColor(norm, cv2.COLOR_RGB2BGR))
        cv2.imwrite(mask_path, mask)
    return name, (mask > 0).mean()


def plot_labels(train, val):
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
    ax[0].hist(train["y"], bins=20, color="tab:blue", edgecolor="black")
    ax[0].set_title(f"Training set ({len(train)} patches)")
    ax[1].hist(val["y"], bins=20, color="tab:orange", edgecolor="black")
    ax[1].set_title(f"Official validation set ({len(val)} patches)")
    for a in ax:
        a.set_xlabel("Tumor cellularity")
        a.set_ylabel("Number of patches")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "label_distribution.png"), dpi=200)
    plt.close()


def plot_examples(train):
    # one low, one medium and one high cellularity patch
    picks = []
    for target in [0.05, 0.5, 0.9]:
        picks.append(train.iloc[(train["y"] - target).abs().argmin()])
    fig, ax = plt.subplots(3, 3, figsize=(9, 9))
    for i, row in enumerate(picks):
        raw = c.read_rgb(os.path.join(c.TRAIN_DIR, row["name"] + ".tif"))
        norm, mask = c.load_cached(row["name"])
        ax[i, 0].imshow(raw)
        ax[i, 1].imshow(norm)
        ax[i, 2].imshow(mask, cmap="gray")
        ax[i, 0].set_ylabel(f"{row['name']}\ncellularity = {row['y']:.2f}")
    for j, title in enumerate(["Original", "Stain normalized (Macenko)", "Otsu mask"]):
        ax[0, j].set_title(title)
    for a in ax.ravel():
        a.set_xticks([])
        a.set_yticks([])
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "preprocessing_examples.png"), dpi=200)
    plt.close()


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(os.path.join(c.CACHE_DIR, "norm"), exist_ok=True)
    os.makedirs(os.path.join(c.CACHE_DIR, "mask"), exist_ok=True)

    train, val = c.load_labels()
    fit, inner = c.internal_split(train)

    # all training and validation patches, processed in parallel
    jobs = [(n, c.TRAIN_DIR) for n in train["name"]] + [(n, c.VAL_DIR) for n in val["name"]]
    print(f"processing {len(jobs)} patches")
    with Pool(min(8, os.cpu_count())) as pool:
        mask_frac = dict(pool.map(process, jobs, chunksize=16))

    # share of each patch covered by the mask, a quick check that the masks look sensible
    train["mask_fraction"] = train["name"].map(mask_frac)
    val["mask_fraction"] = val["name"].map(mask_frac)

    # numbers for the data section of the report
    summary = {
        "train_patches": len(train),
        "train_slides": int(train["slide"].nunique()),
        "train_patients": int(train["patient"].nunique()),
        "model_training_patients": sorted(int(p) for p in fit["patient"].unique()),
        "held_out_patients": sorted(int(p) for p in inner["patient"].unique()),
        "held_out_patches": len(inner),
        "val_patches": len(val),
        "val_slides": int(val["slide"].nunique()),
        "val_slides_unknown_patient": sorted(int(s) for s in val.loc[val["patient"] == -1, "slide"].unique()),
        "val_known_patients": sorted(int(p) for p in val["patient"].unique() if p != -1),
        "patient_overlap_train_val": len(set(train["patient"]) & set(val["patient"])),
        "train_y_mean": round(train["y"].mean(), 3),
        "val_y_mean": round(val["y"].mean(), 3),
        "mean_mask_fraction_train": round(train["mask_fraction"].mean(), 3),
        "mean_mask_fraction_val": round(val["mask_fraction"].mean(), 3),
    }
    for k, v in summary.items():
        print(f"{k}: {v}")
    with open(os.path.join(OUT, "dataset_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    train.to_csv(os.path.join(OUT, "train_index.csv"), index=False)
    val.to_csv(os.path.join(OUT, "val_index.csv"), index=False)

    plot_labels(train, val)
    plot_examples(train)
    print("done, outputs in", OUT)


if __name__ == "__main__":
    main()
