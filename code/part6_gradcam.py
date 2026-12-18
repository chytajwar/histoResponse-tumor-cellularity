# Part 6: Grad-CAM attention of the seed 1 models, scored against the Otsu mask
import os
import time

import numpy as np
import pandas as pd
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from scipy.stats import wilcoxon
from captum.attr import LayerGradCam

import common as c
import models as m
from part4_resnet import load_input, NICE
from part5_joint import JointUNet, SIZE as JOINT_SIZE

OUT = os.path.join(c.OUT_DIR, "part6_gradcam")
# seed-1 model of every part 4 input, plus the joint model from part 5
MODELS = ["raw", "stain_norm", "dip_mask", "unet_mask", "rgb_mask", "joint"]
NICE = dict(NICE, joint="Joint model")
# these models are given a nuclear mask as input, so attention on the mask is expected
MASK_INPUT = ["dip_mask", "unet_mask", "rgb_mask"]
FIGURE_MODELS = ["raw", "stain_norm", "rgb_mask", "joint"]


class CellularityOnly(nn.Module):
    # the joint model returns (mask, cellularity); Grad-CAM needs only the cellularity output
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x)[1][:, None]


# loads the seed-1 model of one input type and a Grad-CAM object on its last layer before the output
def load_model(kind):
    if kind == "joint":
        net = JointUNet()
        net.load_state_dict(torch.load(os.path.join(c.OUT_DIR, "part5_joint", "joint_seed1", "joint.pt"),
                                       map_location="cpu", weights_only=True))
        model = CellularityOnly(net).to(m.DEVICE).eval()
        layer = model.net.bottleneck  # last layer before the cellularity head (16 x 16)
    else:
        model = m.build_resnet(4 if kind == "rgb_mask" else 3)
        model.load_state_dict(torch.load(os.path.join(c.OUT_DIR, "part4_resnet", f"{kind}_seed1", "resnet18.pt"),
                                         map_location="cpu", weights_only=True))
        model = model.to(m.DEVICE).eval()
        layer = model.layer4  # last convolutional block (7 x 7)
    return model, LayerGradCam(model, layer)


def model_input(kind, name):
    if kind == "joint":
        norm, _ = c.load_cached(name)
        return m.image_tensor(norm, JOINT_SIZE)
    return load_input(name, c.VAL_DIR, kind)


def gradcam(gc, x, size):
    # signed Grad-CAM for the cellularity output (no ReLU), resized to the patch size
    cam = gc.attribute(x[None].to(m.DEVICE), target=0, relu_attributions=False)
    cam = cam[0, 0].detach().cpu().numpy()
    return cv2.resize(cam, (size[1], size[0]), interpolation=cv2.INTER_LINEAR)


def share_inside(cam, mask):
    # share of all attention that falls inside the mask (no threshold needed)
    total = cam.sum()
    return np.nan if total <= 0 else cam[mask].sum() / total


# figure with a low, a medium and a high cellularity patch: Otsu mask and whole Grad-CAM map of four models
def plot_examples(val, cams):
    picks = [val.iloc[(val["y"] - t).abs().argmin()]["name"] for t in [0.05, 0.5, 0.9]]
    fig, ax = plt.subplots(3, 2 + len(FIGURE_MODELS), figsize=(3 * (2 + len(FIGURE_MODELS)), 9))
    for i, name in enumerate(picks):
        norm, dip = c.load_cached(name)
        ax[i, 0].imshow(norm)
        ax[i, 1].imshow(dip, cmap="gray")
        for j, kind in enumerate(FIGURE_MODELS):
            ax[i, j + 2].imshow(norm)
            ax[i, j + 2].imshow(cams[kind][name], cmap="jet", alpha=0.45)
        y = val.loc[val["name"] == name, "y"].values[0]
        ax[i, 0].set_ylabel(f"{name}\ncellularity = {y:.2f}")
    titles = ["Stain-normalized patch", "Otsu mask"] + [f"Whole Grad-CAM map:\n{NICE[k]}" for k in FIGURE_MODELS]
    for j, t in enumerate(titles):
        ax[0, j].set_title(t, fontsize=10)
    for a in ax.ravel():
        a.set_xticks([])
        a.set_yticks([])
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "gradcam_examples.png"), dpi=200)
    plt.close()


def main():
    os.makedirs(OUT, exist_ok=True)
    print("device:", m.DEVICE)
    _, val = c.load_labels()
    names = list(val["name"])

    # shuffled baseline: each patch is scored against the Otsu mask of another patch
    rng = np.random.RandomState(c.SEED)
    order = rng.permutation(len(names))
    other = {names[order[i]]: names[order[(i + 1) % len(names)]] for i in range(len(names))}

    masks = {n: c.load_cached(n)[1] > 0 for n in names}
    # patches closest to cellularity 0.05, 0.5 and 0.9, kept for the example figure
    picks = [val.iloc[(val["y"] - t).abs().argmin()]["name"] for t in [0.05, 0.5, 0.9]]
    cams_for_figure = {}
    rows = []
    t0 = time.time()
    for kind in MODELS:
        print("Grad-CAM for", kind)
        model, gc = load_model(kind)
        cams_for_figure[kind] = {}
        for name in names:
            mask = masks[name]
            cam = gradcam(gc, model_input(kind, name), mask.shape)
            # standard Grad-CAM keeps only regions that raise the prediction; it is all zero for many
            # low-cellularity patches, so the whole map (absolute value: raise or lower) is also scored on every patch,
            # and the negative map shows where the regions that lower the prediction are
            pos, neg, absolute = np.maximum(cam, 0), np.maximum(-cam, 0), np.abs(cam)
            # the other patch's mask is resized in case patch sizes differ
            shuffled = cv2.resize(masks[other[name]].astype(np.uint8), (mask.shape[1], mask.shape[0]),
                                  interpolation=cv2.INTER_NEAREST) > 0
            rows.append({"model": kind, "name": name, "mask_area": mask.mean(),
                         "shuffled_mask_area": shuffled.mean(),
                         "positive_in_mask": share_inside(pos, mask),
                         "positive_in_shuffled_mask": share_inside(pos, shuffled),
                         "negative_in_mask": share_inside(neg, mask),
                         "negative_in_shuffled_mask": share_inside(neg, shuffled),
                         "absolute_in_mask": share_inside(absolute, mask),
                         "absolute_in_shuffled_mask": share_inside(absolute, shuffled)})
            if name in picks:
                cams_for_figure[kind][name] = absolute
    scores = pd.DataFrame(rows)
    scores.round(4).to_csv(os.path.join(OUT, "gradcam_scores.csv"), index=False)

    # per Grad-CAM version and model: attention in the Otsu mask vs the shuffled mask, paired Wilcoxon test over patches
    summary = []
    for version in ["absolute", "positive", "negative"]:
        for kind in MODELS:
            s = scores[scores["model"] == kind].dropna(subset=[version + "_in_mask"])
            a, b = s[version + "_in_mask"], s[version + "_in_shuffled_mask"]
            summary.append({"Grad-CAM": version, "model": NICE[kind], "mask given as input": kind in MASK_INPUT,
                            "patches": len(s), "attention in Otsu mask": a.mean(),
                            "attention in shuffled mask": b.mean(), "Otsu mask area": s["mask_area"].mean(),
                            "patches above shuffled (%)": 100 * (a > b).mean(), "Wilcoxon p": wilcoxon(a, b).pvalue})
    summary = pd.DataFrame(summary)
    summary.to_csv(os.path.join(OUT, "gradcam_summary.csv"), index=False)
    print(summary.to_string(index=False, formatters={"Wilcoxon p": "{:.1e}".format}, float_format="{:.4f}".format))

    plot_examples(val, cams_for_figure)
    print("total time (minutes):", round((time.time() - t0) / 60, 1))
    print("done, outputs in", OUT)


if __name__ == "__main__":
    main()
