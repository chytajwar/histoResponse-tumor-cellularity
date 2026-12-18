# Part 8: held-out training curves of Parts 3, 4 and 5 in one figure (no training)
import os

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import common as c

OUT = c.OUT_DIR
SEEDS = [1, 2, 3]
INPUTS = ["raw", "stain_norm", "dip_mask", "unet_mask", "rgb_mask"]
NICE = {"raw": "Raw patch", "stain_norm": "Stain-normalized patch", "dip_mask": "Otsu mask",
        "unet_mask": "U-Net mask", "rgb_mask": "Raw patch + Otsu mask"}
COLORS = {"raw": "#257de0", "stain_norm": "#f47230", "dip_mask": "#00b894",
          "unet_mask": "#f2a600", "rgb_mask": "#ee7fac"}

plt.rcParams.update({"font.size": 7.5, "axes.labelsize": 7.5, "legend.fontsize": 6.8, "xtick.labelsize": 7,
                     "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#666666", "xtick.color": "#444444", "ytick.color": "#444444",
                     "font.family": "DejaVu Sans"})


def load_seeds(folder, prefix):
    return [pd.read_csv(os.path.join(folder, f"{prefix}_seed{s}", "training_history.csv")) for s in SEEDS]


def plot_seeds(ax, histories, col, color, label):
    # line = mean over the seeds, band = lowest to highest seed;
    # runs stop at different epochs (early stopping), so later epochs use only the seeds still running
    df = pd.concat([h.set_index("epoch")[col].rename(i) for i, h in enumerate(histories)], axis=1)
    ax.fill_between(df.index, df.min(axis=1), df.max(axis=1), color=color, alpha=0.10, lw=0)
    ax.plot(df.index, df.mean(axis=1), color=color, lw=1.3, label=label)


def main():
    part4 = os.path.join(OUT, "part4_resnet")
    joint = os.path.join(OUT, "part5_joint")
    no_seg = os.path.join(OUT, "part5_joint_no_seg")
    unet = pd.read_csv(os.path.join(OUT, "part3_unet", "training_history.csv"))

    fig, ax = plt.subplots(1, 3, figsize=(7.1, 2.5), constrained_layout=True)

    for kind in INPUTS:
        plot_seeds(ax[0], load_seeds(part4, kind), "held_out_mse", COLORS[kind], NICE[kind])
    ax[0].set_title("(a) ResNet-18, five inputs (seeds 1, 2, 3)", fontsize=7.5)
    ax[0].set_ylabel("Held-out MSE")
    ax[0].set_ylim(0.014, 0.068)

    plot_seeds(ax[1], load_seeds(joint, "joint"), "held_out_mse", "#008a17", "Joint model")
    plot_seeds(ax[1], load_seeds(no_seg, "joint"), "held_out_mse", "#6a4ce2", "Joint model without mask loss")
    ax[1].set_title("(b) Joint model (seeds 1, 2, 3)", fontsize=7.5)
    ax[1].set_ylabel("Held-out MSE")

    ax[2].plot(unet["epoch"], unet["held_out_dice"], color="#ec4647", lw=1.3, label="U-Net (seed 42)")
    plot_seeds(ax[2], load_seeds(joint, "joint"), "held_out_dice", "#008a17", "Joint model (seeds 1, 2, 3)")
    ax[2].set_title("(c) Predicted-mask Dice:\nU-Net and joint model", fontsize=7.5)
    ax[2].set_ylabel("Held-out Dice with the Otsu mask")

    for a in ax:
        a.set_xlabel("Epoch")
        a.set_xlim(0, 40)
        a.set_xticks(range(0, 41, 10))
        a.grid(axis="y", color="#e6e6e6", lw=0.6)
        a.set_axisbelow(True)
    ax[0].legend(frameon=False, loc="upper right", handlelength=1.6)
    ax[1].legend(frameon=False, loc="upper right", handlelength=1.6)
    ax[2].legend(frameon=False, loc="lower right", handlelength=1.6)

    plt.savefig(os.path.join(OUT, "training_curves_seeds.png"), dpi=300)
    plt.close()
    print("done, figure in", os.path.join(OUT, "training_curves_seeds.png"))


if __name__ == "__main__":
    main()
