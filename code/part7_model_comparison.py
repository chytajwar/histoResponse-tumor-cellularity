# Part 7: final comparison of the 8 models with bootstrap confidence intervals
import os

import numpy as np
import pandas as pd

import common as c

OUT = os.path.join(c.OUT_DIR, "part7_model_comparison")
# three training seeds per model; every metric is averaged over them
SEEDS = [1, 2, 3]
# number of bootstrap resamples of the validation slides
N_BOOT = 1000
METRICS = ["PK", "ICC(3,1)", "ICC(2,1)", "MSE"]
# model name -> folder pattern of the saved validation predictions (one file per seed);
# None = random forest, whose predictions for all seeds are in one file from Part 2
MODELS = {
    "Random forest (10 features)": None,
    "ResNet-18, raw patch": "part4_resnet/raw_seed{}",
    "ResNet-18, stain normalized": "part4_resnet/stain_norm_seed{}",
    "ResNet-18, Otsu mask": "part4_resnet/dip_mask_seed{}",
    "ResNet-18, U-Net mask": "part4_resnet/unet_mask_seed{}",
    "ResNet-18, raw patch + Otsu mask": "part4_resnet/rgb_mask_seed{}",
    "Joint model (mask + cellularity)": "part5_joint/joint_seed{}",
    "Joint model, no mask loss": "part5_joint_no_seg/joint_seed{}",
}
# pairs for the paired comparisons: (model A, model B), difference is A - B
PAIRS = [("ResNet-18, raw patch", "Random forest (10 features)"),
         ("ResNet-18, U-Net mask", "ResNet-18, Otsu mask"),
         ("Joint model (mask + cellularity)", "ResNet-18, stain normalized"),
         ("Joint model (mask + cellularity)", "Joint model, no mask loss")]


def load_predictions(val):
    # validation predictions of every model and seed, in the same patch order as val
    preds = {}
    rf = pd.read_csv(os.path.join(c.OUT_DIR, "part2_random_forest", "val_predictions.csv")).set_index("name")
    preds["Random forest (10 features)"] = [rf.loc[val["name"], f"pred_seed{s}"].values for s in SEEDS]
    for model, folder in MODELS.items():
        if folder is None:
            continue
        runs = []
        for s in SEEDS:
            p = pd.read_csv(os.path.join(c.OUT_DIR, folder.format(s), "val_predictions.csv")).set_index("name")
            runs.append(p.loc[val["name"], "pred"].values)
        preds[model] = runs
    return preds


def seed_mean(y, runs, idx):
    # each metric averaged over the 3 seeds, on the patches in idx
    return pd.DataFrame([c.metrics(y[idx], p[idx]) for p in runs]).mean()


def bootstrap(y, slides, preds):
    # resample whole slides (patches from one slide are not independent), same resamples for every model
    rng = np.random.RandomState(c.SEED)
    ids = np.unique(slides)
    by_slide = {s: np.where(slides == s)[0] for s in ids}
    samples = []
    for _ in range(N_BOOT):
        idx = np.concatenate([by_slide[s] for s in rng.choice(ids, len(ids), replace=True)])
        # skip a resample whose patches all have the same score (the metrics need different scores)
        if len(np.unique(y[idx])) < 2:
            continue
        samples.append({m: seed_mean(y, runs, idx) for m, runs in preds.items()})
    return samples


def main():
    os.makedirs(OUT, exist_ok=True)
    _, val = c.load_labels()
    y, slides = val["y"].values, val["slide"].values
    preds = load_predictions(val)
    all_idx = np.arange(len(y))  # all validation patches, for the point estimates

    print(f"bootstrap over the {len(np.unique(slides))} validation slides, {N_BOOT} resamples")
    samples = bootstrap(y, slides, preds)

    # master table: mean +- std over seeds, and 95% confidence interval of the seed mean
    rows = []
    for model, runs in preds.items():
        per_seed = pd.DataFrame([c.metrics(y, p) for p in runs])
        row = {"model": model}
        for k in METRICS:
            boot = np.array([s[model][k] for s in samples])
            row[k] = per_seed[k].mean()
            row[k + " std"] = per_seed[k].std()
            row[k + " low"], row[k + " high"] = np.percentile(boot, [2.5, 97.5])
        rows.append(row)
    table = pd.DataFrame(rows)
    table.round(4).to_csv(os.path.join(OUT, "master_table.csv"), index=False)
    # printed version of the table: mean +- std over seeds (95% confidence interval)
    for k in METRICS:
        table[k + " (95% CI)"] = [f"{r[k]:.3f} +- {r[k + ' std']:.3f} ({r[k + ' low']:.3f}-{r[k + ' high']:.3f})"
                                  for _, r in table.iterrows()]
    print(table[["model"] + [k + " (95% CI)" for k in METRICS]].to_string(index=False))

    # paired comparisons: difference A - B with its 95% confidence interval
    rows = []
    for a, b in PAIRS:
        row = {"model A": a, "model B": b}
        for k in METRICS:
            diff = np.array([s[a][k] - s[b][k] for s in samples])
            row[k + " difference"] = seed_mean(y, preds[a], all_idx)[k] - seed_mean(y, preds[b], all_idx)[k]
            row[k + " low"], row[k + " high"] = np.percentile(diff, [2.5, 97.5])
        rows.append(row)
    pairs = pd.DataFrame(rows)
    pairs.round(4).to_csv(os.path.join(OUT, "paired_comparisons.csv"), index=False)
    print("\npaired comparisons (A - B); a confidence interval that does not include 0 means a clear difference")
    for _, r in pairs.iterrows():
        print(f"  {r['model A']}  vs  {r['model B']}:  PK {r['PK difference']:+.3f} "
              f"({r['PK low']:+.3f} to {r['PK high']:+.3f}),  MSE {r['MSE difference']:+.4f} "
              f"({r['MSE low']:+.4f} to {r['MSE high']:+.4f})")

    print("done, outputs in", OUT)


if __name__ == "__main__":
    main()
