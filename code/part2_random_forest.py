# Part 2: hand-crafted features and the random forest, with the leave-one-patient-out check
import os
import json
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage.feature import graycomatrix, graycoprops
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import LeaveOneGroupOut, KFold
from sklearn.inspection import permutation_importance
from sklearn.metrics import make_scorer

import common as c

OUT = os.path.join(c.OUT_DIR, "part2_random_forest")
SEEDS = [1, 2, 3]  # same seeds as the ResNet runs
METRICS = ["PK", "ICC(3,1)", "ICC(2,1)", "MSE"]

# nuc_to_cyto_ratio = nuclear area / rest of the patch (nuclear-to-background ratio)
FEATURES = ["nuclear_count", "total_area", "density", "mean_nucleus_size", "std_nucleus_size",
            "nuc_to_cyto_ratio", "glcm_contrast", "glcm_homogeneity", "glcm_energy", "glcm_correlation"]
MASK_FEATURES = FEATURES[:6]

# readable names for the plots
NICE_NAMES = {"nuclear_count": "Nuclear count", "total_area": "Total nuclear area",
              "density": "Nuclear density", "mean_nucleus_size": "Mean nucleus size",
              "std_nucleus_size": "Nucleus size spread", "nuc_to_cyto_ratio": "Nuclear to background ratio",
              "glcm_contrast": "Texture contrast", "glcm_homogeneity": "Texture homogeneity",
              "glcm_energy": "Texture energy", "glcm_correlation": "Texture correlation"}

PARAM_GRID = [
    {"n_estimators": 200, "max_depth": 5, "min_samples_leaf": 5},
    {"n_estimators": 200, "max_depth": 8, "min_samples_leaf": 5},
    {"n_estimators": 200, "max_depth": 10, "min_samples_leaf": 3},
    {"n_estimators": 300, "max_depth": 10, "min_samples_leaf": 5},
    {"n_estimators": 300, "max_depth": 15, "min_samples_leaf": 3},
    {"n_estimators": 400, "max_depth": None, "min_samples_leaf": 3},
    {"n_estimators": 400, "max_depth": 12, "min_samples_leaf": 5},
]


def mask_features(mask):
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    areas = stats[1:, cv2.CC_STAT_AREA]
    areas = areas[areas > 2]  # ignore specks of one or two pixels
    total = mask.shape[0] * mask.shape[1]
    area = areas.sum() if len(areas) > 0 else 0
    return [len(areas), float(area), area / total,
            areas.mean() if len(areas) > 0 else 0.0,
            areas.std() if len(areas) > 0 else 0.0,
            area / max(total - area, 1)]


def texture_features(img_rgb):
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    img8 = (gray // 32).astype(np.uint8)  # 8 gray levels
    glcm = graycomatrix(img8, distances=[1], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                        levels=8, symmetric=True, normed=True)
    return [float(graycoprops(glcm, p).mean()) for p in ["contrast", "homogeneity", "energy", "correlation"]]


def features_norm(name):
    # from the stain normalized image and mask saved in part 1
    norm, mask = c.load_cached(name)
    return mask_features(mask) + texture_features(norm)


def features_raw(args):
    # same features without stain normalization, only used for the comparison row
    name, img_dir = args
    img = c.read_rgb(os.path.join(img_dir, name + ".tif"))
    return mask_features(c.nuclear_mask(img)) + texture_features(img)


def get_features(df, img_dir, kind, split):
    path = os.path.join(c.CACHE_DIR, f"features_{kind}_{split}.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    with Pool(min(8, os.cpu_count())) as pool:
        if kind == "norm":
            rows = pool.map(features_norm, df["name"], chunksize=16)
        else:
            rows = pool.map(features_raw, [(n, img_dir) for n in df["name"]], chunksize=16)
    feats = pd.DataFrame(rows, columns=FEATURES)
    feats.insert(0, "name", df["name"].values)
    feats.to_csv(path, index=False)
    return feats


def make_rf(params, seed):
    return RandomForestRegressor(random_state=seed, n_jobs=-1, **params)


def tune(X_fit, y_fit, X_held, y_held, seed):
    # every setting is trained on the 28 patients and scored on the 5 held-out patients,
    # the one with the lowest MSE is kept (same rule as early stopping for the ResNet)
    rows = []
    for params in PARAM_GRID:
        pred = make_rf(params, seed).fit(X_fit, y_fit).predict(X_held)
        rows.append({**params, **c.metrics(y_held, pred)})
    rows = pd.DataFrame(rows)
    best = rows.loc[rows["MSE"].idxmin()]
    params = {"n_estimators": int(best["n_estimators"]),
              "max_depth": None if pd.isna(best["max_depth"]) else int(best["max_depth"]),
              "min_samples_leaf": int(best["min_samples_leaf"])}
    return params, rows


def cross_val_predict(X, y, params, splits, seed):
    pred = np.zeros(len(y))
    for tr, te in splits:
        pred[te] = make_rf(params, seed).fit(X[tr], y[tr]).predict(X[te])
    return pred


def add_row(table, setting, evaluation, seed, y, pred):
    m = c.metrics(y, pred)
    table.append({"setting": setting, "evaluation": evaluation, "seed": seed, "patches": len(y),
                  **{k: round(m[k], 4) for k in METRICS}})
    print(f"{setting:38s} {evaluation:32s} seed {seed}  PK {m['PK']:.3f}  ICC(3,1) {m['ICC(3,1)']:.3f}  "
          f"ICC(2,1) {m['ICC(2,1)']:.3f}  MSE {m['MSE']:.4f}")


def plot_pred_vs_true(y_lopo, p_lopo, y_val, p_val):
    # # compact size, so the text stays visible when the figure is printed.
    fig, ax = plt.subplots(1, 2, figsize=(3.5, 1.95))
    panels = [(y_lopo, p_lopo, "Leave-one-patient-out\n(33 training patients)"),
              (y_val, p_val, "Validation set")]
    for a, (y, p, title) in zip(ax, panels):
        a.scatter(y, p, s=3, alpha=0.5, linewidths=0)
        a.plot([0, 1], [0, 1], "k--", lw=0.8)
        a.set_xlim(-0.03, 1.03)
        a.set_ylim(-0.03, 1.03)
        a.set_xticks([0, 0.5, 1])
        a.set_yticks([0, 0.5, 1])
        a.set_aspect("equal")
        a.set_xlabel("Pathologist score", fontsize=7.5)
        a.set_ylabel("Predicted score", fontsize=7.5)
        a.tick_params(labelsize=7, length=2, pad=1.5)
        a.set_title(title, fontsize=7.5)
    plt.tight_layout(pad=0.3, w_pad=1.0)
    plt.savefig(os.path.join(OUT, "predicted_vs_true.png"), dpi=600)
    plt.close()


def plot_importance(model):
    imp = pd.Series(model.feature_importances_, index=[NICE_NAMES[f] for f in FEATURES]).sort_values()
    plt.figure(figsize=(6, 4))
    plt.barh(imp.index, imp.values, color="tab:blue")
    plt.xlabel("Importance (mean decrease in impurity)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "feature_importance.png"), dpi=200)
    plt.close()


def plot_permutation(model, X_val, y_val):
    # how much worse the model gets on the validation set when one feature is shuffled.
    # MSE is scored as negative MSE, so its value here is already the increase in MSE
    scoring = {"PK": make_scorer(c.pk),
               "ICC(3,1)": make_scorer(lambda a, b: c.icc(a, b, "3,1")),
               "ICC(2,1)": make_scorer(lambda a, b: c.icc(a, b, "2,1")),
               "MSE": "neg_mean_squared_error"}
    perm = permutation_importance(model, X_val, y_val, scoring=scoring, n_repeats=30, random_state=c.SEED)
    labels = {"PK": "Drop in PK", "ICC(3,1)": "Drop in ICC(3,1)", "ICC(2,1)": "Drop in ICC(2,1)",
              "MSE": "Increase in MSE"}
    res = pd.DataFrame({"feature": FEATURES})
    for k in METRICS:
        res[labels[k]] = perm[k].importances_mean
        res[labels[k] + " std"] = perm[k].importances_std
    res = res.sort_values("Drop in PK", ascending=False)
    res.round(5).to_csv(os.path.join(OUT, "permutation_importance.csv"), index=False)

    order = res.iloc[::-1]
    fig, ax = plt.subplots(1, 4, figsize=(14, 4), sharey=True)
    for a, k in zip(ax, METRICS):
        a.barh([NICE_NAMES[f] for f in order["feature"]], order[labels[k]], xerr=order[labels[k] + " std"],
               color="tab:blue")
        a.axvline(0, color="k", lw=0.8)
        a.set_xlabel(labels[k])
    fig.suptitle("Permutation importance on the validation set (random forest, seed 1)", fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "permutation_importance.png"), dpi=200)
    plt.close()
    return list(res["feature"])


def main():
    os.makedirs(OUT, exist_ok=True)
    train, val = c.load_labels()
    fit, held = c.internal_split(train)
    is_fit = train["name"].isin(fit["name"]).values

    y_tr, y_val = train["y"].values, val["y"].values
    patients = train["patient"].values

    feats = {}
    for kind in ["norm", "raw"]:
        print("features:", kind)
        feats[kind] = (get_features(train, c.TRAIN_DIR, kind, "train")[FEATURES].values,
                       get_features(val, c.VAL_DIR, kind, "val")[FEATURES].values)

    settings = [("10 features, stain normalized", "norm", FEATURES),
                ("6 mask features, stain normalized", "norm", MASK_FEATURES),
                ("10 features, no stain normalization", "raw", FEATURES)]
    cols = {f: i for i, f in enumerate(FEATURES)}

    table, tuning_all, chosen, fit_seconds = [], [], {}, {}
    val_preds, lopo_preds = {}, {}
    for setting, kind, names in settings:
        idx = [cols[f] for f in names]
        X_tr, X_val = feats[kind][0][:, idx], feats[kind][1][:, idx]
        is_main = kind == "norm" and names == FEATURES
        chosen[setting], fit_seconds[setting] = {}, {}

        for seed in SEEDS:
            params, tuning = tune(X_tr[is_fit], y_tr[is_fit], X_tr[~is_fit], y_tr[~is_fit], seed)
            tuning.insert(0, "seed", seed)
            tuning.insert(0, "setting", setting)
            tuning_all.append(tuning)
            chosen[setting][seed] = params

            # final model: the 28 training patients, the same patients the CNNs are trained on
            t0 = time.time()
            model = make_rf(params, seed).fit(X_tr[is_fit], y_tr[is_fit])
            fit_seconds[setting][seed] = round(time.time() - t0, 2)
            p_val = model.predict(X_val)
            add_row(table, setting, "Official validation set", seed, y_val, p_val)

            # leave-one-patient-out over all 33 training patients
            splits = LeaveOneGroupOut().split(X_tr, y_tr, groups=patients)
            p_lopo = cross_val_predict(X_tr, y_tr, params, splits, seed)
            add_row(table, setting, "Leave-one-patient-out", seed, y_tr, p_lopo)

            if is_main:
                val_preds[seed], lopo_preds[seed] = p_val, p_lopo
                if seed == SEEDS[0]:
                    main_model, main_X_val = model, X_val
                # random 5-fold split ignores patients, so patches of one patient end up on both sides
                splits = KFold(5, shuffle=True, random_state=seed).split(X_tr)
                p_rand = cross_val_predict(X_tr, y_tr, params, splits, seed)
                add_row(table, setting, "Random 5-fold (patients mixed)", seed, y_tr, p_rand)

    table = pd.DataFrame(table)
    table.to_csv(os.path.join(OUT, "rf_all_seeds.csv"), index=False)
    summary = table.groupby(["setting", "evaluation"], sort=False)[METRICS].agg(["mean", "std"]).round(4)
    summary.to_csv(os.path.join(OUT, "rf_results.csv"))
    print(summary.to_string())
    pd.concat(tuning_all).round(4).to_csv(os.path.join(OUT, "rf_tuning.csv"), index=False)
    with open(os.path.join(OUT, "rf_chosen_params.json"), "w") as f:
        json.dump({"params": chosen, "training_seconds": fit_seconds}, f, indent=2)
    print("training time (seconds):", fit_seconds)
    print("total training time (seconds):", round(sum(sum(v.values()) for v in fit_seconds.values()), 2))

    # predictions of the main model for every seed, used again in part 7
    val_out = pd.DataFrame({"name": val["name"], "slide": val["slide"], "y": y_val})
    lopo_out = pd.DataFrame({"name": train["name"], "patient": patients, "y": y_tr})
    for seed in SEEDS:
        val_out[f"pred_seed{seed}"] = val_preds[seed]
        lopo_out[f"pred_seed{seed}"] = lopo_preds[seed]
    val_out.to_csv(os.path.join(OUT, "val_predictions.csv"), index=False)
    lopo_out.to_csv(os.path.join(OUT, "lopo_predictions.csv"), index=False)

    # how well each left-out patient is predicted (seed 1)
    main_lopo = lopo_preds[SEEDS[0]]
    per_patient = []
    for p in np.unique(patients):
        m = patients == p
        per_patient.append({"patient": p, "patches": int(m.sum()),
                            "MSE": round(np.mean((y_tr[m] - main_lopo[m]) ** 2), 4)})
    pd.DataFrame(per_patient).to_csv(os.path.join(OUT, "lopo_per_patient_mse.csv"), index=False)

    imp = pd.Series(main_model.feature_importances_, index=FEATURES).sort_values(ascending=False)
    imp.round(4).to_csv(os.path.join(OUT, "feature_importance.csv"), header=["importance"])

    plot_pred_vs_true(y_tr, main_lopo, y_val, val_preds[SEEDS[0]])
    plot_importance(main_model)
    top = plot_permutation(main_model, main_X_val, y_val)
    print("most important on validation set:", top[:4])
    print("chosen parameters:", chosen)
    print("done, outputs in", OUT)


if __name__ == "__main__":
    main()
