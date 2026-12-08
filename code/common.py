import os
import numpy as np
import pandas as pd
import cv2
import openpyxl
from sklearn.model_selection import GroupShuffleSplit

# paths are relative to the repository root, so run the scripts from inside code/
BASE_DIR = os.path.abspath("..")
DATA_DIR = os.path.join(BASE_DIR, "dataset")
# results and cached intermediate files are written to results/
OUT_DIR = os.path.join(BASE_DIR, "results")
CACHE_DIR = os.path.join(OUT_DIR, "cache")
CLINICAL_XLSX = os.path.join(DATA_DIR, "FINAL-BreastPathQ_TrainTest_Clinical_Features.xlsx")

TRAIN_DIR = os.path.join(DATA_DIR, "train")
VAL_DIR = os.path.join(DATA_DIR, "validation")
SEED = 42


def load_labels():
    # labels for train and validation, plus patient ID and file name for each patch
    train = pd.read_csv(os.path.join(DATA_DIR, "train_labels.csv"))
    val = pd.read_csv(os.path.join(DATA_DIR, "validation_labels.csv"))
    pmap = patient_map()
    for df in (train, val):
        df["patient"] = df["slide"].astype(str).map(pmap)
        df["name"] = df["slide"].astype(str) + "_" + df["rid"].astype(str)
    # 99866, 99872 and 99873 are not in the clinical file, so their patient is unknown
    val["patient"] = val["patient"].fillna(-1).astype(int)
    train["patient"] = train["patient"].astype(int)
    return train, val


def patient_map():
    # scan (slide) ID -> patient ID, from the clinical features file
    wb = openpyxl.load_workbook(CLINICAL_XLSX, data_only=True)
    ws = wb["Clinical Features"]
    header = [c.value for c in ws[1]]
    p_col, s_col = header.index("patient ID "), header.index("scan ID ")
    pmap = {}
    for row in ws.iter_rows(min_row=2, values_only=True):
        if row[s_col] is not None:
            pmap[str(row[s_col])] = row[p_col]
    return pmap


def internal_split(train):
    # 5 training patients held out for early stopping / tuning, same for every model
    gss = GroupShuffleSplit(n_splits=1, test_size=5 / train["patient"].nunique(), random_state=SEED)
    tr_idx, iv_idx = next(gss.split(train, groups=train["patient"]))
    return train.iloc[tr_idx].reset_index(drop=True), train.iloc[iv_idx].reset_index(drop=True)


def macenko(img_rgb, Io=240, alpha=1, beta=0.15):
    # input must be RGB (cv2.imread gives BGR, so convert first)
    h, w, _ = img_rgb.shape
    # convert to optical density and keep only stained pixels
    od = -np.log((img_rgb.reshape(-1, 3).astype(np.float64) + 1) / Io)
    od_hat = od[~np.any(od < beta, axis=1)]
    if len(od_hat) < 10:
        return img_rgb
    # the two main stain directions (hematoxylin and eosin) from the eigenvectors
    _, eigvecs = np.linalg.eigh(np.cov(od_hat.T))
    t_hat = od_hat.dot(eigvecs[:, 1:3])
    phi = np.arctan2(t_hat[:, 1], t_hat[:, 0])
    min_phi, max_phi = np.percentile(phi, alpha), np.percentile(phi, 100 - alpha)
    v_min = eigvecs[:, 1:3].dot([np.cos(min_phi), np.sin(min_phi)])
    v_max = eigvecs[:, 1:3].dot([np.cos(max_phi), np.sin(max_phi)])
    he = np.array([v_min, v_max]).T if v_min[0] > v_max[0] else np.array([v_max, v_min]).T
    # stain amounts per pixel, rescaled to a fixed reference so all slides look alike
    conc = np.linalg.lstsq(he, od.T, rcond=None)[0]
    max_c = np.percentile(conc, 99, axis=1)
    max_c[max_c == 0] = 1e-6
    he_ref = np.array([[0.5626, 0.2159], [0.7201, 0.8012], [0.4062, 0.5581]])
    max_c_ref = np.array([1.9705, 1.0308])
    conc = conc / max_c[:, None] * max_c_ref[:, None]
    out = Io * np.exp(-he_ref.dot(conc))
    return np.clip(out, 0, 255).T.reshape(h, w, 3).astype(np.uint8)


def read_rgb(path):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# DIP mask: nuclear mask from fixed digital image processing rules (no training)
def nuclear_mask(img_rgb):
    # nuclei are the darkest structures, so Otsu on the HSV value channel
    v = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2HSV)[:, :, 2]
    _, mask = cv2.threshold(v, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # opening removes small specks, closing fills small holes
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def cache_paths(name):
    # where part 1 saves the normalized image and mask of each patch
    return (os.path.join(CACHE_DIR, "norm", name + ".png"),
            os.path.join(CACHE_DIR, "mask", name + ".png"))


def load_cached(name):
    norm_path, mask_path = cache_paths(name)
    return read_rgb(norm_path), cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)


# ---------- metrics ----------

def pk(y_true, y_pred):
    # prediction probability (Smith 1996), as used in the BreastPathQ challenge
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    i, j = np.triu_indices(len(y_true), k=1)
    dt = np.sign(y_true[i] - y_true[j])
    dp = np.sign(y_pred[i] - y_pred[j])
    # pairs with the same true value are skipped; tied predictions count as half
    keep = dt != 0
    dt, dp = dt[keep], dp[keep]
    concordant = np.sum(dt == dp)
    discordant = np.sum((dt != dp) & (dp != 0))
    ties = np.sum(dp == 0)
    return (concordant + 0.5 * ties) / (concordant + discordant + ties)


def icc(y_true, y_pred, form="3,1"):
    # ICC(3,1) = consistency, ICC(2,1) = absolute agreement
    data = np.column_stack([y_true, y_pred]).astype(float)
    n, k = data.shape
    grand = data.mean()
    ss_rows = k * np.sum((data.mean(axis=1) - grand) ** 2)
    ss_cols = n * np.sum((data.mean(axis=0) - grand) ** 2)
    ss_err = np.sum((data - grand) ** 2) - ss_rows - ss_cols
    ms_rows = ss_rows / (n - 1)
    ms_cols = ss_cols / (k - 1)
    ms_err = ss_err / ((n - 1) * (k - 1))
    if form == "3,1":
        return (ms_rows - ms_err) / (ms_rows + (k - 1) * ms_err)
    return (ms_rows - ms_err) / (ms_rows + (k - 1) * ms_err + k * (ms_cols - ms_err) / n)


def metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return {"PK": pk(y_true, y_pred),
            "ICC(3,1)": icc(y_true, y_pred, "3,1"),
            "ICC(2,1)": icc(y_true, y_pred, "2,1"),
            "MSE": np.mean((y_true - y_pred) ** 2)}


def bootstrap_ci(y_true, y_pred, groups, n_boot=1000, seed=SEED):
    # resample whole slides, since patches from one slide are not independent
    y_true, y_pred, groups = np.asarray(y_true), np.asarray(y_pred), np.asarray(groups)
    rng = np.random.RandomState(seed)
    ids = np.unique(groups)
    idx_by_group = {g: np.where(groups == g)[0] for g in ids}
    samples = []
    for _ in range(n_boot):
        pick = rng.choice(ids, len(ids), replace=True)
        idx = np.concatenate([idx_by_group[g] for g in pick])
        if len(np.unique(y_true[idx])) < 2:
            continue
        samples.append(metrics(y_true[idx], y_pred[idx]))
    samples = pd.DataFrame(samples)
    return {m: (samples[m].quantile(0.025), samples[m].quantile(0.975)) for m in samples.columns}
