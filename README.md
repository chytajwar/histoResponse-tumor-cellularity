# Tumor cellularity prediction on BreastPathQ

This project predicts tumor cellularity (a score from 0 to 1) in hematoxylin and eosin (H&E) stained breast cancer patches taken after chemotherapy. A classical pipeline with stain normalization, a nuclear mask and a random forest is compared with deep learning models: ResNet-18, ResNet-18 with a U-Net mask, and a joint U-Net model that predicts cellularity and a nuclear mask together.

## Research objective

Given a 512x512 patch of post-treatment breast tissue, estimate how much live tumor it contains. Three questions are tested:

1. Does a ResNet-18 trained on raw images beat a random forest trained on hand-crafted features (count, area, density, texture)?
2. Does adding a nuclear mask improve a ResNet-18 compared with the raw image alone? Two masks are tested. The DIP mask (digital image processing mask) comes from a fixed recipe: the hematoxylin stain channel plus an Otsu threshold, with no training. The U-Net mask comes from a U-Net trained to copy the DIP mask.
3. Does a model trained on cellularity and a nuclear mask together outperform one trained on cellularity alone, and does its Grad-CAM (gradient-weighted class activation mapping) attention fall on nuclei?

## Repository structure

```
.
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── code/
│   ├── common.py                             paths, data loading, Macenko stain normalization, nuclear mask, metrics
│   ├── models.py                             U-Net, ResNet-18 builder, GPU selection, seeding
│   ├── part1_preprocess.py                   stain normalization and nuclear mask for every patch
│   ├── part2_random_forest.py                hand-crafted features and random forest (3 seeds, leave-one-patient-out check)
│   ├── part3_unet.py                         U-Net trained to copy the nuclear mask made by fixed image-processing rules
│   ├── part4_resnet.py                       ResNet-18 on 5 input types, 3 seeds each
│   ├── part5_joint.py                        U-Net encoder with a mask head and a cellularity head (also run without the mask loss as a comparison)
│   ├── part6_gradcam.py                      Grad-CAM attention compared with the nuclear mask
│   └── part7_model_comparison.py             final comparison table with bootstrap confidence intervals
├── sample_data/
│   ├── README.md                             source and licence of the sample patches
│   ├── sample_labels.csv                     labels for the sample patches
│   └── patches/                              a few validation patches for a quick test
├── example_outputs/                          final tables and figures to compare a new run against
├── dataset/                                  not tracked in Git (see "Data source" below)
└── results/                                  not tracked in Git, created when the code runs
```

## Software and dependencies

- Python 3.10 (results were produced with Python 3.10.12)
- A CUDA (NVIDIA's GPU computing platform) graphics processing unit (GPU) is needed for Parts 3 to 6. Parts 1, 2 and 7 run on the central processing unit (CPU).
- GPU used for the reported results: NVIDIA RTX 5000 Ada Generation (32 GB), driver 570.207, CUDA 12.8
- Packages and the exact versions used are listed in `requirements.txt`. The reported results used the CUDA 12.1 build of PyTorch (`torch==2.5.1+cu121`).

## Installation

```bash
git clone https://github.com/chytajwar/histoResponse-tumor-cellularity.git
cd histoResponse-tumor-cellularity
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

To get the same CUDA 12.1 build of PyTorch, run this line before `pip install -r requirements.txt`:

```bash
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
```

`code/common.py` sets `BASE_DIR = os.path.abspath("..")`, the folder above `code/`. Run every command from inside `code/` so this path is correct.

`code/models.py` uses the GPU set by the `GPU` variable near the top of the file. It falls back to `cuda:0` if that GPU does not exist, and to the CPU if there is no GPU. Change `GPU` to select another card.

ResNet-18 downloads its ImageNet weights on first use, so Parts 4 to 6 need an internet connection the first time they run.

## Data source, location and format

The patches and labels come from the BreastPathQ challenge (SPIE-AAPM-NCI, 2019; the Society of Photo-Optical Instrumentation Engineers, the American Association of Physicists in Medicine and the National Cancer Institute). They were cut from whole-slide images in the TCIA (The Cancer Imaging Archive) Post-NAT-BRCA collection.

- Patches and labels: [BreastPathQ data page](https://breastpathq.grand-challenge.org/Data/). The page states that the original host is unavailable and the links will be updated.
- Clinical file (slide to patient mapping): [Post-NAT-BRCA on TCIA](https://www.cancerimagingarchive.net/collection/post-nat-brca/), DOI [10.7937/TCIA.2019.4YIBTJNO](https://doi.org/10.7937/TCIA.2019.4YIBTJNO). The collection is released under CC BY 3.0.

Place the downloaded files in a `dataset/` folder next to `code/`:

```
dataset/
├── train/                                    2394 patches, named <slide>_<rid>.tif
├── validation/                               185 patches, same naming
├── train_labels.csv                          columns: slide, rid, y
├── validation_labels.csv                     columns: slide, rid, y
└── FINAL-BreastPathQ_TrainTest_Clinical_Features.xlsxslide to patient ID
```

The training patches are distributed as a multi-part RAR (Roshal archive) file. Put all parts in one folder and extract the first one (for example `unrar x train.part1.rar`).

The label `y` is a pathologist's estimate of the fraction of tissue that is live tumor, from 0 (none) to 1 (fully cellular).

The full dataset is not stored in this repository. `sample_data/` holds a few validation patches and their labels so that a new user can see the image and label format. The scripts need the full dataset in `dataset/` to run. See `sample_data/README.md`.

## How to run

Run these commands in order, from inside `code/`:

```bash
cd code
mkdir -p ../results
python -u part1_preprocess.py 2>&1 | tee ../results/part1_log.txt
python -u part2_random_forest.py 2>&1 | tee ../results/part2_log.txt
python -u part3_unet.py 2>&1 | tee ../results/part3_log.txt
python -u part4_resnet.py 2>&1 | tee ../results/part4_log.txt
python -u part5_joint.py 2>&1 | tee ../results/part5_log.txt
python -u part5_joint.py --no-seg 2>&1 | tee ../results/part5_no_seg_log.txt
python -u part6_gradcam.py 2>&1 | tee ../results/part6_log.txt
python -u part7_model_comparison.py 2>&1 | tee ../results/part7_log.txt
```

1. Part 1 normalizes the stain of every patch and builds the nuclear mask. Later parts read its output from `results/cache`.
2. Part 2 trains the random forest.
3. Part 3 trains the U-Net (about 8 minutes on the GPU used here).
4. Part 4 trains ResNet-18 on 5 input types with 3 seeds each (about 17 minutes).
5. Part 5 trains the joint model (about 14 minutes), then the same model without the mask loss, using `--no-seg` (about 11 minutes).
6. Part 6 runs Grad-CAM. It needs the saved models from Parts 4 and 5.
7. Part 7 builds the final comparison. It needs the saved predictions from Parts 2, 4 and 5.

Part 4 also accepts options, for example `python part4_resnet.py --input raw stain_norm --seeds 1`.

## Inputs, outputs and parameters

| Part | Reads | Writes | Main settings |
| --- | --- | --- | --- |
| 1 | `dataset/train`, `dataset/validation` | `results/cache/norm`, `results/cache/mask`, `results/part1_preprocess/` | Macenko stain normalization, Otsu threshold for the mask |
| 2 | `results/cache` | `results/part2_random_forest/` | 10 hand-crafted features, seeds 1 to 3, 28 training patients, 5 held-out patients for tuning, official validation set for testing, leave-one-patient-out check |
| 3 | `results/cache` | `results/part3_unet/` | image size 256, batch size 16, up to 40 epochs, early stopping patience 8 |
| 4 | `results/cache`, `results/part3_unet` | `results/part4_resnet/` | image size 224, batch size 32, up to 40 epochs, patience 8, 5 input types, seeds 1 to 3, early stopping on held-out MSE |
| 5 | `results/cache` | `results/part5_joint/`, `results/part5_joint_no_seg/` | image size 256, batch size 16, up to 40 epochs, patience 8, seeds 1 to 3, loss = binary cross-entropy (BCE) + Dice + mean squared error (MSE) (the mask loss is removed with `--no-seg`) |
| 6 | saved models from Parts 4 and 5 | `results/part6_gradcam/` | Captum LayerGradCam, attention inside the nuclear mask compared with a shuffled-mask baseline |
| 7 | saved predictions from Parts 2, 4 and 5 | `results/part7_model_comparison/` | prediction probability (PK), intraclass correlation coefficient (ICC(3,1) and ICC(2,1)) and mean squared error (MSE) for 8 models, 95% confidence intervals from 1000 bootstrap resamples of validation slides |

The patient split uses a fixed random seed (42), so every part uses the same patients.

## Example output

Final comparison on the official validation set (mean over 3 seeds, from Part 7):

| Model | PK | ICC(3,1) | ICC(2,1) | MSE |
| --- | --- | --- | --- | --- |
| Random forest | 0.758 | 0.599 | 0.560 | 0.0560 |
| ResNet-18, raw patch | 0.827 | 0.777 | 0.739 | 0.0401 |
| ResNet-18, stain normalized | 0.841 | 0.786 | 0.753 | 0.0371 |
| ResNet-18, DIP mask | 0.786 | 0.705 | 0.629 | 0.0591 |
| ResNet-18, U-Net mask | 0.757 | 0.671 | 0.598 | 0.0638 |
| ResNet-18, raw patch + DIP mask | 0.841 | 0.817 | 0.797 | 0.0317 |
| Joint model | 0.902 | 0.907 | 0.899 | 0.0154 |
| Joint model, no mask loss | 0.899 | 0.908 | 0.905 | 0.0149 |

PK is the prediction probability, ICC the intraclass correlation coefficient (ICC(3,1) measures consistency and ICC(2,1) absolute agreement) and MSE the mean squared error. A higher PK and ICC is better, and a lower MSE is better. DIP mask is the nuclear mask made by fixed digital image processing rules (hematoxylin channel plus an Otsu threshold, no training). Joint model, no mask loss is the same network trained with the cellularity loss only (`--no-seg`), to test whether learning the mask helps. Compare a new run with the tables and figures in `example_outputs/`.

## Known limitations

- The official validation set has only 6 slides (185 patches). Slides 99866, 99872 and 99873 are not in the clinical file, so their patients are unknown. Confidence intervals are wide.
- The U-Net learns from the mask made by fixed rules, not from hand annotations, so it can copy that mask's errors, such as marking stromal or immune cells as nuclei.
- Grad-CAM maps are coarse (7x7 for the last ResNet-18 layer).
- Results change slightly between runs, even with fixed seeds, because GPU operations are not fully deterministic. The table reports means over 3 seeds.
- Parts 3 to 6 need a GPU to run in reasonable time.

## Author and acknowledgments

- Author: Tajwar Elahi Choudhury
- Course: GACS-7205 Digital Image Processing, University of Winnipeg, Fall 2026
- Dataset: Martel, A. L., Nofech-Mozes, S., Salama, S., Akbar, S., & Peikari, M. (2019). Assessment of Residual Breast Cancer Cellularity after Neoadjuvant Chemotherapy using Digital Pathology [Data set]. The Cancer Imaging Archive. https://doi.org/10.7937/TCIA.2019.4YIBTJNO
- TCIA: Clark, K., et al. (2013). The Cancer Imaging Archive (TCIA): Maintaining and Operating a Public Information Repository. Journal of Digital Imaging, 26(6), 1045-1057. https://doi.org/10.1007/s10278-013-9622-7
- Related publication: Peikari, M., Salama, S., Nofech-Mozes, S., & Martel, A. L. (2017). Automatic cellularity assessment from post-treated breast surgical specimens. Cytometry Part A, 91(11), 1078-1087.

Code is released under the MIT licence, a permissive open-source licence (see `LICENSE`). The data keeps its own CC BY 3.0 licence from TCIA.
