# Tumor cellularity prediction on BreastPathQ

This project predicts tumor cellularity (a score from 0 to 1) in hematoxylin and eosin (H&E) stained breast cancer patches taken after chemotherapy. A pipeline with stain normalization, an Otsu mask and hand-crafted features fed to a random forest is compared with deep learning models: ResNet-18, ResNet-18 with a U-Net mask, and a joint model that predicts cellularity and a nuclear mask at the same time.

## Research objective

Given a 512x512 patch of post-treatment breast tissue, estimate how much live tumor it contains. Three questions are tested:

1. Does a ResNet-18 trained on raw images beat a random forest trained on 10 hand-crafted features, six measured from the Otsu mask (nuclear count, total nuclear area, nuclear density, mean nucleus size, nucleus size spread, nuclear to background ratio) and four texture features from the gray-level co-occurrence matrix (contrast, homogeneity, energy, correlation)?
2. Does adding a nuclear mask improve a ResNet-18 compared with the raw image alone? Two masks are tested, the Otsu mask and the U-Net mask.
3. Does the Grad-CAM (gradient-weighted class activation mapping) attention of ResNet-18 fall on nuclei rather than on background tissue?

A joint model that predicts cellularity and a nuclear mask together is also trained. It is compared with the same network trained on cellularity alone, and Grad-CAM is applied to it as well.

## Model architecture

Pipeline: patch → preprocessing (normalized patch and Otsu mask, cached) → (a) hand-crafted features → random forest, (b) U-Net → U-Net mask, which becomes one of the ResNet-18 inputs, (c) ResNet-18 on five input types, (d) joint model → Grad-CAM on the seed 1 ResNet-18 and joint models → Part 7 comparison of all 8 models on the validation set.

1. **Preprocessing.** Macenko stain normalization, then an Otsu threshold on the HSV value channel with 3x3 opening and closing.
2. **Random forest.** 10 features: 6 from the Otsu mask (nuclear count, total area, density, mean nucleus size, size spread, nuclear to background ratio) and 4 gray-level co-occurrence features (contrast, homogeneity, energy, correlation). Trees, depth and minimum leaf size come from a grid of 7 settings, chosen on the held-out patients.
3. **U-Net.** Four encoder stages of two 3x3 convolutions with batch normalization and ReLU, 32 to 256 channels, a 512-channel bottleneck, a transposed-convolution decoder with skip connections, a 1x1 output convolution. Input 256x256, target the Otsu mask, loss binary cross-entropy plus Dice.
4. **ResNet-18.** ImageNet weights, last layer replaced by one linear unit with a sigmoid, input 224x224. For the raw patch plus Otsu mask the first convolution takes four channels, the fourth filter initialized from the mean of the RGB filters.
5. **Joint model.** The same U-Net with a second head on the bottleneck: global average pooling, 512 to 128 units with ReLU and dropout 0.3, then 128 to 1 with a sigmoid. Loss is the mask loss plus the cellularity mean squared error.
6. **Training.** AdamW, learning rate 0.0001, weight decay 0.0001, halved after two epochs without improvement, at most 40 epochs. Batch size 32 for the ResNet-18, 16 for the U-Net and joint model. Augmentation is random flips and 90 degree rotations, applied to the patch and its mask together.

## Terms and abbreviations

These are the terms and abbreviations used in the rest of this file, in the code and in the result tables.

1. **Stain normalization (Macenko):** maps each patch's stain colors onto a fixed reference. Key `stain_norm`.
2. **Otsu mask:** nuclear mask from an Otsu threshold on the HSV value channel plus 3x3 opening and closing. Key `dip_mask`.
3. **U-Net mask:** the Part 3 U-Net's prediction of the Otsu mask. Key `unet_mask`.
4. **Input types (Part 4):** `raw`, `stain_norm`, `dip_mask`, `unet_mask` and `rgb_mask`, the last being the raw patch with the Otsu mask as a fourth channel.
5. **Hematoxylin mask:** reference mask for judging mask quality only, from an Otsu threshold on the hematoxylin channel. Columns `vs_hem_dice` and `vs_hem_iou`.
6. **Joint model:** one network with two outputs, a nuclear mask and a cellularity score. Its mask loss is binary cross-entropy plus Dice, and `--no-seg` sets that weight to zero.
7. **PK (prediction probability):** probability that two patches with different reference cellularity are ranked correctly. 0.5 is chance, 1 is perfect. The BreastPathQ challenge metric.
8. **ICC (intraclass correlation coefficient):** agreement between predicted and reference scores. ICC(3,1) is consistency, ICC(2,1) absolute agreement.
9. **MSE (mean squared error):** mean squared difference between predicted and reference cellularity.
10. **Dice and IoU (intersection over union):** mask overlap, 0 to 1. Dice is twice the intersection over the sum of the two areas, IoU the intersection over the union.
11. **Held-out patients:** 5 of the 33 training patients, used only to choose settings and to stop training.
12. **Early stopping:** training stops after 8 epochs without improvement on the held-out patients, and the best epoch is kept and reported as `best_epoch`.
13. **Seed:** fixes a run's random choices. Seeds 1 to 3 for the random forest, ResNet-18 and joint model, with the tables giving the mean and standard deviation. The U-Net is trained once, with seed 42.
14. **Leave-one-patient-out:** the random forest refitted 33 times, each time omitting one training patient. Rows and files named `lopo`.
15. **Bootstrap confidence interval:** 95% interval from 1000 resamples of the 6 validation slides. Columns `low` and `high`.
16. **Grad-CAM:** gradients of the output mapped onto a convolutional layer to show which regions influenced the prediction, using Captum `LayerGradCam`. A shuffled-mask baseline, scoring attention against a mask from another patch, gives the chance level.

## Repository structure

```
.
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── code/
│   ├── common.py                             paths, data loading, Macenko stain normalization, Otsu mask, metrics
│   ├── models.py                             U-Net, ResNet-18 builder, GPU selection, seeding
│   ├── part1_preprocess.py                   stain normalization and Otsu mask for every patch
│   ├── part2_random_forest.py                hand-crafted features and random forest
│   ├── part3_unet.py                         U-Net trained to copy the Otsu mask
│   ├── part4_resnet.py                       ResNet-18 on 5 input types
│   ├── part5_joint.py                        joint model; run with `--no-seg` for the version without the mask loss
│   ├── part6_gradcam.py                      Grad-CAM attention compared with the Otsu mask
│   └── part7_model_comparison.py             final comparison table with bootstrap confidence intervals
├── sample_data/
│   ├── README.md                             source and license of the sample patches
│   ├── sample_labels.csv                     labels for the sample patches
│   └── patches/                              5 validation patches that show the file format
├── example_outputs/                          result tables and one figure from the run reported below
├── dataset/                                  not tracked in Git (see "Data source" below)
└── results/                                  not tracked in Git, created when the code runs
```

## Software and dependencies

- Python 3.10 (results were produced with Python 3.10.12)
- The deep learning parts (3 to 6) run on an NVIDIA GPU, and the rest runs on the CPU.
- GPU used for the reported results: NVIDIA RTX 5000 Ada Generation (32 GB), driver 570.207, CUDA 12.8
- Packages and the exact versions used are listed in `requirements.txt`. The reported results used the CUDA 12.1 build of PyTorch (`torch==2.5.1+cu121`).
- The code was developed and run on Linux (Ubuntu). The commands below are written for a Linux or macOS shell.

## Installation

```bash
git clone https://github.com/chytajwar/histoResponse-tumor-cellularity.git
cd histoResponse-tumor-cellularity
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

On Windows, create the environment with `python -m venv venv` and activate it with `venv\Scripts\activate`. The run commands below use `mkdir -p` and `tee`, which need a Unix shell, so on Windows run the plain `python -u partN_....py` lines without the `tee` part.

To get the same CUDA 12.1 build of PyTorch, run this line before `pip install -r requirements.txt`:

```bash
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
```

`code/common.py` sets `BASE_DIR = os.path.abspath("..")`, the folder above `code/`, so run every command from inside `code/`.

`code/models.py` uses the card set by the `GPU` variable near the top of the file (`GPU = 1`), and falls back to the first card, or to the CPU, if that card is not there.

ResNet-18 downloads its ImageNet weights on first use, so Parts 4 and 6 need an internet connection the first time they run. Parts 3 and 5 train from scratch and need no download.

## Data source, location and format

The patches and labels come from the BreastPathQ challenge (SPIE-AAPM-NCI, 2019; the Society of Photo-Optical Instrumentation Engineers, the American Association of Physicists in Medicine and the National Cancer Institute). They were cut from whole-slide images in the TCIA (The Cancer Imaging Archive) Post-NAT-BRCA collection, which is released under CC BY 3.0.

- Training and validation patches, and the training labels: the challenge release `SPIE_BreastPathQ2019_Training_Validation.zip`, shared by the AAPM at [this Box link](https://aapm.app.box.com/s/hix7nn5eswa0bkfribvk7wtxkcmebwt3). The [BreastPathQ data page](https://breastpathq.grand-challenge.org/Data/) is the official source and describes the dataset, but its own download host is no longer available, so use the Box link.
- Validation labels: the second challenge download, `SPIE_BreastPathQ2019_Testing.zip`, shared at [this Box link](https://aapm.app.box.com/s/xhw6oglu1nxbkbn07fqvta53k8hcebza). It holds `val_labels.csv`. The challenge test patches are in the same zip, but they come without per-patch reference scores and are not used (see Known limitations).
- Clinical file (slide to patient mapping): [Post-NAT-BRCA on TCIA](https://www.cancerimagingarchive.net/collection/post-nat-brca/), DOI [10.7937/TCIA.2019.4YIBTJNO](https://doi.org/10.7937/TCIA.2019.4YIBTJNO). The file is named `FINAL-BreastPathQ_TrainTest_Clinical_Features.xlsx` there.

Download and unzip the challenge release, then arrange the files in a `dataset/` folder next to `code/`, exactly as below. The zip unpacks into a folder named `breastpathq`; move or rename the patch folders and label files from inside it so that the names match this layout. From the Testing zip, take only `val_labels.csv` (inside `breastpathq-test/`) and save it as `dataset/validation_labels.csv`.

```
dataset/
├── train/                                    2394 patches, named <slide>_<rid>.tif
├── validation/                               185 patches, same naming
├── train_labels.csv                          columns: slide, rid, y
├── validation_labels.csv                     columns: slide, rid, y
└── FINAL-BreastPathQ_TrainTest_Clinical_Features.xlsx   slide to patient ID
```

The patches are `.tif` files, 512x512 pixels, RGB. The label `y` is a pathologist's estimate of the fraction of tissue that is live tumor, from 0 (none) to 1 (fully cellular).

The full dataset is not stored in this repository. `sample_data/` holds 5 validation patches and their labels to show the image and label format, and `sample_data/README.md` gives their source. The scripts need the full dataset in `dataset/` to run.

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

Training times below are for the GPU named above.

1. Part 1 (`part1_preprocess.py`) normalizes the stain of every patch and builds the Otsu mask. Later parts read these images from `results/cache`.
2. Part 2 (`part2_random_forest.py`) trains the random forest on the hand-crafted features.
3. Part 3 (`part3_unet.py`) trains the U-Net, about 8 minutes, and saves its predicted masks for Parts 4 and 5.
4. Part 4 (`part4_resnet.py`) trains ResNet-18 on the 5 input types with 3 seeds each, about 17 minutes in total.
5. Part 5 (`part5_joint.py`) trains the joint model, about 14 minutes, then the same model without the mask loss using `--no-seg`, about 11 minutes.
6. Part 6 (`part6_gradcam.py`) runs Grad-CAM. It needs the seed 1 models saved by Parts 4 and 5.
7. Part 7 (`part7_model_comparison.py`) builds the final comparison. It needs the validation predictions saved by Parts 2, 4 and 5.

Part 4 also accepts options, for example `python part4_resnet.py --input raw stain_norm --seeds 1`.

## Inputs, outputs and parameters

| Part | Reads | Writes | Main settings |
| --- | --- | --- | --- |
| 1 | `dataset/train`, `dataset/validation`, both label files, the clinical file | `results/cache/norm/`, `results/cache/mask/`, `results/part1_preprocess/`: `dataset_summary.json`, `train_index.csv`, `val_index.csv`, `label_distribution.png`, `preprocessing_examples.png` | Macenko stain normalization, Otsu threshold on the HSV brightness channel, 3x3 opening and closing |
| 2 | `results/cache`, and `dataset/train` and `dataset/validation` for the features without stain normalization | `results/part2_random_forest/`: `rf_results.csv`, `rf_all_seeds.csv`, `rf_tuning.csv`, `rf_chosen_params.json`, `val_predictions.csv`, `lopo_predictions.csv`, `lopo_per_patient_mse.csv`, `feature_importance.csv`, `permutation_importance.csv`, `predicted_vs_true.png`, two importance figures. Feature tables are cached in `results/cache` | three feature settings (10 features on stain normalized patches, the 6 mask features only, 10 features without stain normalization), seeds 1 to 3, 28 training patients, 5 held-out patients, leave-one-patient-out check |
| 3 | `results/cache` | `results/part3_unet/`: `unet.pt`, `mask_quality.csv`, `mask_scores_validation.csv`, `training_history.csv`, `training_summary.json`, `mask_fraction_correlation.json`, `training_curve.png`, `mask_examples.png`, and the predicted masks in `results/cache/unet_mask/` | image size 256, batch size 16, AdamW optimizer with learning rate 0.0001, up to 40 epochs, patience 8, one seed (42) |
| 4 | `results/cache`, the U-Net masks in `results/cache/unet_mask`, and `dataset/train` and `dataset/validation` for the raw inputs | `results/part4_resnet/`: `summary_by_input.csv`, `all_runs.csv`, `training_curves.png`, and one folder per input type and seed, named `<input>_seed<N>` (for example `dip_mask_seed1` holds the ResNet-18 trained on the Otsu mask with seed 1), each with `val_predictions.csv`, `training_history.csv`, `summary.json`, plus `resnet18.pt` in the seed 1 folders only | image size 224, batch size 32, AdamW optimizer with learning rate 0.0001, up to 40 epochs, patience 8, the 5 input types `raw`, `stain_norm`, `dip_mask`, `unet_mask` and `rgb_mask`, seeds 1 to 3, early stopping on the held-out MSE |
| 5 | `results/cache`, and the U-Net masks from Part 3 for the mask comparison columns | `results/part5_joint/` and, with `--no-seg`, `results/part5_joint_no_seg/`: `summary.csv`, `all_runs.csv`, `training_curves.png`, `mask_examples.png`, and one folder per seed (`joint_seed1`, `joint_seed2`, `joint_seed3`), each with `val_predictions.csv`, `training_history.csv`, `summary.json`, plus `joint.pt` in the seed 1 folder. `mask_examples.png` and `mask_scores_validation.csv` are written only when the mask loss is on, so the `--no-seg` run does not produce them | image size 256, batch size 16, AdamW optimizer with learning rate 0.0001, up to 40 epochs, patience 8, seeds 1 to 3, loss = mask loss + MSE, both weighted 1 |
| 6 | the seed 1 models from Parts 4 and 5, `results/cache`, `dataset/validation` | `results/part6_gradcam/`: `gradcam_scores.csv`, `gradcam_summary.csv`, `gradcam_examples.png` | Captum LayerGradCam, taken from the last ResNet-18 convolutional block (7x7) and, for the joint model, from the U-Net bottleneck (16x16); attention inside the Otsu mask compared with the shuffled-mask baseline |
| 7 | the validation predictions from Parts 2, 4 and 5 | `results/part7_model_comparison/`: `master_table.csv`, `paired_comparisons.csv` | PK, ICC(3,1), ICC(2,1) and MSE for 8 models, with 95% bootstrap confidence intervals |

The patient split uses a fixed random seed (42) in `common.py`, so every part trains and tests on the same patients.

## Example output

Final comparison on the validation set, from Part 7. The random forest row is the setting with 10 features on stain normalized patches.

| Model | PK | ICC(3,1) | ICC(2,1) | MSE |
| --- | --- | --- | --- | --- |
| Random forest | 0.758 | 0.599 | 0.560 | 0.0560 |
| ResNet-18, raw patch | 0.827 | 0.777 | 0.739 | 0.0401 |
| ResNet-18, stain normalized | 0.841 | 0.786 | 0.753 | 0.0371 |
| ResNet-18, Otsu mask | 0.786 | 0.705 | 0.629 | 0.0591 |
| ResNet-18, U-Net mask | 0.757 | 0.671 | 0.598 | 0.0638 |
| ResNet-18, raw patch + Otsu mask | 0.841 | 0.817 | 0.797 | 0.0317 |
| Joint model | 0.902 | 0.907 | 0.899 | 0.0154 |
| Joint model, no mask loss | 0.899 | 0.908 | 0.905 | 0.0149 |

A higher PK and ICC is better, and a lower MSE is better. `paired_comparisons.csv` gives the differences between selected pairs of models with their confidence intervals.

`part2_rf_results.csv` also holds the other two feature settings with a leave-one-patient-out row for each, and for the main setting a random 5-fold row. The 5-fold numbers are higher because patches of one patient fall on both sides of that split, and they are kept only to show that effect.

The files in `example_outputs/` are copies of the result files from this run:

| File in `example_outputs/` | Copy of |
| --- | --- |
| `master_table.csv` | `results/part7_model_comparison/master_table.csv` |
| `paired_comparisons.csv` | `results/part7_model_comparison/paired_comparisons.csv` |
| `part2_rf_results.csv` | `results/part2_random_forest/rf_results.csv` |
| `part2_rf_predicted_vs_true.png` | `results/part2_random_forest/predicted_vs_true.png` (seed 1) |
| `part4_resnet_summary.csv` | `results/part4_resnet/summary_by_input.csv` |
| `part5_joint_summary.csv` | `results/part5_joint/summary.csv` |
| `part5_joint_no_mask_loss_summary.csv` | `results/part5_joint_no_seg/summary.csv` |

The Part 4 and Part 5 summaries round per-seed values before averaging, so they can differ from the Part 7 table in the fourth decimal; the Part 7 table is the reference. Compare a new run with the files in `example_outputs/`.

## Known limitations

- The challenge also released a separate test set (patches from 27 other slides, in the Testing zip). It was not used, because the test patches came without per-patch reference scores in the files I could access. The validation set (185 patches from 6 slides) is the held-out test set, and settings were tuned only on 5 held-out training patients. The results are therefore not comparable with scores published on the challenge test set.
- The validation set has only 6 slides (185 patches). Slides 99866, 99872 and 99873 are not in the clinical file, so their patients are unknown. Confidence intervals are wide.
- The U-Net learns from the Otsu mask, not from hand annotations, so it can only copy that mask, including wherever the threshold marks dark non-tumor nuclei.
- Grad-CAM maps are coarse: 7x7 for ResNet-18 and 16x16 for the joint model.
- Rerunning the code may not reproduce the numbers to the last decimal, since GPU results can depend on the hardware and the library versions.

## Author and acknowledgments

- Author: Tajwar Elahi Choudhury
- Course: GACS-7205 Digital Image Processing, University of Winnipeg, Fall 2026
- Dataset: Martel, A. L., Nofech-Mozes, S., Salama, S., Akbar, S., & Peikari, M. (2019). Assessment of Residual Breast Cancer Cellularity after Neoadjuvant Chemotherapy using Digital Pathology [Data set]. The Cancer Imaging Archive. https://doi.org/10.7937/TCIA.2019.4YIBTJNO
- TCIA: Clark, K., et al. (2013). The Cancer Imaging Archive (TCIA): Maintaining and Operating a Public Information Repository. Journal of Digital Imaging, 26(6), 1045-1057. https://doi.org/10.1007/s10278-013-9622-7
- Related publication: Peikari, M., Salama, S., Nofech-Mozes, S., & Martel, A. L. (2017). Automatic cellularity assessment from post-treated breast surgical specimens. Cytometry Part A, 91(11), 1078-1087.

Code is released under the MIT license, a permissive open-source license (see `LICENSE`). The data is not covered by it and keeps the CC BY 3.0 license of the TCIA collection it was cut from.
