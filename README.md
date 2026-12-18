# HistoResponse: Comparative Assessment of Classical and Deep Learning Approaches for Tumor Cellularity Prediction in Breast Cancer Histopathology

This project predicts tumor cellularity, the proportion of the tumor bed occupied by tumor cells (a score from 0 to 1), in hematoxylin and eosin (H&E) stained patches of breast surgical specimens after neoadjuvant chemotherapy. A random forest on hand-crafted features is compared with ResNet-18 on five input types (one is a U-Net mask) and with a joint model that predicts the score and a nuclear mask together.

## Research objective

Research question: how do digital image processing approaches and deep learning models affect tumor cellularity prediction accuracy and interpretability in breast cancer histopathology images? Three hypotheses are tested:

1. **H1:** ResNet-18 predicts tumor cellularity more accurately than a random forest on hand-crafted features.
2. **H2:** U-Net masks give ResNet-18 higher accuracy than Otsu masks.
3. **H3:** The Grad-CAM (gradient-weighted class activation mapping) attention of ResNet-18 concentrates on nuclear regions rather than on background tissue.

Accuracy means agreement with the pathologist scores, measured by PK, ICC(3,1), ICC(2,1) and MSE (see terms below). A joint model that predicts the score and a nuclear mask is also trained and compared with the joint model without mask loss (exploratory, no hypothesis).

## Model architecture

![Pipeline and model architectures](docs/pipeline_and_model_architectures.png)

**Figure.** Pipeline and model architectures, shown on patch 11 of validation slide 99873 (vector version: [`docs/pipeline_and_model_architectures.pdf`](docs/pipeline_and_model_architectures.pdf)). Preprocessing makes the stain-normalized patch and the Otsu mask once, and every model that uses them receives the same copies. Each row is one model type, and the gray line of the row gives the input size, the loss and the training seeds. Block heights show the image size at each stage, and the numbers give the number of channels. The right column shows the evaluation of the eight score models and the Grad-CAM test.

| Part of the figure | Script |
| --- | --- |
| Preprocessing | `part1_preprocess.py` |
| Random forest | `part2_random_forest.py` |
| U-Net | `part3_unet.py` |
| ResNet-18 (one model per input type) | `part4_resnet.py` |
| Joint model, with and without mask loss | `part5_joint.py` |
| Evaluation: Grad-CAM, model comparison | `part6_gradcam.py`, `part7_model_comparison.py` |

1. **Preprocessing.** Macenko stain normalization, then an Otsu threshold on the HSV value channel with 3x3 opening and closing. Training data: 2,394 patches, 63 slides, 33 patients; 5 patients are held out (see terms).
2. **Random forest.** Input: the stain-normalized patch and its Otsu mask. 10 features: 6 from the mask (nuclear count, total area, density, mean nucleus size, size spread, nuclear-to-background ratio) and 4 gray-level co-occurrence features (contrast, homogeneity, energy, correlation). Of seven hyperparameter combinations (trees 200 to 400, maximum depth 5 to 15 or unlimited, minimum leaf size 3 or 5), the one with the lowest held-out MSE is kept. Seeds 1 to 3.
3. **U-Net.** Input: the stain-normalized patch, 256x256. Four encoder stages (two 3x3 convolutions with batch normalization and ReLU, then 2x2 max pooling; 32, 64, 128, 256 channels), a 512-channel bottleneck, a transposed-convolution decoder (256, 128, 64, 32) with skip connections, and a 1x1 output convolution. Target: the Otsu mask. Loss: binary cross-entropy plus Dice. The output is upsampled to 512x512 and thresholded at 0.5 to give the U-Net mask. Seed 42, trained once.
4. **ResNet-18.** ImageNet weights, five stages (64, 64, 128, 256, 512 channels), last layer replaced by one linear unit with a sigmoid, input 224x224, MSE loss, seeds 1 to 3. One model per input type: raw patch, stain-normalized patch, Otsu mask, U-Net mask, and raw patch plus Otsu mask as a fourth channel. A mask-only input is a gray image in three identical channels. In the four-channel model, the fourth input weights start as the mean of the pretrained RGB weights and the mask channel is scaled to -1 and +1.
5. **Joint model.** The U-Net of point 3, trained from random weights (it is not the Part 3 U-Net), with a cellularity head on the bottleneck (global average pooling, 512 to 128 units with ReLU and dropout 0.3, then 128 to 1 with a sigmoid). One forward pass gives a mask and a score. Input: the stain-normalized patch, 256x256. Loss: mask loss (binary cross-entropy plus Dice) plus the score MSE, both weighted 1; `--no-seg` sets the mask weight to 0 (joint model without mask loss). Seeds 1 to 3.
6. **Training.** AdamW, learning rate 0.0001, weight decay 0.0001, halved after three epochs without improvement on the held-out set (Dice with the Otsu mask for the U-Net, MSE for the others); at most 40 epochs, stop after 8 without improvement, best epoch kept. Batch size 32 (ResNet-18) or 16 (U-Net, joint model). Augmentation: random horizontal flip and random rotation by a multiple of 90 degrees, applied to the patch and its mask together.

## Terms and abbreviations

Terms and abbreviations used in this file, the code and the result tables. Where the code uses another name, the code key is given.

1. **Stain normalization (Macenko):** maps each patch's stain colors onto a fixed reference stain matrix. Key `stain_norm`.
2. **Otsu mask:** nuclear mask from an Otsu threshold on the HSV value channel of the stain-normalized patch (pixels at or below the threshold), plus 3x3 opening and closing. Key `dip_mask`.
3. **U-Net mask:** the learned nuclear mask predicted by the Part 3 U-Net, which was trained on Otsu masks as pseudo-labels. Key `unet_mask`.
4. **Input types (Part 4):** `raw`, `stain_norm`, `dip_mask`, `unet_mask` and `rgb_mask`, the last being the raw patch with the Otsu mask as a fourth channel.
5. **Hematoxylin mask:** an independent reference for mask quality, never a model input: color deconvolution of the stain-normalized patch, an Otsu threshold on the hematoxylin channel and the same opening and closing. Columns `vs_hem_dice` and `vs_hem_iou`.
6. **Joint model:** the U-Net architecture with a cellularity head on its bottleneck; one forward pass gives a nuclear mask and a score. Its mask loss is binary cross-entropy plus Dice. The joint model without mask loss is the same architecture trained on the score alone (`--no-seg`; in the code and result files "no mask loss" or `no_seg`).
7. **PK (prediction probability):** over all pairs of patches with different pathologist scores, the share ranked in the same order by the model, with tied predictions counted as half. PK is 0.5 for random ranking and 1 for perfect ranking. It is the official metric of the BreastPathQ (Breast Pathology Quantitative Biomarkers) challenge.
8. **ICC (intraclass correlation coefficient):** agreement between the pathologist and the model as two raters. ICC(3,1) measures consistency and ignores a constant offset; ICC(2,1) measures absolute agreement and is lowered by such an offset. Both are 1 for perfect agreement.
9. **MSE (mean squared error):** mean squared difference between the predicted and the pathologist scores.
10. **Dice and IoU (intersection over union):** overlap of two masks, 0 to 1. Dice is twice the intersection over the sum of the two areas, IoU the intersection over the union; both are 1 when the two masks are empty.
11. **Training data, training set and held-out set:** the training data are 2,394 patches from 63 slides of 33 patients. Five of these patients (10 slides, 349 patches), chosen at random, form the held-out set, used for hyperparameter selection and early stopping. The remaining 28 patients (53 slides, 2,045 patches) form the training set, on which the model weights are fitted.
12. **Validation set:** the BreastPathQ challenge validation set, 185 patches from 6 slides of 4 patients, used once as the test set after every choice had been fixed on the held-out set.
13. **Early stopping:** training stops after 8 epochs without improvement on the held-out set, and the weights of the best epoch are kept (reported as `best_epoch`).
14. **Seed:** fixes a run's random choices. Every model except the U-Net is trained with seeds 1, 2 and 3, and results are the mean and standard deviation over the three seeds. The U-Net is trained once, with seed 42.
15. **Leave-one-patient-out (LOPO):** the random forest refitted 33 times, each time predicting the patches of one left-out patient of the training data. Rows and files named `lopo`.
16. **Bootstrap confidence interval:** 95% interval from 1,000 resamples of the 6 validation slides (resamples in which every patch has the same score are skipped). Columns `low` and `high`.
17. **Grad-CAM:** weights the feature maps of a convolutional layer by the average gradient of the predicted score (Captum `LayerGradCam`, no ReLU, so the map keeps its sign): the positive map holds the evidence that raises the score, the whole map (`absolute` in the code) both signs. A two-sided Wilcoxon signed-rank test compares the share inside a patch's own Otsu mask with the chance level, the share inside the Otsu mask of another, randomly chosen validation patch.

## Repository structure

```
.
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── docs/
│   ├── pipeline_and_model_architectures.png             pipeline and model architecture figure
│   └── pipeline_and_model_architectures.pdf             the same figure as a vector file
├── code/
│   ├── common.py                             paths, data loading, Macenko stain normalization, Otsu mask, metrics
│   ├── models.py                             U-Net, ResNet-18 builder, GPU selection, seeding
│   ├── part1_preprocess.py                   stain normalization and Otsu mask for every patch
│   ├── part2_random_forest.py                hand-crafted features and random forest
│   ├── part3_unet.py                         U-Net trained to copy the Otsu mask
│   ├── part4_resnet.py                       ResNet-18 on 5 input types
│   ├── part5_joint.py                        joint model; run with `--no-seg` for the version without the mask loss
│   ├── part6_gradcam.py                      Grad-CAM attention compared with the Otsu mask
│   ├── part7_model_comparison.py             final comparison table with bootstrap confidence intervals
│   └── plot_curves_seeds.py                  held-out training curves of Parts 3, 4 and 5 in one figure
├── sample_data/
│   ├── README.md                             source and license of the sample patches
│   ├── sample_labels.csv                     labels for the sample patches
│   └── patches/                              5 validation patches that show the file format
├── example_outputs/                          result tables from the run reported below
├── dataset/                                  not tracked in Git (see "Data source" below)
└── results/                                  not tracked in Git, created when the code runs
```

## Software and dependencies

- Python 3.10.12, used for the reported results
- Parts 3 to 6 need an NVIDIA GPU; Parts 1, 2, 7 and 8 run on the CPU.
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

On Windows, create the environment with `python -m venv venv` and activate it with `venv\Scripts\activate`. Run the `python -u partN_....py` lines below without the `2>&1 | tee ...` part, because `mkdir -p` and `tee` need a Unix shell.

To get the same CUDA 12.1 build of PyTorch, run this line before `pip install -r requirements.txt`:

```bash
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
```

`code/common.py` sets `BASE_DIR = os.path.abspath("..")`, the folder above `code/`, so run every command from inside `code/`.

`code/models.py` selects the GPU with the `GPU` variable at the top of the file (`GPU = 1`). If that GPU is missing, it uses the first GPU, or the CPU.

ResNet-18 downloads its ImageNet weights on first use, so Parts 4 and 6 need an internet connection the first time they run. Parts 3 and 5 train from scratch and need no download.

## Data source, location and format

The patches and labels come from the BreastPathQ challenge (SPIE-AAPM-NCI, 2019; the Society of Photo-Optical Instrumentation Engineers, the American Association of Physicists in Medicine and the National Cancer Institute). They were cut from whole-slide images in the TCIA (The Cancer Imaging Archive) Post-NAT-BRCA collection, which is released under CC BY 3.0.

- Training and validation patches, and the training labels: the BreastPathQ challenge release `SPIE_BreastPathQ2019_Training_Validation.zip`, shared by the AAPM at [this Box link](https://aapm.app.box.com/s/hix7nn5eswa0bkfribvk7wtxkcmebwt3). The [BreastPathQ data page](https://breastpathq.grand-challenge.org/Data/) is the official source and describes the dataset, but its own download host is no longer available, so use the Box link.
- Validation labels: the second BreastPathQ challenge download, `SPIE_BreastPathQ2019_Testing.zip`, shared at [this Box link](https://aapm.app.box.com/s/xhw6oglu1nxbkbn07fqvta53k8hcebza). It holds `val_labels.csv`. The BreastPathQ challenge test patches are in the same zip, but their scores are not in this download, so they are not used (see Known limitations).
- Clinical file (slide to patient mapping): [Post-NAT-BRCA on TCIA](https://www.cancerimagingarchive.net/collection/post-nat-brca/), DOI [10.7937/TCIA.2019.4YIBTJNO](https://doi.org/10.7937/TCIA.2019.4YIBTJNO). The file is named `FINAL-BreastPathQ_TrainTest_Clinical_Features.xlsx` there.

Download and unzip both releases, then build a `dataset/` folder next to `code/` as follows.

1. `SPIE_BreastPathQ2019_Training_Validation.zip` unpacks into `breastpathq/`, which holds `datasets/` and `submission/`. From `breastpathq/datasets/`, copy the folder `train/` to `dataset/train/`, the folder `validation/` to `dataset/validation/` and the file `train_labels.csv` to `dataset/train_labels.csv`. The folder `breastpathq/datasets/cells/` (cell-level annotations) and the whole `submission/` folder are not used by this project.
2. From `SPIE_BreastPathQ2019_Testing.zip`, take only `val_labels.csv` (inside `breastpathq-test/`) and save it as `dataset/validation_labels.csv`.
3. Download `FINAL-BreastPathQ_TrainTest_Clinical_Features.xlsx` from the TCIA collection page into `dataset/`.

The result is this layout:

```
dataset/
├── train/                                    2394 patches, named <slide>_<rid>.tif
├── validation/                               185 patches, same naming
├── train_labels.csv                          columns: slide, rid, y
├── validation_labels.csv                     columns: slide, rid, y
└── FINAL-BreastPathQ_TrainTest_Clinical_Features.xlsx   slide to patient ID
```

The patches are uncompressed `.tif` files, 512x512 pixels, RGB, scanned at 20x magnification (0.5 µm per pixel). The label `y` is the cellularity score given by one pathologist: the proportion of the tumor bed occupied by tumor cells, from 0 (no tumor cells) to 1.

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
python -u plot_curves_seeds.py 2>&1 | tee ../results/part8_log.txt
```

Training times below are for the GPU named above.

1. Part 1 (`part1_preprocess.py`) normalizes the stain of every patch and builds the Otsu mask. Later parts read these images from `results/cache`.
2. Part 2 (`part2_random_forest.py`) trains the random forest on the hand-crafted features.
3. Part 3 (`part3_unet.py`) trains the U-Net, about 8 minutes, and saves its predicted masks for Parts 4 and 5.
4. Part 4 (`part4_resnet.py`) trains ResNet-18 on the 5 input types with 3 seeds each, about 17 minutes in total.
5. Part 5 (`part5_joint.py`) trains the joint model, about 14 minutes, then the same model without the mask loss using `--no-seg`, about 11 minutes.
6. Part 6 (`part6_gradcam.py`) runs Grad-CAM. It needs the seed 1 models saved by Parts 4 and 5.
7. Part 7 (`part7_model_comparison.py`) builds the final comparison. It needs the validation predictions saved by Parts 2, 4 and 5.
8. Part 8 (`plot_curves_seeds.py`) draws the held-out training curves of Parts 3, 4 and 5 in one figure, with the mean and range over seeds 1, 2 and 3. It needs the training histories saved by Parts 3, 4 and 5 and trains nothing.
9. Parts 3, 4 and 5 skip any run whose results already exist (Part 3: `results/part3_unet/unet.pt`; Parts 4 and 5: `summary.json` in the run folder). Delete that part's folder in `results/` to train it again.

Part 4 also accepts options, for example `python part4_resnet.py --input raw stain_norm --seeds 1`.

GPU results can differ slightly between hardware and library versions, so a rerun may differ in the last decimals.

## Inputs, outputs and parameters

The "Writes" column lists files created in `results/` when the code runs. They are not stored in this repository (see `.gitignore`); `example_outputs/` holds copies of a few.

| Part | Reads | Writes | Main settings |
| --- | --- | --- | --- |
| 1 | `dataset/train`, `dataset/validation`, both label files, the clinical file | `results/cache/norm/`, `results/cache/mask/`, `results/part1_preprocess/`: `dataset_summary.json`, `train_index.csv`, `val_index.csv` and two example figures | Macenko stain normalization, Otsu threshold on the HSV value channel, 3x3 opening and closing |
| 2 | `results/cache`, and `dataset/train` and `dataset/validation` for the features without stain normalization | `results/part2_random_forest/`: `rf_results.csv`, `rf_all_seeds.csv`, `rf_tuning.csv`, `rf_chosen_params.json`, `val_predictions.csv`, the leave-one-patient-out files (`lopo_*.csv`), the importance tables and figures, and `predicted_vs_true.png`. Feature tables are cached in `results/cache` | three feature sets (main set: 10 features of the stain-normalized patch; 6 nuclear features only; 10 features without stain normalization); seeds 1 to 3; training set 28 patients; held-out set 5 patients; leave-one-patient-out check |
| 3 | `results/cache` | `results/part3_unet/`: `unet.pt`, the mask-quality tables (`mask_quality.csv`, `mask_scores_validation.csv`, `mask_fraction_correlation.json`), the training history and summary, `mask_examples.png`, and the predicted masks in `results/cache/unet_mask/` | image size 256, batch size 16, AdamW, learning rate 0.0001, up to 40 epochs, patience 8 (stops after 8 epochs without improvement of the held-out Dice with the Otsu mask), seed 42 |
| 4 | `results/cache`, the U-Net masks in `results/cache/unet_mask`, and `dataset/train` and `dataset/validation` for the raw inputs | `results/part4_resnet/`: `summary_by_input.csv`, `all_runs.csv`, and one folder per input type and seed, named `<input>_seed<N>` (for example `dip_mask_seed1`: Otsu mask input, seed 1), each with `val_predictions.csv`, `training_history.csv`, `summary.json`, plus `resnet18.pt` in the seed 1 folders only | image size 224, batch size 32, AdamW, learning rate 0.0001, up to 40 epochs, patience 8 (held-out MSE), seeds 1 to 3, input types `raw`, `stain_norm`, `dip_mask`, `unet_mask`, `rgb_mask` |
| 5 | `results/cache`, and the U-Net masks from Part 3 for the mask comparison columns | `results/part5_joint/` and, with `--no-seg`, `results/part5_joint_no_seg/`: `summary.csv`, `all_runs.csv`, `mask_examples.png`, and one folder per seed (`joint_seed1`, `joint_seed2`, `joint_seed3`), each with `val_predictions.csv`, `training_history.csv`, `summary.json`, plus `joint.pt` in the seed 1 folder. With `--no-seg`, `mask_examples.png` and `mask_scores_validation.csv` are not written | image size 256, batch size 16, AdamW, learning rate 0.0001, up to 40 epochs, patience 8, seeds 1 to 3; loss: mask loss + score MSE, each weighted 1 (mask weight 0 with `--no-seg`) |
| 6 | the seed 1 models from Parts 4 and 5, `results/cache`, `dataset/validation` | `results/part6_gradcam/`: `gradcam_scores.csv`, `gradcam_summary.csv`, `gradcam_examples.png` | Captum LayerGradCam; layer: last ResNet-18 block (7x7 map) or joint-model U-Net bottleneck (16x16 map); maps: positive, negative and whole (`absolute`); test: share inside the Otsu mask against the shuffled-mask share, two-sided Wilcoxon signed-rank |
| 7 | the validation predictions from Parts 2, 4 and 5 | `results/part7_model_comparison/`: `master_table.csv`, `paired_comparisons.csv` | PK, ICC(3,1), ICC(2,1) and MSE for 8 models, with 95% bootstrap confidence intervals |
| 8 | `training_history.csv` of Parts 3, 4 and 5 | `results/training_curves_seeds.png` | none |

Every part also reads `dataset/train_labels.csv`, `dataset/validation_labels.csv` and the clinical file through `common.load_labels()`.

The patient split uses a fixed random seed (42) in `common.py`, so every part trains and tests on the same patients.

## Example output

Final comparison on the validation set, from Part 7. The random forest row is the main feature set (10 features of the stain-normalized patch).

| Model (input) | PK | ICC(3,1) | ICC(2,1) | MSE |
| --- | --- | --- | --- | --- |
| Random forest (ten hand-crafted features) | 0.758 | 0.599 | 0.560 | 0.0560 |
| ResNet-18 (raw patch) | 0.827 | 0.777 | 0.739 | 0.0401 |
| ResNet-18 (stain-normalized patch) | 0.841 | 0.786 | 0.753 | 0.0371 |
| ResNet-18 (Otsu mask) | 0.786 | 0.705 | 0.629 | 0.0591 |
| ResNet-18 (U-Net mask) | 0.757 | 0.671 | 0.598 | 0.0638 |
| ResNet-18 (raw patch + Otsu mask) | 0.841 | 0.817 | 0.797 | 0.0317 |
| Joint model (stain-normalized patch) | 0.902 | 0.907 | 0.899 | 0.0154 |
| Joint model without mask loss (stain-normalized patch) | 0.899 | 0.908 | 0.905 | 0.0149 |

`master_table.csv` uses shorter model names: "Random forest (10 features)", "ResNet-18, raw patch", "ResNet-18, stain normalized", "ResNet-18, Otsu mask", "ResNet-18, U-Net mask", "ResNet-18, raw patch + Otsu mask", "Joint model (mask + cellularity)" and "Joint model, no mask loss". `paired_comparisons.csv` gives the differences between selected pairs of models, with confidence intervals. Higher PK and ICC and lower MSE are better.

`part2_rf_results.csv` also holds the other two feature settings (each with a leave-one-patient-out row) and a random 5-fold row for the main setting. The 5-fold numbers are higher because patches of one patient fall on both sides of the split; they are kept only to show that effect.

The files in `example_outputs/` are copies of the result files from this run:

| File in `example_outputs/` | Copy of |
| --- | --- |
| `master_table.csv` | `results/part7_model_comparison/master_table.csv` |
| `paired_comparisons.csv` | `results/part7_model_comparison/paired_comparisons.csv` |
| `part2_rf_results.csv` | `results/part2_random_forest/rf_results.csv` |
| `part4_resnet_summary.csv` | `results/part4_resnet/summary_by_input.csv` |
| `part5_joint_summary.csv` | `results/part5_joint/summary.csv` |
| `part5_joint_no_mask_loss_summary.csv` | `results/part5_joint_no_seg/summary.csv` |

The Part 4 and 5 summaries round per-seed values before averaging, so they can differ from the Part 7 table (the reference) in the fourth decimal. Compare a new run with `example_outputs/`.

## Known limitations

- The BreastPathQ challenge test set (27 other slides, in the Testing zip) was not used, because its per-patch scores are not in the public download. The BreastPathQ challenge validation set served once as the test set, with all settings chosen on the held-out set, so the results are not directly comparable with published test scores.
- The validation set has only 185 patches from 6 slides of 4 patients, so the confidence intervals are wide.
- All scores come from one pathologist.
- The U-Net learned only the Otsu mask, with its errors, because it had no manual nuclear annotations. The Otsu mask marks all dark nuclei, so the Grad-CAM test cannot show whether the evidence lies on tumor nuclei specifically.
- The U-Net was trained once (seed 42), and Grad-CAM used one seed per model (seed 1, the only saved weights).
- Grad-CAM maps are coarse: one position covers about 73 pixels per side for ResNet-18 (7x7) and 32 for the joint model (16x16), more than a nucleus.

## Author and acknowledgments

- Author: Tajwar Elahi Choudhury
- Course: GACS-7205 Digital Image Processing, University of Winnipeg, Fall 2026
- Dataset: Martel, A. L., Nofech-Mozes, S., Salama, S., Akbar, S., & Peikari, M. (2019). Assessment of Residual Breast Cancer Cellularity after Neoadjuvant Chemotherapy using Digital Pathology [Data set]. The Cancer Imaging Archive. https://doi.org/10.7937/TCIA.2019.4YIBTJNO
- TCIA: Clark, K., et al. (2013). The Cancer Imaging Archive (TCIA): Maintaining and Operating a Public Information Repository. Journal of Digital Imaging, 26(6), 1045-1057. https://doi.org/10.1007/s10278-013-9622-7
- BreastPathQ challenge paper: Petrick, N., et al. (2021). SPIE-AAPM-NCI BreastPathQ Challenge: an image analysis challenge for quantitative tumor cellularity assessment in breast cancer histology images following neoadjuvant treatment. Journal of Medical Imaging, 8(3), 034501. https://doi.org/10.1117/1.JMI.8.3.034501
- Related publication: Peikari, M., Salama, S., Nofech-Mozes, S., & Martel, A. L. (2017). Automatic cellularity assessment from post-treated breast surgical specimens. Cytometry Part A, 91(11), 1078-1087.

Code is released under the MIT license, a permissive open-source license (see `LICENSE`). The data is not covered by it and keeps the CC BY 3.0 license of the TCIA collection it was cut from.
