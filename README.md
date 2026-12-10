# Tumor cellularity prediction on BreastPathQ

This project predicts tumor cellularity (a score from 0 to 1) in hematoxylin and eosin (H&E) stained breast cancer patches taken after chemotherapy. A pipeline with stain normalization, an Otsu mask and hand-crafted features fed to a random forest is compared with deep learning models: ResNet-18, ResNet-18 with a U-Net mask, and a joint model that predicts cellularity and a nuclear mask at the same time.

## Research objective

Given a 512x512 patch of post-treatment breast tissue, estimate how much live tumor it contains. Three questions are tested:

1. Does a ResNet-18 trained on raw images beat a random forest trained on 10 hand-crafted features, six measured from the Otsu mask (nuclear count, total nuclear area, nuclear density, mean nucleus size, nucleus size spread, nuclear to background ratio) and four texture features from the gray-level co-occurrence matrix (contrast, homogeneity, energy, correlation)?
2. Does adding a nuclear mask improve a ResNet-18 compared with the raw image alone? Two masks are tested, the Otsu mask and the U-Net mask.
3. Does the Grad-CAM (gradient-weighted class activation mapping) attention of ResNet-18 fall on nuclei rather than on background tissue?

A joint model that predicts cellularity and a nuclear mask together is also trained. It is compared with the same network trained on cellularity alone, and Grad-CAM is applied to it as well.

## Terms used

These are the terms and abbreviations used in the rest of this file, in the code and in the result tables.

- **Stain normalization (Macenko):** a method that rescales the colors of each slide to a common reference, so that staining differences between slides matter less.
- **Otsu threshold:** an automatic way to choose the cut-off that separates dark nuclei from the rest of the patch.
- **Opening and closing (morphological):** two mask clean-up operations. Opening removes small isolated white regions, closing fills small black holes inside white regions. Both use a 3x3 pixel window.
- **Otsu mask:** a black and white image of the nuclei, made without training by an Otsu threshold on the HSV (hue, saturation, value) brightness channel followed by opening and closing. In the code and in the result folder names it is written `dip_mask`, short for digital image processing.
- **U-Net mask:** the same kind of mask, predicted by a U-Net that was trained to copy the Otsu mask.
- **Hematoxylin mask:** a second reference for judging the other masks, never a model input. It is an Otsu threshold on the hematoxylin channel from color deconvolution (`hematoxylin_mask` in `part3_unet.py`). Parts 3 and 5 score their masks against it, in the columns with `hem` in the name.
- **Input types in Part 4:** what the ResNet-18 receives as its image. Raw patch, the original color image. Stain normalized patch, the same image after stain normalization. Otsu mask. U-Net mask. Raw patch + Otsu mask, the color image with the mask added as a fourth channel.
- **Joint model:** one network with two outputs, a nuclear mask and a cellularity score. The Part 7 table names this row "Joint model (mask + cellularity)".
- **Mask loss:** the part of the training signal that teaches the joint model to output the mask, binary cross-entropy plus Dice loss. The option `--no-seg` sets its weight to zero, which leaves the same network trained on the cellularity score only.
- **PK (prediction probability):** the chance that two patches with different true cellularity are ranked in the right order. 0.5 is chance level and 1 is a perfect ranking. This is the metric used by the BreastPathQ challenge.
- **ICC (intraclass correlation coefficient):** agreement between predicted and true scores. ICC(3,1) measures consistency and ICC(2,1) measures absolute agreement, so a gap between them means the predictions carry a constant offset.
- **MSE (mean squared error):** the mean of the squared differences between predicted and true score.
- **Dice:** twice the overlap of two masks divided by the sum of their areas, from 0 (no overlap) to 1 (identical).
- **IoU (intersection over union):** the overlap of two masks divided by the area covered by either of them, also from 0 to 1. For the same pair of masks it is always lower than Dice.
- **Held-out patients:** 5 of the 33 training patients, kept out of training and used only to tune settings and to stop training early. The validation set is used only for the final test, so it takes the role of a test set here.
- **Early stopping (patience 8):** training stops when the held-out error has not improved for 8 epochs in a row.
- **Seed:** the number that sets the random choices in a run. The random forest, the ResNet-18 models and the joint model are each trained three times, with seeds 1, 2 and 3, and the tables report the mean of the three runs. The U-Net in Part 3 is trained once, with seed 42, so it has a single run and no mean.
- **Leave-one-patient-out:** the random forest is refitted 33 times, each time leaving one training patient out and predicting that patient's patches. It is a stability check, done for the random forest only because a deep learning model would need 33 full retrainings. The models are compared on the validation set, not on this.
- **Bootstrap confidence interval:** a range obtained by resampling the validation slides 1000 times. A wide range means the result is uncertain.
- **Captum LayerGradCam:** the Grad-CAM implementation from the Captum library. The shuffled-mask baseline scores each patch's attention against a mask taken from another patch, which gives the chance level.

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

ResNet-18 downloads its ImageNet weights on first use, so Parts 4 and 6 need an internet connection the first time they run. Part 5 trains a U-Net from scratch and needs no download.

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
| 4 | `results/cache`, the U-Net masks in `results/cache/unet_mask`, and `dataset/train` and `dataset/validation` for the raw inputs | `results/part4_resnet/`: `summary_by_input.csv`, `all_runs.csv`, `training_curves.png`, and one folder per input type and seed, named `<input>_seed<N>` (for example `dip_mask_seed1` holds the ResNet-18 trained on the Otsu mask with seed 1), each with `val_predictions.csv`, `training_history.csv`, `summary.json`, plus `resnet18.pt` in the seed 1 folders only | image size 224, batch size 32, AdamW optimizer with learning rate 0.0001, up to 40 epochs, patience 8, 5 input types, seeds 1 to 3, early stopping on the held-out MSE |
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

- The challenge also released a separate test set (patches from 27 other slides, in the Testing zip). It was not used, because the test patches came without per-patch reference scores in the files available to us. The validation set (185 patches from 6 slides) is the held-out test set, and settings were tuned only on 5 held-out training patients. The results are therefore not comparable with scores published on the challenge test set.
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
