# Sample data

This folder holds five patches from the BreastPathQ validation set. They show the image and label format used by the code. They are not enough to run the full pipeline or to reproduce the reported results. Get the full dataset as described in the main README.

Source: BreastPathQ challenge (SPIE-AAPM-NCI, 2019; the Society of Photo-Optical Instrumentation Engineers, the American Association of Physicists in Medicine and the National Cancer Institute). The patches were cut from whole-slide images in the TCIA (The Cancer Imaging Archive) Post-NAT-BRCA collection.

License: Creative Commons Attribution 3.0 (CC BY 3.0), as stated on the TCIA collection page: https://www.cancerimagingarchive.net/collection/post-nat-brca/

Format: uncompressed `.tif` (tagged image file format) files, 512x512 pixels, red-green-blue (RGB), hematoxylin and eosin (H&E) stained, named `<slide>_<rid>.tif`. `sample_labels.csv` has one row per patch with the columns `slide` (whole-slide image ID), `rid` (patch ID within the slide) and `y` (tumor cellularity: the proportion of the tumor bed occupied by tumor cells, from 0 to 1, scored by one pathologist).

Citation: Martel, A. L., Nofech-Mozes, S., Salama, S., Akbar, S., & Peikari, M. (2019). Assessment of Residual Breast Cancer Cellularity after Neoadjuvant Chemotherapy using Digital Pathology [Data set]. The Cancer Imaging Archive. https://doi.org/10.7937/TCIA.2019.4YIBTJNO
