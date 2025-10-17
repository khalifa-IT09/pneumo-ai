# Pneumo-AI Data Utilities

This repository contains utilities for downloading and organizing medical imaging datasets for pneumonia detection and chest X-ray analysis.

## Features

- **CheXpert Dataset**: Instructions for downloading the CheXpert dataset (requires registration)
- **MIMIC-CXR Dataset**: Instructions for downloading MIMIC-CXR dataset (requires CITI training and approval)
- **CXR-phone Dataset**: Automated download from PhysioNet (requires PhysioNet credentials)
- **ImageFolder Structure**: Creates PyTorch-compatible directory structures
- **Data Splits**: Automatically creates train/validation/test splits

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Basic Usage

```python
from src.data_utils import DatasetDownloader

# Initialize downloader
downloader = DatasetDownloader(data_root="data")

# Get instructions for CheXpert (requires manual registration)
chexpert_dir = downloader.download_chexpert(instruct_only=True)

# Get instructions for MIMIC-CXR (requires CITI training)
mimic_dir = downloader.download_mimic_cxr(instruct_only=True)

# Download CXR-phone (requires PhysioNet credentials)
cxr_phone_dir = downloader.download_cxr_phone(
    physionet_username="your_username",
    physionet_password="your_password"
)
```

### Creating Data Splits

```python
# Create train/val/test splits
train_dir, val_dir, test_dir = downloader.create_splits(
    root_dir="path/to/your/dataset",
    train_ratio=0.8,
    val_ratio=0.1
)
```

### Creating ImageFolder Structure

```python
# Create PyTorch ImageFolder structure
imagefolder_dir = downloader.create_imagefolder_structure(
    source_dir="path/to/source",
    target_dir="path/to/target"
)
```

## Dataset Requirements

### CheXpert
- **Registration**: Required at https://stanfordmlgroup.github.io/competitions/chexpert/
- **Data Use Agreement**: Must be accepted
- **Size**: ~11GB for small dataset, ~40GB for full dataset

### MIMIC-CXR
- **CITI Training**: Required at https://www.citiprogram.org/
- **PhysioNet Access**: Must be approved for MIMIC-CXR
- **Size**: ~10GB

### CXR-phone
- **PhysioNet Account**: Free registration at https://physionet.org/
- **Size**: ~1GB

## Running the Demo

```bash
python src/data_utils.py
```

This will demonstrate the complete workflow for preparing datasets.

## Directory Structure

After running the utilities, your data directory will look like:

```
data/
├── chexpert/           # CheXpert dataset (after manual download)
├── mimic_cxr/          # MIMIC-CXR dataset (after manual download)
├── cxr_phone/          # CXR-phone dataset (downloaded automatically)
├── sample_dataset/     # Sample dataset for testing
└── imagefolder_sample/ # ImageFolder structure example
```

## Notes

- Some datasets require manual registration and approval
- Credentials are needed for PhysioNet downloads
- The utilities handle common image formats (jpg, png, tiff, etc.)
- Data splits are created with reproducible random seeds
