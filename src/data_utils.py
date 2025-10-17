"""
Data utilities for downloading and organizing medical imaging datasets.

This module provides functions to download and organize:
- CheXpert dataset (requires registration)
- MIMIC-CXR dataset (requires registration and completion of CITI training)
- CXR-phone dataset from PhysioNet (requires PhysioNet credentials)

The module creates ImageFolder-compatible directory structures for PyTorch training.
"""

import os
import shutil
import requests
import zipfile
import tarfile
from pathlib import Path
from typing import Tuple, Optional, Dict, Any
import logging
from urllib.parse import urlparse
import subprocess
import sys

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DatasetDownloader:
    """Handles downloading and organizing medical imaging datasets."""
    
    def __init__(self, data_root: str = "data"):
        """
        Initialize the dataset downloader.
        
        Args:
            data_root: Root directory for storing datasets
        """
        self.data_root = Path(data_root)
        self.data_root.mkdir(exist_ok=True)
        
    def download_chexpert(self, 
                         download_dir: Optional[str] = None,
                         instruct_only: bool = False) -> str:
        """
        Download or provide instructions for downloading CheXpert dataset.
        
        Args:
            download_dir: Directory to download to (default: data/chexpert)
            instruct_only: If True, only print instructions without downloading
            
        Returns:
            Path to the downloaded dataset directory
        """
        if download_dir is None:
            download_dir = self.data_root / "chexpert"
        else:
            download_dir = Path(download_dir)
            
        download_dir.mkdir(parents=True, exist_ok=True)
        
        if instruct_only:
            print("=" * 60)
            print("CHEXPERT DATASET DOWNLOAD INSTRUCTIONS")
            print("=" * 60)
            print("1. Visit: https://stanfordmlgroup.github.io/competitions/chexpert/")
            print("2. Click 'Download' and complete the registration form")
            print("3. Accept the data use agreement")
            print("4. Download the following files:")
            print("   - CheXpert-v1.0-small.zip (for small dataset)")
            print("   - CheXpert-v1.0.zip (for full dataset)")
            print("5. Extract the downloaded files to:", download_dir)
            print("6. The structure should be:")
            print("   chexpert/")
            print("   ├── CheXpert-v1.0-small/")
            print("   │   ├── train/")
            print("   │   ├── valid/")
            print("   │   └── CheXpert-v1.0-small.csv")
            print("   └── CheXpert-v1.0/")
            print("       ├── train/")
            print("       ├── valid/")
            print("       └── CheXpert-v1.0.csv")
            print("=" * 60)
            return str(download_dir)
        
        # Check if dataset already exists
        if (download_dir / "CheXpert-v1.0-small").exists() or (download_dir / "CheXpert-v1.0").exists():
            logger.info(f"CheXpert dataset already exists at {download_dir}")
            return str(download_dir)
            
        logger.warning("CheXpert requires manual download. Please follow the instructions above.")
        return str(download_dir)
    
    def download_mimic_cxr(self, 
                          download_dir: Optional[str] = None,
                          instruct_only: bool = False) -> str:
        """
        Download or provide instructions for downloading MIMIC-CXR dataset.
        
        Args:
            download_dir: Directory to download to (default: data/mimic_cxr)
            instruct_only: If True, only print instructions without downloading
            
        Returns:
            Path to the downloaded dataset directory
        """
        if download_dir is None:
            download_dir = self.data_root / "mimic_cxr"
        else:
            download_dir = Path(download_dir)
            
        download_dir.mkdir(parents=True, exist_ok=True)
        
        if instruct_only:
            print("=" * 60)
            print("MIMIC-CXR DATASET DOWNLOAD INSTRUCTIONS")
            print("=" * 60)
            print("1. Visit: https://physionet.org/content/mimic-cxr/2.0.0/")
            print("2. Complete CITI training: https://www.citiprogram.org/")
            print("3. Request access to MIMIC-CXR dataset")
            print("4. Once approved, download the dataset files")
            print("5. Extract files to:", download_dir)
            print("6. The structure should be:")
            print("   mimic_cxr/")
            print("   ├── files/")
            print("   │   ├── p10/")
            print("   │   ├── p11/")
            print("   │   └── ...")
            print("   └── mimic-cxr-2.0.0-chest-x-ray-dicom.zip")
            print("=" * 60)
            return str(download_dir)
        
        # Check if dataset already exists
        if (download_dir / "files").exists():
            logger.info(f"MIMIC-CXR dataset already exists at {download_dir}")
            return str(download_dir)
            
        logger.warning("MIMIC-CXR requires manual download and approval. Please follow the instructions above.")
        return str(download_dir)
    
    def download_cxr_phone(self, 
                          download_dir: Optional[str] = None,
                          physionet_username: Optional[str] = None,
                          physionet_password: Optional[str] = None) -> str:
        """
        Download CXR-phone dataset from PhysioNet.
        
        Args:
            download_dir: Directory to download to (default: data/cxr_phone)
            physionet_username: PhysioNet username (if None, will prompt)
            physionet_password: PhysioNet password (if None, will prompt)
            
        Returns:
            Path to the downloaded dataset directory
        """
        if download_dir is None:
            download_dir = self.data_root / "cxr_phone"
        else:
            download_dir = Path(download_dir)
            
        download_dir.mkdir(parents=True, exist_ok=True)
        
        # Check if dataset already exists
        if (download_dir / "CXR-phone").exists():
            logger.info(f"CXR-phone dataset already exists at {download_dir}")
            return str(download_dir)
        
        # Get credentials if not provided
        if not physionet_username:
            physionet_username = input("Enter PhysioNet username: ")
        if not physionet_password:
            import getpass
            physionet_password = getpass.getpass("Enter PhysioNet password: ")
        
        try:
            # Install wfdb if not available
            try:
                import wfdb
            except ImportError:
                logger.info("Installing wfdb package...")
                subprocess.check_call([sys.executable, "-m", "pip", "install", "wfdb"])
                import wfdb
            
            # Download the dataset
            logger.info("Downloading CXR-phone dataset from PhysioNet...")
            wfdb.dl_database('cxr-phone', dl_dir=str(download_dir), 
                           username=physionet_username, password=physionet_password)
            
            logger.info(f"CXR-phone dataset downloaded to {download_dir}")
            return str(download_dir)
            
        except Exception as e:
            logger.error(f"Failed to download CXR-phone dataset: {e}")
            logger.info("Please ensure you have valid PhysioNet credentials and internet connection.")
            return str(download_dir)
    
    def create_imagefolder_structure(self, 
                                   source_dir: str,
                                   target_dir: str,
                                   class_mapping: Optional[Dict[str, str]] = None) -> str:
        """
        Create ImageFolder-compatible directory structure.
        
        Args:
            source_dir: Source directory containing images
            target_dir: Target directory for ImageFolder structure
            class_mapping: Optional mapping from source class names to target class names
            
        Returns:
            Path to the created ImageFolder structure
        """
        source_path = Path(source_dir)
        target_path = Path(target_dir)
        
        if not source_path.exists():
            raise ValueError(f"Source directory {source_dir} does not exist")
        
        # Create target directory structure
        for split in ['train', 'val', 'test']:
            (target_path / split).mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Created ImageFolder structure at {target_path}")
        return str(target_path)
    
    def create_splits(self, 
                     root_dir: str,
                     train_ratio: float = 0.8,
                     val_ratio: float = 0.1,
                     test_ratio: Optional[float] = None,
                     random_seed: int = 42) -> Tuple[str, str, str]:
        """
        Create train/validation/test splits from a dataset.
        
        Args:
            root_dir: Root directory containing images organized by class
            train_ratio: Ratio of data for training (default: 0.8)
            val_ratio: Ratio of data for validation (default: 0.1)
            test_ratio: Ratio of data for testing (if None, uses remaining data)
            random_seed: Random seed for reproducibility
            
        Returns:
            Tuple of (train_dir, val_dir, test_dir) paths
        """
        import random
        from sklearn.model_selection import train_test_split
        
        root_path = Path(root_dir)
        if not root_path.exists():
            raise ValueError(f"Root directory {root_dir} does not exist")
        
        # Calculate test ratio if not provided
        if test_ratio is None:
            test_ratio = 1.0 - train_ratio - val_ratio
        
        if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
            raise ValueError("Ratios must sum to 1.0")
        
        # Set random seed
        random.seed(random_seed)
        
        # Find all image files
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
        all_images = []
        for ext in image_extensions:
            all_images.extend(root_path.rglob(f"*{ext}"))
            all_images.extend(root_path.rglob(f"*{ext.upper()}"))
        
        if not all_images:
            raise ValueError(f"No image files found in {root_dir}")
        
        logger.info(f"Found {len(all_images)} images")
        
        # Create splits
        train_images, temp_images = train_test_split(
            all_images, train_size=train_ratio, random_state=random_seed
        )
        
        val_size = val_ratio / (val_ratio + test_ratio)
        val_images, test_images = train_test_split(
            temp_images, train_size=val_size, random_state=random_seed
        )
        
        # Create output directories
        output_dir = root_path.parent / f"{root_path.name}_splits"
        train_dir = output_dir / "train"
        val_dir = output_dir / "val"
        test_dir = output_dir / "test"
        
        for split_dir in [train_dir, val_dir, test_dir]:
            split_dir.mkdir(parents=True, exist_ok=True)
        
        # Copy files to appropriate splits
        def copy_files_to_split(image_list, target_dir):
            for img_path in image_list:
                # Preserve directory structure
                rel_path = img_path.relative_to(root_path)
                target_path = target_dir / rel_path
                target_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(img_path, target_path)
        
        copy_files_to_split(train_images, train_dir)
        copy_files_to_split(val_images, val_dir)
        copy_files_to_split(test_images, test_dir)
        
        logger.info(f"Created splits:")
        logger.info(f"  Train: {len(train_images)} images -> {train_dir}")
        logger.info(f"  Val: {len(val_images)} images -> {val_dir}")
        logger.info(f"  Test: {len(test_images)} images -> {test_dir}")
        
        return str(train_dir), str(val_dir), str(test_dir)


def main():
    """
    Demonstrate how to prepare a small sample dataset.
    This function shows the workflow for downloading and organizing datasets.
    """
    print("Medical Imaging Dataset Preparation Demo")
    print("=" * 50)
    
    # Initialize downloader
    downloader = DatasetDownloader()
    
    # 1. CheXpert instructions (requires registration)
    print("\n1. CheXpert Dataset:")
    chexpert_dir = downloader.download_chexpert(instruct_only=True)
    
    # 2. MIMIC-CXR instructions (requires registration and CITI training)
    print("\n2. MIMIC-CXR Dataset:")
    mimic_dir = downloader.download_mimic_cxr(instruct_only=True)
    
    # 3. CXR-phone download (requires PhysioNet credentials)
    print("\n3. CXR-phone Dataset:")
    print("This dataset can be downloaded automatically if you have PhysioNet credentials.")
    print("To download, uncomment the following lines and provide credentials:")
    print("# cxr_phone_dir = downloader.download_cxr_phone()")
    
    # 4. Create sample ImageFolder structure
    print("\n4. Creating sample ImageFolder structure...")
    sample_dir = downloader.data_root / "sample_dataset"
    sample_dir.mkdir(exist_ok=True)
    
    # Create sample class directories
    for class_name in ['normal', 'pneumonia']:
        class_dir = sample_dir / class_name
        class_dir.mkdir(exist_ok=True)
        # Create a placeholder file
        (class_dir / f"sample_{class_name}.txt").touch()
    
    # Create ImageFolder structure
    imagefolder_dir = downloader.create_imagefolder_structure(
        str(sample_dir), 
        str(downloader.data_root / "imagefolder_sample")
    )
    
    # 5. Create data splits
    print("\n5. Creating data splits...")
    try:
        train_dir, val_dir, test_dir = downloader.create_splits(
            str(sample_dir),
            train_ratio=0.8,
            val_ratio=0.1
        )
        print(f"Created splits: {train_dir}, {val_dir}, {test_dir}")
    except Exception as e:
        print(f"Note: Could not create splits for sample dataset: {e}")
    
    print("\n" + "=" * 50)
    print("Dataset preparation demo completed!")
    print("\nNext steps:")
    print("1. Register and download CheXpert dataset")
    print("2. Complete CITI training and request MIMIC-CXR access")
    print("3. Download CXR-phone with PhysioNet credentials")
    print("4. Use create_splits() to organize your downloaded datasets")


if __name__ == "__main__":
    main()
