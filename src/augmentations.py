"""
Data augmentation transforms using albumentations for medical imaging.

This module defines comprehensive augmentation pipelines for training and validation
of chest X-ray and medical imaging models.
"""

import albumentations as A
from albumentations.pytorch import ToTensorV2


def get_train_transforms(image_size: int = 224) -> A.Compose:
    """
    Create training augmentation pipeline with comprehensive transforms.
    
    Args:
        image_size: Target image size for resizing (default: 224)
        
    Returns:
        albumentations.Compose: Training augmentation pipeline
    """
    return A.Compose([
        # Resize to target size
        A.Resize(height=image_size, width=image_size, interpolation=1),  # INTER_LINEAR
        
        # Geometric augmentations
        A.Perspective(scale=(0.05, 0.1), keep_size=True, p=0.3),
        A.Rotate(limit=15, interpolation=1, border_mode=0, value=0, p=0.3),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.1),  # Less common for chest X-rays but useful for generalization
        
        # Photometric augmentations
        A.RandomBrightnessContrast(
            brightness_limit=0.2,
            contrast_limit=0.2,
            brightness_by_max=True,
            p=0.5
        ),
        A.HueSaturationValue(
            hue_shift_limit=10,
            sat_shift_limit=20,
            val_shift_limit=20,
            p=0.3
        ),
        A.RandomGamma(gamma_limit=(80, 120), p=0.3),
        
        # Noise and compression artifacts
        A.GaussNoise(var_limit=(10.0, 50.0), mean=0, p=0.3),
        A.ImageCompression(quality_lower=85, quality_upper=100, compression_type=0, p=0.3),
        
        # Additional augmentations for medical imaging
        A.ElasticTransform(
            alpha=1,
            sigma=50,
            alpha_affine=50,
            interpolation=1,
            border_mode=0,
            value=0,
            p=0.2
        ),
        A.GridDistortion(
            num_steps=5,
            distort_limit=0.3,
            interpolation=1,
            border_mode=0,
            value=0,
            p=0.2
        ),
        
        # Normalization (ImageNet stats commonly used for pre-trained models)
        A.Normalize(
            mean=[0.485, 0.456, 0.406],  # ImageNet mean
            std=[0.229, 0.224, 0.225],   # ImageNet std
            max_pixel_value=255.0
        ),
        
        # Convert to tensor
        ToTensorV2()
    ])


def get_val_transforms(image_size: int = 224) -> A.Compose:
    """
    Create validation preprocessing pipeline with minimal transforms.
    
    Args:
        image_size: Target image size for resizing (default: 224)
        
    Returns:
        albumentations.Compose: Validation preprocessing pipeline
    """
    return A.Compose([
        # Resize to target size
        A.Resize(height=image_size, width=image_size, interpolation=1),  # INTER_LINEAR
        
        # Normalization (same as training)
        A.Normalize(
            mean=[0.485, 0.456, 0.406],  # ImageNet mean
            std=[0.229, 0.224, 0.225],   # ImageNet std
            max_pixel_value=255.0
        ),
        
        # Convert to tensor
        ToTensorV2()
    ])


# Export the transform pipelines
train_transforms = get_train_transforms()
val_transforms = get_val_transforms()


# Additional specialized transforms for different use cases
def get_light_train_transforms(image_size: int = 224) -> A.Compose:
    """
    Light training augmentation for when aggressive augmentation is not desired.
    
    Args:
        image_size: Target image size for resizing (default: 224)
        
    Returns:
        albumentations.Compose: Light training augmentation pipeline
    """
    return A.Compose([
        A.Resize(height=image_size, width=image_size, interpolation=1),
        A.HorizontalFlip(p=0.5),
        A.RandomBrightnessContrast(
            brightness_limit=0.1,
            contrast_limit=0.1,
            brightness_by_max=True,
            p=0.3
        ),
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
            max_pixel_value=255.0
        ),
        ToTensorV2()
    ])


def get_heavy_train_transforms(image_size: int = 224) -> A.Compose:
    """
    Heavy training augmentation for maximum data augmentation.
    
    Args:
        image_size: Target image size for resizing (default: 224)
        
    Returns:
        albumentations.Compose: Heavy training augmentation pipeline
    """
    return A.Compose([
        A.Resize(height=image_size, width=image_size, interpolation=1),
        
        # Geometric augmentations
        A.Perspective(scale=(0.1, 0.15), keep_size=True, p=0.4),
        A.Rotate(limit=20, interpolation=1, border_mode=0, value=0, p=0.4),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.2),
        A.ShiftScaleRotate(
            shift_limit=0.1,
            scale_limit=0.1,
            rotate_limit=15,
            interpolation=1,
            border_mode=0,
            value=0,
            p=0.3
        ),
        
        # Photometric augmentations
        A.RandomBrightnessContrast(
            brightness_limit=0.3,
            contrast_limit=0.3,
            brightness_by_max=True,
            p=0.6
        ),
        A.HueSaturationValue(
            hue_shift_limit=15,
            sat_shift_limit=30,
            val_shift_limit=30,
            p=0.4
        ),
        A.RandomGamma(gamma_limit=(70, 130), p=0.4),
        A.CLAHE(clip_limit=4.0, tile_grid_size=(8, 8), p=0.3),
        
        # Noise and compression
        A.GaussNoise(var_limit=(10.0, 80.0), mean=0, p=0.4),
        A.ImageCompression(quality_lower=80, quality_upper=100, compression_type=0, p=0.4),
        A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.5), p=0.2),
        
        # Advanced augmentations
        A.ElasticTransform(
            alpha=2,
            sigma=50,
            alpha_affine=50,
            interpolation=1,
            border_mode=0,
            value=0,
            p=0.3
        ),
        A.GridDistortion(
            num_steps=5,
            distort_limit=0.4,
            interpolation=1,
            border_mode=0,
            value=0,
            p=0.3
        ),
        A.OpticalDistortion(
            distort_limit=0.3,
            shift_limit=0.1,
            interpolation=1,
            border_mode=0,
            value=0,
            p=0.2
        ),
        
        # Normalization
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
            max_pixel_value=255.0
        ),
        
        ToTensorV2()
    ])


# Export additional transform variants
light_train_transforms = get_light_train_transforms()
heavy_train_transforms = get_heavy_train_transforms()


if __name__ == "__main__":
    """
    Demo script to show how to use the augmentation transforms.
    """
    import cv2
    import numpy as np
    from matplotlib import pyplot as plt
    
    # Create a sample image
    sample_image = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
    
    print("Augmentation Transforms Demo")
    print("=" * 40)
    
    # Test training transforms
    print("Testing training transforms...")
    train_augmented = train_transforms(image=sample_image)["image"]
    print(f"Training transform output shape: {train_augmented.shape}")
    print(f"Training transform output type: {type(train_augmented)}")
    
    # Test validation transforms
    print("\nTesting validation transforms...")
    val_augmented = val_transforms(image=sample_image)["image"]
    print(f"Validation transform output shape: {val_augmented.shape}")
    print(f"Validation transform output type: {type(val_augmented)}")
    
    print("\nAvailable transforms:")
    print("- train_transforms: Comprehensive training augmentation")
    print("- val_transforms: Basic validation preprocessing")
    print("- light_train_transforms: Light training augmentation")
    print("- heavy_train_transforms: Heavy training augmentation")
    
    print("\nUsage example:")
    print("from src.augmentations import train_transforms, val_transforms")
    print("augmented = train_transforms(image=your_image)['image']")
