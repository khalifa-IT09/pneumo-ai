"""
Training script for pneumonia detection using DenseNet121.

This script provides a complete training pipeline with:
- Custom dataset compatible with albumentations
- Mixed precision training with CUDA support
- Validation AUROC computation
- Model checkpointing and metrics logging
"""

import os
import sys
import argparse
import csv
import time
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import torch.cuda.amp as amp
from torch.cuda.amp import autocast, GradScaler

import numpy as np
from sklearn.metrics import roc_auc_score
import albumentations as A
from albumentations.pytorch import ToTensorV2
from PIL import Image
import cv2

# Add src to path for imports
sys.path.append(str(Path(__file__).parent))
from model import get_model
from augmentations import train_transforms, val_transforms


class PneumoniaDataset(Dataset):
    """
    Custom dataset for pneumonia detection compatible with albumentations.
    
    Expected directory structure:
    data/
    ├── train/
    │   ├── normal/
    │   └── pneumonia/
    └── val/
        ├── normal/
        └── pneumonia/
    """
    
    def __init__(self, data_dir: str, split: str, transform: Optional[A.Compose] = None):
        """
        Initialize the dataset.
        
        Args:
            data_dir: Root directory containing train/val splits
            split: 'train' or 'val'
            transform: Albumentations transform pipeline
        """
        self.data_dir = Path(data_dir)
        self.split = split
        self.transform = transform
        
        # Define class mapping
        self.class_to_idx = {'normal': 0, 'pneumonia': 1}
        self.idx_to_class = {0: 'normal', 1: 'pneumonia'}
        
        # Load image paths and labels
        self.samples = self._load_samples()
        
        print(f"Loaded {len(self.samples)} samples for {split} split")
        
    def _load_samples(self) -> List[Tuple[str, int]]:
        """Load image paths and corresponding labels."""
        samples = []
        split_dir = self.data_dir / self.split
        
        if not split_dir.exists():
            raise ValueError(f"Split directory {split_dir} does not exist")
        
        for class_name, class_idx in self.class_to_idx.items():
            class_dir = split_dir / class_name
            if not class_dir.exists():
                print(f"Warning: Class directory {class_dir} does not exist")
                continue
                
            # Find all image files
            image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}
            for ext in image_extensions:
                for img_path in class_dir.glob(f"*{ext}"):
                    samples.append((str(img_path), class_idx))
                for img_path in class_dir.glob(f"*{ext.upper()}"):
                    samples.append((str(img_path), class_idx))
        
        return samples
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """Get a sample from the dataset."""
        img_path, label = self.samples[idx]
        
        # Load image
        image = cv2.imread(img_path)
        if image is None:
            raise ValueError(f"Could not load image: {img_path}")
        
        # Convert BGR to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Apply transforms
        if self.transform:
            transformed = self.transform(image=image)
            image = transformed['image']
        
        return image, label


class Trainer:
    """Training class for pneumonia detection model."""
    
    def __init__(self, 
                 model: nn.Module,
                 train_loader: DataLoader,
                 val_loader: DataLoader,
                 device: torch.device,
                 use_amp: bool = False):
        """
        Initialize the trainer.
        
        Args:
            model: PyTorch model to train
            train_loader: Training data loader
            val_loader: Validation data loader
            device: Device to train on
            use_amp: Whether to use automatic mixed precision
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.use_amp = use_amp
        
        # Initialize optimizer and loss
        self.optimizer = optim.Adam(self.model.parameters(), lr=1e-4)
        self.criterion = nn.BCEWithLogitsLoss()
        
        # Mixed precision scaler
        self.scaler = GradScaler() if use_amp else None
        
        # Training state
        self.best_auc = 0.0
        self.train_losses = []
        self.val_losses = []
        self.val_aucs = []
        
        # Create models directory
        self.models_dir = Path("models")
        self.models_dir.mkdir(exist_ok=True)
        
        print(f"Trainer initialized:")
        print(f"  - Device: {device}")
        print(f"  - Mixed precision: {use_amp}")
        print(f"  - Train samples: {len(train_loader.dataset)}")
        print(f"  - Val samples: {len(val_loader.dataset)}")
    
    def train_epoch(self) -> float:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        for batch_idx, (data, target) in enumerate(self.train_loader):
            data, target = data.to(self.device), target.to(self.device).float()
            
            self.optimizer.zero_grad()
            
            if self.use_amp:
                with autocast():
                    output = self.model(data).squeeze()
                    loss = self.criterion(output, target)
                
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                output = self.model(data).squeeze()
                loss = self.criterion(output, target)
                loss.backward()
                self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            
            if batch_idx % 50 == 0:
                print(f"Batch {batch_idx}/{len(self.train_loader)}, Loss: {loss.item():.4f}")
        
        avg_loss = total_loss / num_batches
        self.train_losses.append(avg_loss)
        return avg_loss
    
    def validate(self) -> Tuple[float, float]:
        """Validate the model and compute AUROC."""
        self.model.eval()
        total_loss = 0.0
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for data, target in self.val_loader:
                data, target = data.to(self.device), target.to(self.device).float()
                
                if self.use_amp:
                    with autocast():
                        output = self.model(data).squeeze()
                        loss = self.criterion(output, target)
                else:
                    output = self.model(data).squeeze()
                    loss = self.criterion(output, target)
                
                total_loss += loss.item()
                
                # Convert logits to probabilities
                probs = torch.sigmoid(output).cpu().numpy()
                all_predictions.extend(probs)
                all_targets.extend(target.cpu().numpy())
        
        avg_loss = total_loss / len(self.val_loader)
        auc = roc_auc_score(all_targets, all_predictions)
        
        self.val_losses.append(avg_loss)
        self.val_aucs.append(auc)
        
        return avg_loss, auc
    
    def save_checkpoint(self, epoch: int, is_best: bool = False):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_auc': self.best_auc,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'val_aucs': self.val_aucs,
            'model_config': {
                'pretrained': True,
                'num_classes': 1,
                'dropout_rate': 0.5
            }
        }
        
        # Save regular checkpoint
        checkpoint_path = self.models_dir / f"checkpoint_epoch_{epoch}.pt"
        torch.save(checkpoint, checkpoint_path)
        
        # Save best model
        if is_best:
            best_path = self.models_dir / "pneumonia_best.pt"
            torch.save(checkpoint, best_path)
            print(f"New best model saved to {best_path}")
    
    def save_metrics_csv(self):
        """Save training metrics to CSV."""
        csv_path = self.models_dir / "metrics.csv"
        
        with open(csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['epoch', 'train_loss', 'val_loss', 'val_auc'])
            
            for i in range(len(self.train_losses)):
                writer.writerow([
                    i + 1,
                    self.train_losses[i],
                    self.val_losses[i],
                    self.val_aucs[i]
                ])
        
        print(f"Metrics saved to {csv_path}")
    
    def train(self, epochs: int):
        """Main training loop."""
        print(f"Starting training for {epochs} epochs...")
        start_time = time.time()
        
        for epoch in range(epochs):
            print(f"\nEpoch {epoch + 1}/{epochs}")
            print("-" * 50)
            
            # Train
            train_loss = self.train_epoch()
            print(f"Train Loss: {train_loss:.4f}")
            
            # Validate
            val_loss, val_auc = self.validate()
            print(f"Val Loss: {val_loss:.4f}")
            print(f"Val AUROC: {val_auc:.4f}")
            
            # Save checkpoint
            is_best = val_auc > self.best_auc
            if is_best:
                self.best_auc = val_auc
                print(f"New best AUROC: {self.best_auc:.4f}")
            
            self.save_checkpoint(epoch + 1, is_best)
            
            # Save metrics
            self.save_metrics_csv()
        
        training_time = time.time() - start_time
        print(f"\nTraining completed in {training_time:.2f} seconds")
        print(f"Best validation AUROC: {self.best_auc:.4f}")


def create_data_loaders(data_dir: str, 
                       batch_size: int, 
                       image_size: int,
                       num_workers: int = 4) -> Tuple[DataLoader, DataLoader]:
    """Create training and validation data loaders."""
    
    # Create datasets
    train_dataset = PneumoniaDataset(
        data_dir=data_dir,
        split='train',
        transform=train_transforms
    )
    
    val_dataset = PneumoniaDataset(
        data_dir=data_dir,
        split='val',
        transform=val_transforms
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description='Train pneumonia detection model')
    parser.add_argument('--data_dir', type=str, default='data',
                       help='Path to dataset directory')
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size for training')
    parser.add_argument('--lr', type=float, default=1e-4,
                       help='Learning rate')
    parser.add_argument('--image_size', type=int, default=224,
                       help='Image size for training')
    parser.add_argument('--amp', action='store_true',
                       help='Use automatic mixed precision')
    parser.add_argument('--num_workers', type=int, default=4,
                       help='Number of data loader workers')
    
    args = parser.parse_args()
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create model
    print("Creating model...")
    model = get_model(pretrained=True, return_logits=True)
    
    # Create data loaders
    print("Creating data loaders...")
    train_loader, val_loader = create_data_loaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        image_size=args.image_size,
        num_workers=args.num_workers
    )
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        use_amp=args.amp
    )
    
    # Start training
    trainer.train(epochs=args.epochs)


if __name__ == "__main__":
    main()
