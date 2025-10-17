"""
Model definitions and utilities for pneumonia detection using DenseNet121.

This module provides functions to create and export DenseNet121 models
optimized for binary classification of chest X-ray images.
"""

import torch
import torch.nn as nn
import torchvision.models as models
from torch.onnx import export as torch_export
import onnx
import numpy as np
from typing import Optional, Tuple, Union
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DenseNet121Binary(nn.Module):
    """
    DenseNet121 modified for binary classification.
    
    This class wraps the pretrained DenseNet121 and modifies the final
    classifier layer for binary output (pneumonia vs normal).
    """
    
    def __init__(self, pretrained: bool = True, num_classes: int = 1, dropout_rate: float = 0.5):
        """
        Initialize DenseNet121 for binary classification.
        
        Args:
            pretrained: Whether to use pretrained weights (default: True)
            num_classes: Number of output classes (default: 1 for binary)
            dropout_rate: Dropout rate for regularization (default: 0.5)
        """
        super(DenseNet121Binary, self).__init__()
        
        # Load pretrained DenseNet121
        self.backbone = models.densenet121(pretrained=pretrained)
        
        # Get the number of input features for the classifier
        num_features = self.backbone.classifier.in_features
        
        # Replace the classifier with a custom one for binary classification
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(num_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(512, num_classes)
        )
        
        # Store configuration
        self.num_classes = num_classes
        self.dropout_rate = dropout_rate
        self.pretrained = pretrained
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.
        
        Args:
            x: Input tensor of shape (batch_size, 3, height, width)
            
        Returns:
            Output tensor of shape (batch_size, num_classes)
        """
        return self.backbone(x)
    
    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract features before the final classifier.
        
        Args:
            x: Input tensor of shape (batch_size, 3, height, width)
            
        Returns:
            Feature tensor of shape (batch_size, num_features)
        """
        # Remove the classifier to get features
        features = self.backbone.features(x)
        features = torch.nn.functional.adaptive_avg_pool2d(features, (1, 1))
        features = torch.flatten(features, 1)
        return features


def get_model(pretrained: bool = True, 
              num_classes: int = 1, 
              dropout_rate: float = 0.5,
              return_logits: bool = True) -> DenseNet121Binary:
    """
    Create a DenseNet121 model for binary classification.
    
    Args:
        pretrained: Whether to use pretrained weights (default: True)
        num_classes: Number of output classes (default: 1 for binary)
        dropout_rate: Dropout rate for regularization (default: 0.5)
        return_logits: If True, returns raw logits; if False, applies sigmoid
        
    Returns:
        DenseNet121Binary: Modified DenseNet121 model for binary classification
    """
    model = DenseNet121Binary(
        pretrained=pretrained,
        num_classes=num_classes,
        dropout_rate=dropout_rate
    )
    
    # If not returning logits, wrap with sigmoid
    if not return_logits and num_classes == 1:
        model = nn.Sequential(model, nn.Sigmoid())
    
    logger.info(f"Created DenseNet121 model:")
    logger.info(f"  - Pretrained: {pretrained}")
    logger.info(f"  - Num classes: {num_classes}")
    logger.info(f"  - Dropout rate: {dropout_rate}")
    logger.info(f"  - Return logits: {return_logits}")
    
    return model


def export_onnx(model: nn.Module, 
                out_path: str, 
                input_size: Tuple[int, int, int] = (3, 512, 512),
                batch_size: int = 1,
                opset_version: int = 11) -> str:
    """
    Export PyTorch model to ONNX format.
    
    Args:
        model: PyTorch model to export
        out_path: Path to save the ONNX model
        input_size: Input tensor size (C, H, W) (default: (3, 512, 512))
        batch_size: Batch size for export (default: 1)
        opset_version: ONNX opset version (default: 11)
        
    Returns:
        str: Path to the exported ONNX model
        
    Raises:
        Exception: If export fails
    """
    try:
        # Set model to evaluation mode
        model.eval()
        
        # Create dummy input tensor
        dummy_input = torch.randn(batch_size, *input_size)
        
        # Ensure model is on CPU for export
        model_cpu = model.cpu()
        dummy_input = dummy_input.cpu()
        
        logger.info(f"Exporting model to ONNX format...")
        logger.info(f"  - Output path: {out_path}")
        logger.info(f"  - Input size: {input_size}")
        logger.info(f"  - Batch size: {batch_size}")
        logger.info(f"  - Opset version: {opset_version}")
        
        # Export to ONNX
        torch_export(
            model_cpu,
            dummy_input,
            out_path,
            export_params=True,
            opset_version=opset_version,
            do_constant_folding=True,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes={
                'input': {0: 'batch_size'},
                'output': {0: 'batch_size'}
            }
        )
        
        # Verify the exported model
        onnx_model = onnx.load(out_path)
        onnx.checker.check_model(onnx_model)
        
        logger.info(f"Successfully exported ONNX model to {out_path}")
        logger.info(f"Model size: {onnx_model.ByteSize() / (1024 * 1024):.2f} MB")
        
        return out_path
        
    except Exception as e:
        logger.error(f"Failed to export ONNX model: {e}")
        raise


def load_model_from_checkpoint(checkpoint_path: str, 
                              device: str = 'cpu',
                              return_logits: bool = True) -> nn.Module:
    """
    Load a model from a PyTorch checkpoint.
    
    Args:
        checkpoint_path: Path to the checkpoint file
        device: Device to load the model on (default: 'cpu')
        return_logits: Whether to return logits or apply sigmoid
        
    Returns:
        nn.Module: Loaded model
    """
    try:
        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=device)
        
        # Create model
        if 'model_config' in checkpoint:
            config = checkpoint['model_config']
            model = get_model(
                pretrained=config.get('pretrained', True),
                num_classes=config.get('num_classes', 1),
                dropout_rate=config.get('dropout_rate', 0.5),
                return_logits=return_logits
            )
        else:
            # Default model configuration
            model = get_model(return_logits=return_logits)
        
        # Load state dict
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        elif 'state_dict' in checkpoint:
            model.load_state_dict(checkpoint['state_dict'])
        else:
            model.load_state_dict(checkpoint)
        
        model.to(device)
        model.eval()
        
        logger.info(f"Successfully loaded model from {checkpoint_path}")
        return model
        
    except Exception as e:
        logger.error(f"Failed to load model from checkpoint: {e}")
        raise


def get_model_info(model: nn.Module) -> dict:
    """
    Get information about the model.
    
    Args:
        model: PyTorch model
        
    Returns:
        dict: Model information including parameters, size, etc.
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    # Calculate model size in MB
    param_size = 0
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    
    buffer_size = 0
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    
    model_size_mb = (param_size + buffer_size) / (1024 * 1024)
    
    return {
        'total_parameters': total_params,
        'trainable_parameters': trainable_params,
        'non_trainable_parameters': total_params - trainable_params,
        'model_size_mb': model_size_mb,
        'model_size_mb_rounded': round(model_size_mb, 2)
    }


if __name__ == "__main__":
    """
    Demo script to test model creation and ONNX export.
    """
    print("DenseNet121 Model Demo")
    print("=" * 40)
    
    # Create model
    print("Creating DenseNet121 model...")
    model = get_model(pretrained=True, return_logits=True)
    
    # Get model info
    info = get_model_info(model)
    print(f"Model parameters: {info['total_parameters']:,}")
    print(f"Model size: {info['model_size_mb_rounded']} MB")
    
    # Test forward pass
    print("\nTesting forward pass...")
    dummy_input = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        output = model(dummy_input)
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Output range: [{output.min().item():.4f}, {output.max().item():.4f}]")
    
    # Test ONNX export
    print("\nTesting ONNX export...")
    try:
        onnx_path = "model.onnx"
        export_onnx(model, onnx_path, input_size=(3, 224, 224))
        print(f"ONNX model exported to: {onnx_path}")
    except Exception as e:
        print(f"ONNX export failed: {e}")
    
    print("\nModel creation and export demo completed!")
