"""
Inference script for pneumonia detection with Grad-CAM visualization.

This script provides:
- Model checkpoint loading
- Single-image inference
- Grad-CAM heatmap generation
- Probability output and visualization saving
"""

import os
import sys
import argparse
from pathlib import Path
from typing import Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
import numpy as np
import cv2
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.cm as cm

# Add src to path for imports
sys.path.append(str(Path(__file__).parent))
from model import get_model, load_model_from_checkpoint
from augmentations import val_transforms


class GradCAM:
    """
    Grad-CAM implementation for visualizing model attention.
    
    This class generates Grad-CAM heatmaps to show which parts of the image
    the model focuses on when making predictions.
    """
    
    def __init__(self, model: nn.Module, target_layer: str = "backbone.features.denseblock4.denselayer16.conv2"):
        """
        Initialize Grad-CAM.
        
        Args:
            model: PyTorch model to analyze
            target_layer: Name of the target layer for Grad-CAM
        """
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.hook_handles = []
        
        # Register hooks
        self._register_hooks()
    
    def _register_hooks(self):
        """Register forward and backward hooks."""
        def forward_hook(module, input, output):
            self.activations = output
        
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0]
        
        # Find the target layer
        target_module = None
        for name, module in self.model.named_modules():
            if name == self.target_layer:
                target_module = module
                break
        
        if target_module is None:
            raise ValueError(f"Target layer '{self.target_layer}' not found in model")
        
        # Register hooks
        self.hook_handles.append(
            target_module.register_forward_hook(forward_hook)
        )
        self.hook_handles.append(
            target_module.register_backward_hook(backward_hook)
        )
    
    def generate_cam(self, input_tensor: torch.Tensor, class_idx: int = None) -> np.ndarray:
        """
        Generate Grad-CAM heatmap.
        
        Args:
            input_tensor: Input image tensor
            class_idx: Class index for Grad-CAM (if None, uses predicted class)
            
        Returns:
            numpy.ndarray: Grad-CAM heatmap
        """
        self.model.eval()
        
        # Forward pass
        output = self.model(input_tensor)
        
        if class_idx is None:
            class_idx = output.argmax(dim=1).item()
        
        # Backward pass
        self.model.zero_grad()
        output[0, class_idx].backward(retain_graph=True)
        
        # Generate CAM
        gradients = self.gradients[0].cpu().data.numpy()
        activations = self.activations[0].cpu().data.numpy()
        
        # Global average pooling of gradients
        weights = np.mean(gradients, axis=(1, 2))
        
        # Weighted combination of activation maps
        cam = np.zeros(activations.shape[1:], dtype=np.float32)
        for i, w in enumerate(weights):
            cam += w * activations[i, :, :]
        
        # Apply ReLU
        cam = np.maximum(cam, 0)
        
        # Normalize
        if cam.max() > 0:
            cam = cam / cam.max()
        
        return cam
    
    def remove_hooks(self):
        """Remove registered hooks."""
        for handle in self.hook_handles:
            handle.remove()
        self.hook_handles = []


class PneumoniaInference:
    """Inference class for pneumonia detection."""
    
    def __init__(self, model_path: str, device: str = 'auto'):
        """
        Initialize inference class.
        
        Args:
            model_path: Path to model checkpoint
            device: Device to run inference on ('auto', 'cpu', 'cuda')
        """
        self.model_path = Path(model_path)
        self.device = self._get_device(device)
        
        # Load model
        self.model = self._load_model()
        self.model.eval()
        
        # Initialize Grad-CAM
        self.gradcam = GradCAM(self.model)
        
        print(f"Inference initialized:")
        print(f"  - Model: {self.model_path}")
        print(f"  - Device: {self.device}")
    
    def _get_device(self, device: str) -> torch.device:
        """Get the appropriate device."""
        if device == 'auto':
            return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        return torch.device(device)
    
    def _load_model(self) -> nn.Module:
        """Load model from checkpoint."""
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model checkpoint not found: {self.model_path}")
        
        try:
            # Try loading with custom load function
            model = load_model_from_checkpoint(
                str(self.model_path),
                device=str(self.device),
                return_logits=True
            )
            print("Model loaded successfully from checkpoint")
            return model
        except Exception as e:
            print(f"Failed to load with custom function: {e}")
            print("Trying direct torch.load...")
            
            # Fallback to direct loading
            checkpoint = torch.load(self.model_path, map_location=self.device)
            
            if 'model_state_dict' in checkpoint:
                state_dict = checkpoint['model_state_dict']
            elif 'state_dict' in checkpoint:
                state_dict = checkpoint['state_dict']
            else:
                state_dict = checkpoint
            
            # Create model
            model = get_model(pretrained=False, return_logits=True)
            model.load_state_dict(state_dict)
            model.to(self.device)
            
            print("Model loaded successfully with direct loading")
            return model
    
    def preprocess_image(self, image_path: str) -> torch.Tensor:
        """
        Preprocess image for inference.
        
        Args:
            image_path: Path to input image
            
        Returns:
            torch.Tensor: Preprocessed image tensor
        """
        # Load image
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")
        
        # Convert BGR to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Apply validation transforms
        transformed = val_transforms(image=image)
        image_tensor = transformed['image']
        
        # Add batch dimension
        image_tensor = image_tensor.unsqueeze(0)
        
        return image_tensor.to(self.device)
    
    def predict(self, image_path: str) -> Tuple[float, str]:
        """
        Run inference on a single image.
        
        Args:
            image_path: Path to input image
            
        Returns:
            Tuple of (probability, prediction_label)
        """
        # Preprocess image
        image_tensor = self.preprocess_image(image_path)
        
        # Run inference
        with torch.no_grad():
            logits = self.model(image_tensor)
            probability = torch.sigmoid(logits).item()
        
        # Determine prediction
        prediction = "pneumonia" if probability > 0.5 else "normal"
        
        return probability, prediction
    
    def generate_gradcam(self, image_path: str, output_dir: str) -> str:
        """
        Generate Grad-CAM heatmap for an image.
        
        Args:
            image_path: Path to input image
            output_dir: Directory to save heatmap
            
        Returns:
            str: Path to saved heatmap
        """
        # Preprocess image
        image_tensor = self.preprocess_image(image_path)
        
        # Generate Grad-CAM
        cam = self.gradcam.generate_cam(image_tensor)
        
        # Load original image
        original_image = cv2.imread(str(image_path))
        original_image = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)
        
        # Resize CAM to match original image
        cam_resized = cv2.resize(cam, (original_image.shape[1], original_image.shape[0]))
        
        # Create heatmap
        heatmap = cm.jet(cam_resized)[:, :, :3]
        heatmap = (heatmap * 255).astype(np.uint8)
        
        # Overlay heatmap on original image
        overlay = cv2.addWeighted(original_image, 0.6, heatmap, 0.4, 0)
        
        # Create output directory
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save heatmap
        image_name = Path(image_path).stem
        heatmap_path = output_path / f"{image_name}_gradcam.jpg"
        
        # Convert RGB to BGR for OpenCV
        overlay_bgr = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(heatmap_path), overlay_bgr)
        
        return str(heatmap_path)
    
    def run_inference(self, image_path: str, output_dir: str) -> Tuple[float, str, str]:
        """
        Run complete inference with Grad-CAM.
        
        Args:
            image_path: Path to input image
            output_dir: Directory to save outputs
            
        Returns:
            Tuple of (probability, prediction, heatmap_path)
        """
        # Run prediction
        probability, prediction = self.predict(image_path)
        
        # Generate Grad-CAM
        heatmap_path = self.generate_gradcam(image_path, output_dir)
        
        return probability, prediction, heatmap_path


def main():
    """Main inference function."""
    parser = argparse.ArgumentParser(description='Run pneumonia detection inference with Grad-CAM')
    parser.add_argument('--model', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--image', type=str, required=True,
                       help='Path to input image')
    parser.add_argument('--out_dir', type=str, default='outputs',
                       help='Output directory for heatmaps')
    
    args = parser.parse_args()
    
    # Validate inputs
    if not Path(args.model).exists():
        print(f"Error: Model checkpoint not found: {args.model}")
        return
    
    if not Path(args.image).exists():
        print(f"Error: Image not found: {args.image}")
        return
    
    try:
        # Initialize inference
        print("Initializing inference...")
        inference = PneumoniaInference(args.model)
        
        # Run inference
        print(f"Running inference on: {args.image}")
        probability, prediction, heatmap_path = inference.run_inference(args.image, args.out_dir)
        
        # Print results
        print("\n" + "="*50)
        print("INFERENCE RESULTS")
        print("="*50)
        print(f"Image: {args.image}")
        print(f"Prediction: {prediction}")
        print(f"Probability: {probability:.4f}")
        print(f"Confidence: {max(probability, 1-probability)*100:.1f}%")
        print(f"Grad-CAM heatmap: {heatmap_path}")
        print("="*50)
        
    except Exception as e:
        print(f"Error during inference: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
