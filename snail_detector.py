#!/usr/bin/env python3
"""
Snail Detection Program
A simple Python program to detect if a picture contains a snail.
Uses a pre-trained ResNet model from torchvision for image classification.
"""

import argparse
import os
import sys
from typing import Tuple, List
import torch
import torch.nn.functional as F
from torchvision import transforms, models
from PIL import Image
import requests
import json

class SnailDetector:
    """A class for detecting snails in images using a pre-trained neural network."""
    
    def __init__(self):
        """Initialize the snail detector with a pre-trained ResNet model."""
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        # Load pre-trained ResNet model
        self.model = models.resnet50(pretrained=True)
        self.model.eval()
        self.model.to(self.device)
        
        # Define image preprocessing transforms
        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        # Load ImageNet class labels
        self.class_labels = self._load_imagenet_labels()
        
        # Define snail-related class indices (ImageNet classes)
        self.snail_classes = {
            71: "conch",
            72: "nautilus, chambered nautilus, pearly nautilus, Nautilus pompilius",
            73: "slug",
            74: "snail"
        }
    
    def _load_imagenet_labels(self) -> List[str]:
        """Load ImageNet class labels from a JSON file or URL."""
        try:
            # Try to load from local file first
            if os.path.exists("imagenet_classes.json"):
                with open("imagenet_classes.json") as f:
                    return json.load(f)
            
            # If not found, download from URL
            url = "https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt"
            response = requests.get(url, timeout=10)
            response.raise_for_status()
            
            labels = response.text.strip().split('\n')
            
            # Save for future use
            with open("imagenet_classes.json", "w") as f:
                json.dump(labels, f)
            
            return labels
            
        except Exception as e:
            print(f"Warning: Could not load ImageNet labels: {e}")
            # Return a minimal set of labels including snail-related ones
            return [""] * 1000  # ImageNet has 1000 classes
    
    def preprocess_image(self, image_path: str) -> torch.Tensor:
        """
        Preprocess an image for model input.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Preprocessed image tensor
        """
        try:
            image = Image.open(image_path).convert('RGB')
            image_tensor = self.transform(image).unsqueeze(0)
            return image_tensor.to(self.device)
        except Exception as e:
            raise ValueError(f"Error processing image {image_path}: {e}")
    
    def predict(self, image_path: str) -> Tuple[bool, float, str]:
        """
        Predict if an image contains a snail.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Tuple of (is_snail, confidence, top_prediction)
        """
        # Preprocess image
        image_tensor = self.preprocess_image(image_path)
        
        # Make prediction
        with torch.no_grad():
            outputs = self.model(image_tensor)
            probabilities = F.softmax(outputs[0], dim=0)
            
        # Get top predictions
        top5_prob, top5_idx = torch.topk(probabilities, 5)
        
        # Check if any of the top predictions are snail-related
        is_snail = False
        snail_confidence = 0.0
        snail_class = ""
        
        for i, idx in enumerate(top5_idx):
            class_idx = idx.item()
            confidence = top5_prob[i].item()
            
            if class_idx in self.snail_classes:
                is_snail = True
                snail_confidence = max(snail_confidence, confidence)
                snail_class = self.snail_classes[class_idx]
        
        # Get the top prediction for context
        top_idx = top5_idx[0].item()
        top_confidence = top5_prob[0].item()
        
        if len(self.class_labels) > top_idx:
            top_prediction = self.class_labels[top_idx]
        else:
            top_prediction = f"Class {top_idx}"
        
        if is_snail:
            return True, snail_confidence, snail_class
        else:
            return False, top_confidence, top_prediction
    
    def analyze_image(self, image_path: str) -> None:
        """
        Analyze an image and print the results.
        
        Args:
            image_path: Path to the image file
        """
        if not os.path.exists(image_path):
            print(f"Error: Image file '{image_path}' not found.")
            return
        
        try:
            print(f"Analyzing image: {image_path}")
            is_snail, confidence, prediction = self.predict(image_path)
            
            if is_snail:
                print(f"🐌 SNAIL DETECTED!")
                print(f"   Type: {prediction}")
                print(f"   Confidence: {confidence:.2%}")
            else:
                print("❌ No snail detected.")
                print(f"   Top prediction: {prediction}")
                print(f"   Confidence: {confidence:.2%}")
                
        except Exception as e:
            print(f"Error analyzing image: {e}")

def main():
    """Main function to run the snail detector."""
    parser = argparse.ArgumentParser(description="Detect snails in images")
    parser.add_argument("image", help="Path to the image file to analyze")
    parser.add_argument("--verbose", "-v", action="store_true", 
                       help="Show verbose output")
    
    args = parser.parse_args()
    
    # Initialize detector
    print("Initializing snail detector...")
    detector = SnailDetector()
    
    # Analyze the image
    detector.analyze_image(args.image)

if __name__ == "__main__":
    main()