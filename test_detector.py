#!/usr/bin/env python3
"""
Test script for the snail detector
Creates a simple test image and verifies the detector works
"""

import os
import sys
from PIL import Image, ImageDraw, ImageFont
import numpy as np

def create_test_image():
    """Create a simple test image with text."""
    # Create a simple image
    width, height = 400, 300
    image = Image.new('RGB', (width, height), color='lightblue')
    draw = ImageDraw.Draw(image)
    
    # Add some text
    try:
        # Try to use a default font
        font = ImageFont.load_default()
    except:
        font = None
    
    text = "Test Image\n(Not a snail)"
    draw.text((width//2 - 50, height//2 - 20), text, fill='black', font=font)
    
    # Add some simple shapes
    draw.rectangle([50, 50, 150, 100], outline='red', width=2)
    draw.ellipse([200, 150, 300, 200], outline='green', width=2)
    
    # Save the test image
    test_image_path = "test_image.jpg"
    image.save(test_image_path)
    return test_image_path

def test_detector():
    """Test the snail detector with a simple image."""
    print("Creating test image...")
    test_image_path = create_test_image()
    
    print("Testing snail detector...")
    try:
        from snail_detector import SnailDetector
        detector = SnailDetector()
        detector.analyze_image(test_image_path)
        print("\n✅ Test completed successfully!")
        
        # Clean up
        if os.path.exists(test_image_path):
            os.remove(test_image_path)
            print("Test image cleaned up.")
            
    except Exception as e:
        print(f"❌ Test failed: {e}")
        return False
    
    return True

if __name__ == "__main__":
    success = test_detector()
    sys.exit(0 if success else 1)