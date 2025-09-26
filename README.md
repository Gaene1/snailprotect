# 🐌 Snail Protect - Snail Detection Program

A simple Python program that uses computer vision and machine learning to detect if a picture contains a snail. The program uses a pre-trained ResNet-50 model to classify images and identify snail-related creatures including snails, slugs, conches, and nautiluses.

## Features

- 🔍 Detects snails, slugs, conches, and nautiluses in images
- 🚀 Uses pre-trained ResNet-50 model for accurate classification
- 📱 Simple command-line interface
- 🎯 Provides confidence scores for predictions
- 💻 Works with CUDA GPU acceleration when available

## Installation

### Prerequisites

- Python 3.7 or higher
- pip package manager

### Setup

1. Clone or download this repository:
```bash
cd snailprotect
```

2. Create a virtual environment (recommended):
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

3. Install required packages:
```bash
pip install -r requirements.txt
```

## Usage

### Basic Usage

Run the snail detector on an image:

```bash
python snail_detector.py path/to/your/image.jpg
```

### Examples

```bash
# Analyze a single image
python snail_detector.py snail_photo.jpg

# Analyze with verbose output
python snail_detector.py --verbose garden_photo.png
```

### Expected Output

When a snail is detected:
```
Analyzing image: snail_photo.jpg
🐌 SNAIL DETECTED!
   Type: snail
   Confidence: 87.45%
```

When no snail is detected:
```
Analyzing image: cat_photo.jpg
❌ No snail detected.
   Top prediction: Egyptian cat
   Confidence: 92.31%
```

## How It Works

The program uses a pre-trained ResNet-50 convolutional neural network that was trained on the ImageNet dataset. Here's what happens:

1. **Image Preprocessing**: The input image is resized, center-cropped, and normalized to match the training data format
2. **Classification**: The ResNet model processes the image and outputs probabilities for 1000 different classes
3. **Snail Detection**: The program checks if any of the top predictions correspond to snail-related classes:
   - Class 71: Conch
   - Class 72: Nautilus
   - Class 73: Slug
   - Class 74: Snail
4. **Results**: Returns whether a snail was detected along with confidence scores

## Supported Image Formats

- JPEG (.jpg, .jpeg)
- PNG (.png)
- BMP (.bmp)
- TIFF (.tiff, .tif)
- GIF (.gif)

## Technical Details

### Model Information
- **Architecture**: ResNet-50
- **Training Dataset**: ImageNet (1.2M images, 1000 classes)
- **Input Size**: 224x224 pixels
- **Preprocessing**: Standard ImageNet normalization

### Performance
- **Accuracy**: High accuracy for clear, well-lit images of snails
- **Speed**: ~1-2 seconds per image on CPU, faster with GPU
- **Memory**: ~500MB for model loading

### Limitations
- Works best with clear, well-lit images
- May struggle with very small snails or heavily obscured subjects
- Limited to the animal classes present in ImageNet
- Requires internet connection on first run to download class labels

## Troubleshooting

### Common Issues

1. **"No module named 'torch'"**
   - Make sure you've activated your virtual environment
   - Install requirements: `pip install -r requirements.txt`

2. **"Image file not found"**
   - Check the file path is correct
   - Ensure the image file exists and is readable

3. **"Error processing image"**
   - Verify the image format is supported
   - Try with a different image to test if the issue is file-specific

4. **Slow performance**
   - The first run downloads the pre-trained model (~100MB)
   - Consider using a GPU-enabled version of PyTorch for faster inference

### Getting Help

If you encounter issues:
1. Check that all dependencies are installed correctly
2. Verify your Python version is 3.7+
3. Try with a simple test image first
4. Check the error messages for specific issues

## Development

### Project Structure
```
snailprotect/
├── snail_detector.py    # Main detection script
├── requirements.txt     # Python dependencies
├── README.md           # This file
└── .venv/              # Virtual environment (created during setup)
```

### Extending the Program

To add detection for other animals:
1. Find the ImageNet class indices for your target animals
2. Add them to the relevant class dictionary in `SnailDetector`
3. Update the detection logic accordingly

## License

This project is open source and available under the MIT License.

## Contributing

Contributions are welcome! Feel free to:
- Report bugs
- Suggest new features
- Submit pull requests
- Improve documentation

---

**Note**: This program is designed for educational and practical purposes. Detection accuracy may vary depending on image quality, lighting conditions, and the specific type of snail or gastropod in the image.