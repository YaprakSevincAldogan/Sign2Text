# Sign2Text

A real-time sign language recognition system built with computer vision and machine learning techniques.


## Overview

This project implements a sign language gesture recognition system that processes live webcam video to identify hand gestures. The system uses MediaPipe for hand landmark detection, extracts normalized coordinate features, and classifies gestures using a Random Forest machine learning model.

**Key Components:**
- Hand landmark detection using MediaPipe Hands
- Feature extraction with coordinate normalization
- Random Forest classification model
- Real-time video processing with OpenCV

## Features

- Real-time gesture recognition from webcam input
- Automated dataset collection with visual feedback
- Hand landmark extraction and normalization
- Machine learning model training pipeline
- Support for multiple gesture classes
- Live prediction visualization

## Quick Start

### Prerequisites

- Python 3.8+
- Webcam
- macOS / Linux / Windows

### Installation

1. Clone the repository:
```bash
git clone https://github.com/YaprakSevincAldogan/Sign2Text
cd Sign2Text
```

2. Create and activate virtual environment:
```bash
python3 -m venv venv
source venv/bin/activate  # macOS/Linux
# venv\Scripts\activate  # Windows
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Step 1: Collect Training Images

Capture raw images for each gesture class using your webcam:

```bash
python src/collect_imgs.py
```

**Instructions:**
- Press **Q** when ready to start collecting images for each class
- Default configuration: 100 images per class, 3 classes total
- Images are saved to `data/raw_images/` directory

![Collection Process](docs/collection.png)
<!-- TODO: Add screenshot of collection window -->

### Step 2: Create Dataset

Process the collected images to extract hand landmark features:

```bash
python src/dataset_collector.py
```

This script performs the following operations:
- Detects hands in images using MediaPipe
- Extracts 21 landmark coordinates per hand
- Normalizes coordinates relative to hand position
- Saves processed features to `data/data.pickle`

### Step 3: Train Model

Train the Random Forest classifier on the processed dataset:

```bash
python src/train_model.py
```

The training process includes:
- 80/20 train-test split with stratification
- Model training using Random Forest algorithm
- Accuracy evaluation on test set
- Model serialization to `model/model.p`

### Step 4: Run Inference

Test the trained model with real-time webcam input:

```bash
python src/inference.py
```

**Controls:**
- Press **Q** to quit the application
- The predicted gesture class is displayed on screen

![Inference Demo](docs/inference.png)
<!-- TODO: Add screenshot of inference window with prediction -->

## Project Structure

```
Sign2Text/
├── data/
│   ├── raw_images/      # Raw webcam captures
│   │   ├── 0/           # Class 0 images
│   │   ├── 1/           # Class 1 images
│   │   └── 2/           # Class 2 images
│   └── data.pickle      # Processed hand landmarks
├── model/
│   └── model.p          # Trained ML model
├── src/
│   ├── collect_imgs.py       # Step 1: Capture images
│   ├── dataset_collector.py  # Step 2: Extract features
│   ├── train_model.py         # Step 3: Train model
│   └── inference.py           # Step 4: Real-time recognition
├── requirements.txt
└── README.md
```

## Configuration

You can customize the system by modifying the following parameters:

**collect_imgs.py & dataset_collector.py:**
```python
number_of_classes = 3   # Number of gesture classes
dataset_size = 100      # Samples per class
```

**inference.py:**
```python
labels_dict = {'0': 'A', '1': 'B', '2': 'C'}  # Map class indices to labels
```

## Technical Details

### Hand Landmark Detection
The system uses MediaPipe Hands, a pre-trained model that detects 21 hand landmarks in 3D space. For this project, only the x and y coordinates are used. Each landmark represents a specific point on the hand (fingertips, joints, wrist, etc.).

### Feature Extraction
Each hand gesture is represented by a 42-dimensional feature vector:
- 21 landmarks × 2 coordinates (x, y)
- Coordinates are normalized: `(x - min(x), y - min(y))`
- Normalization makes the model translation-invariant

### Classification Model
- **Algorithm**: Random Forest Classifier
- **Input**: 42-dimensional feature vector
- **Output**: Class prediction (0, 1, 2, ...)
- **Training**: 80/20 train-test split with stratification

## Performance

- Model accuracy: Approximately 95%+ on test set (depends on dataset quality)
- Real-time inference: ~30 FPS on standard webcam
- Latency: <50ms per frame on modern hardware

## Troubleshooting

**Webcam not detected:**
- Check camera permissions in System Settings > Privacy & Security
- Verify camera is not being used by another application
- Try changing the camera index in `cv2.VideoCapture(0)` to `cv2.VideoCapture(1)`

**MediaPipe import errors:**
```bash
pip install --upgrade mediapipe
```

**Model file not found:**
Ensure you have completed all steps in order (collect → create dataset → train → inference)

**Low accuracy:**
- Collect more samples per class (increase `dataset_size`)
- Ensure consistent lighting conditions during data collection
- Maintain consistent hand position and orientation
- Add more variation in hand positions during collection

## Future Improvements

- Expand gesture vocabulary to full alphabet
- Implement data augmentation techniques
- Experiment with deep learning models (CNN, LSTM)
- Add multi-hand gesture support
- Create web-based interface for easier deployment
- Add real-time sentence formation

## License

This project is licensed under the MIT License.

## Acknowledgments

- [MediaPipe](https://google.github.io/mediapipe/) - Hand tracking and landmark detection
- [OpenCV](https://opencv.org/) - Computer vision and video processing
- [scikit-learn](https://scikit-learn.org/) - Machine learning algorithms
