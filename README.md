# Emotion Recognition Project

**2nd Place Winner** in the PolyAI Challenge at CodeML 2025 Hackathon at Polytechnique, Montreal, QC

## What This Project Does

This project is a comprehensive emotion recognition system that can detect and classify human emotions from facial expressions in real-time. Using advanced deep learning techniques with DenseNet-121 architecture, the system analyzes facial images and accurately predicts one of seven different emotions: angry, disgust, fear, happy, neutral, sad, and surprise.

The system includes multiple components:
- **Training Pipeline**: Complete notebooks for model development and iterative refinement
- **Batch Inference**: Automated prediction generation for large datasets
- **Real-Time Detection**: Live webcam emotion detection with audio feedback
- **Interactive Application**: User-friendly interface for emotion analysis

A comprehensive emotion recognition system using deep learning with a finetuned DenseNet-121. This project includes training notebooks, inference scripts, and a real-time webcam emotion detection application.

## Project Structure

```
├── final_notebook_1.ipynb          # Initial model training notebook
├── final_notebook_2.ipynb          # Fine-tuning and iterative training notebook
├── inference.py                     # Batch inference script for test images (genereates predictions for leaderboard)
├── app.py                          # Real-time webcam emotion detection app
├── retrain.py                      # Retraining script
├── requirements.txt                # Python dependencies
├── retrained_model_epoch_1_acc_75.67.pth  # Pre-trained model weights
├── predictions.csv                 # Generated predictions for test set
├── train/                          # Training dataset
│   ├── angry/                      # 3,995 angry emotion images
│   ├── disgust/                    # 436 disgust emotion images
│   ├── fear/                       # 4,097 fear emotion images
│   ├── happy/                      # 7,215 happy emotion images
│   ├── neutral/                    # 4,965 neutral emotion images
│   ├── sad/                        # 4,830 sad emotion images
│   └── surprise/                   # 3,171 surprise emotion images
├── test/                           # Test dataset (unlabeled images, id is the file name and emotion col should be the prediction)
│   └── [2,000+ test images]
└── sounds/                         # Audio files for emotion feedback (made at home for fun lol)
    ├── angry.mp3
    ├── disgust.mp3
    ├── fear.mp3
    ├── happy.mp3
    ├── neutral.mp3
    ├── sad.mp3
    └── surprise.mp3
```

## Overview

This project implements a 7-class emotion recognition system that can detect:
- **Angry** 
- **Disgust** 
- **Fear** 
- **Happy** 
- **Neutral** 
- **Sad** 
- **Surprise** 

The system achieves **~75% accuracy** on the training dataset through a two-stage training process.

## Notebooks Explained

### 1. `final_notebook_1.ipynb` - Initial Training

**Purpose**: Creates the base emotion recognition model using DenseNet-121 architecture.

**What it does**:
- Loads and preprocesses the training dataset
- Implements data augmentation (horizontal flip, rotation, brightness)
- Trains a DenseNet-121 model for 50 epochs with learning rate 0.001 (we do transfer learning)
- Saves the base model as `densenet121_emotion_model.pth`
- Provides visualization of training progress and results for understand the system

**Key Features**:
- Automatic train/test split (80/20)
- Data augmentation with 2x factor per original image
- Class weight balancing for imbalanced dataset
- Some training metrics and visualizations

### 2. `final_notebook_2.ipynb` - Fine-Tuning & Iterative Training

**Purpose**: Refines the base model through iterative fine-tuning to achieve optimal performance.

**What it does**:
- Loads the base model from `final_notebook_1.ipynb`
- Implements epoch-by-epoch refinement with customizable parameters
- Supports multiple retraining strategies (fine-tune, freeze backbone, full retrain)
- Automatically saves models with accuracy-based naming

**Recommended Workflow**:
1. **Epochs 1-60**: Learning rate 0.001, fine-tune strategy
2. **Epochs 61-80**: Learning rate 0.0005, fine-tune strategy  
3. **Epochs 81-100**: Learning rate 0.0003, fine-tune strategy
4. **Epochs 101+**: Learning rate 0.0001, 1 epoch at a time

## Dataset Structure

### `train/` Folder
Contains **labeled training images** organized by emotion.

### `test/` Folder
Contains **unlabeled test images** for final evaluation.

## Scripts Explained

### `inference.py` - Batch Prediction Script

**Purpose**: Generates predictions for all test images using the trained model.

**What it does**:
- Loads the trained model (`retrained_model_epoch_1_acc_75.67.pth`)
- Processes all images in the `test/` folder
- Applies the same preprocessing as training (resize, grayscale, normalize)
- Generates emotion predictions for each image
- Saves results to `predictions.csv` with format: `id,emotion`

**Usage**:
```bash
python inference.py
```

**Output**: `predictions.csv` file ready for leaderboard submission.

### `app.py` - Real-Time Emotion Detection

**Purpose**: Interactive webcam application for real-time emotion detection with audio feedback.

**What it does**:
- Captures video from webcam
- Detects faces using OpenCV Haar cascades
- Predicts emotions for detected faces
- Plays corresponding audio files for each emotion
- Provides interactive controls button with visual feedback

**Usage**:
```bash
python app.py
```

## Getting Started

### 1. Download Dataset

The dataset is too large for GitHub. Download it from:
**[Download Dataset Here](https://drive.google.com/file/d/1KaOIi6aIjXGiCo_0nmSeiVNFott7qFIF/view?usp=sharing)**

Extract the dataset and ensure the folder structure matches:
```
├── train/
│   ├── angry/
│   ├── disgust/
│   ├── fear/
│   ├── happy/
│   ├── neutral/
│   ├── sad/
│   └── surprise/
└── test/
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Training Process

**Step 1: Initial Training**
```bash
# Run final_notebook_1.ipynb
# This creates densenet121_emotion_model.pth
```

**Step 2: Fine-Tuning**
```bash
# Run final_notebook_2.ipynb multiple times with different configurations
# This creates retrained_model_epoch_X_acc_Y.YY.pth which you can use as base for next iteration
```

### 4. Generate Predictions
```bash
python inference.py
# Creates predictions.csv for leaderboard submission
```

### 5. Real-Time Detection
```bash
python app.py
# Opens webcam for live emotion detection
```

## Performance

- **Training Accuracy**: ~75% on training dataset
- **Model Architecture**: DenseNet-121 with custom classifier
- **Training Time**: ~4-5 hours total (multiple iterations)
- **Input Size**: 224x224 grayscale images (this is densenet image dimensions, the train data is 48x 48). 
- **Classes**: 7 emotions

## Audio Features

The `sounds/` folder contains audio files for each emotion:
- **angry.mp3**: Aggressive, intense sound
- **disgust.mp3**: Repulsive, unpleasant sound  
- **fear.mp3**: Tense, anxious sound
- **happy.mp3**: Upbeat, cheerful sound
- **neutral.mp3**: Calm, balanced sound
- **sad.mp3**: Melancholic, somber sound
- **surprise.mp3**: Sudden, unexpected sound


## Configuration

### Model Parameters
- **Architecture**: DenseNet-121
- **Input**: 224x224 grayscale images
- **Output**: 7 emotion classes
- **Optimizer**: Adam with cosine annealing scheduler
- **Loss**: CrossEntropyLoss with class weights

### Training Parameters
- **Batch Size**: 32
- **Learning Rate**: 0.001 → 0.0001 (gradual reduction)
- **Epochs**: 50 (initial) + iterative fine-tuning
- **Data Augmentation**: Horizontal flip, rotation, brightness
- **Class Weights**: Inverse frequency balancing

## Results

The final model (`retrained_model_epoch_1_acc_75.67.pth`) achieves:
- **75.67% accuracy** on training dataset
- **Used by `inference.py`**
