# 🎴 Playing Cards Detection with YOLO - Training Guide

Complete guide for training a YOLO model to detect playing cards with checkpoint saving for progress reporting.

## 📋 Table of Contents
- [Setup](#setup)
- [Dataset Preparation](#dataset-preparation)
- [Training](#training)
- [Checkpoint Analysis](#checkpoint-analysis)
- [Progress Report Tips](#progress-report-tips)

---

## 🛠️ Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Verify Installation

```bash
python -c "from ultralytics import YOLO; print('✅ YOLO installed successfully')"
```

---

## 📦 Dataset Preparation

### Option 1: Download from Roboflow (RECOMMENDED)

1. Go to [Roboflow Universe](https://universe.roboflow.com/)
2. Search for "playing cards detection" or "cards object detection"
3. Download in **YOLOv8 format**
4. Extract the downloaded zip file

### Option 2: Download from Kaggle

1. Go to [Kaggle Datasets](https://www.kaggle.com/datasets)
2. Search for "playing cards object detection"
3. Download and extract

### Dataset Structure

Your dataset should look like this:

```
dataset/
├── data.yaml           # Dataset configuration file
├── images/
│   ├── train/         # Training images
│   ├── val/           # Validation images
│   └── test/          # Test images (optional)
└── labels/
    ├── train/         # Training labels (.txt files)
    ├── val/           # Validation labels
    └── test/          # Test labels (optional)
```

### Configure data.yaml

1. Open `data.yaml`
2. Update the `path` to your dataset directory
3. Choose your class configuration:
   - **52 classes** (all cards) - Slower but most detailed
   - **13 classes** (just values: A, 2, 3, ... K) - **RECOMMENDED**
   - **4 classes** (just suits) - Fastest

---

## 🚀 Training

### Step 1: Configure Training Parameters

Open `train_cards_yolo.py` and adjust the CONFIG section:

```python
CONFIG = {
    'model': 'yolov8n.pt',        # Model size (n=nano, s=small, m=medium)
    'data_yaml': 'data.yaml',      # Path to your data.yaml
    'epochs': 50,                  # Number of epochs (50-100 recommended)
    'imgsz': 640,                  # Image size
    'batch': 16,                   # Batch size (reduce if out of memory)
    'save_period': 5,              # Save checkpoint every 5 epochs
}
```

**Hardware Recommendations:**
- CPU only: Use `yolov8n.pt`, batch=8, epochs=30
- GPU (4GB): Use `yolov8s.pt`, batch=16, epochs=50
- GPU (8GB+): Use `yolov8m.pt`, batch=32, epochs=100

### Step 2: Start Training

```bash
python train_cards_yolo.py
```

### What Happens During Training:

1. **Downloads pretrained weights** (first time only)
2. **Starts training** with progress displayed
3. **Saves checkpoints** every 5 epochs (or your configured period)
4. **Generates plots** showing training metrics
5. **Saves best model** based on mAP score

### Output Structure:

```
playing_cards_detection/
└── training_run/
    ├── weights/
    │   ├── best.pt          # Best model (highest mAP)
    │   ├── last.pt          # Last epoch model
    │   ├── epoch5.pt        # Checkpoint at epoch 5
    │   ├── epoch10.pt       # Checkpoint at epoch 10
    │   └── ...
    ├── results.csv          # Training metrics
    ├── results.png          # Auto-generated plots
    ├── confusion_matrix.png
    ├── F1_curve.png
    ├── PR_curve.png
    └── ...
```

---

## 📊 Checkpoint Analysis

### Generate Progress Report

After training completes, run:

```bash
python analyze_checkpoints.py
```

**This generates:**
1. `training_progress.png` - Graphs showing metrics over time
2. `checkpoint_comparison.csv` - Table comparing all checkpoints
3. Console report with key metrics

### Key Metrics to Report:

**1. Loss Metrics:**
- Box Loss: How well the model predicts bounding boxes
- Class Loss: How well the model predicts card classes
- Lower is better ✅

**2. Performance Metrics:**
- **mAP@0.5**: Mean Average Precision at 50% IoU threshold
- **mAP@0.5:0.95**: mAP averaged over multiple IoU thresholds (stricter)
- **Precision**: How many predictions are correct
- **Recall**: How many actual cards are detected
- Higher is better ✅

**3. Checkpoint Comparison:**
- Compare metrics between epoch 5, 10, 20, 30, 50
- Show improvement trajectory

---

## 📝 Progress Report Tips

### What to Include:

#### 1. Introduction
- Theme choice: Playing Cards Detection
- Objective: Train YOLO to detect and classify playing cards
- Dataset info: Number of images, classes, train/val split

#### 2. Methodology
- YOLO version used (YOLOv8)
- Model size (nano/small/medium)
- Training parameters (epochs, batch size, image size)
- Hardware used

#### 3. Training Progress (KEY SECTION)

**Show checkpoints at:**
- **Epoch 5** (early training)
- **Epoch 20** (mid training)
- **Epoch 50** (final)

For each checkpoint, report:
- mAP@0.5 score
- Precision & Recall
- Loss values
- Sample predictions (if available)

**Example table:**

| Checkpoint | mAP@0.5 | Precision | Recall | Box Loss |
|-----------|---------|-----------|--------|----------|
| Epoch 5   | 0.45    | 0.52      | 0.48   | 0.85     |
| Epoch 20  | 0.78    | 0.82      | 0.76   | 0.42     |
| Epoch 50  | 0.92    | 0.94      | 0.91   | 0.18     |

#### 4. Visual Results
- Include `training_progress.png`
- Include confusion matrix
- Include sample detection images

#### 5. Analysis
- Discuss improvement trends
- Explain why metrics improved
- Discuss any plateaus or challenges
- Compare early vs late checkpoints

#### 6. Conclusion
- Final model performance
- Potential applications
- Future improvements

---

## 🎯 Quick Start Checklist

- [ ] Install dependencies (`pip install -r requirements.txt`)
- [ ] Download playing cards dataset
- [ ] Update `data.yaml` with correct paths
- [ ] Configure training parameters in `train_cards_yolo.py`
- [ ] Run training: `python train_cards_yolo.py`
- [ ] Wait for training to complete (~30-60 minutes)
- [ ] Analyze checkpoints: `python analyze_checkpoints.py`
- [ ] Compile results for progress report

---

## 🆘 Troubleshooting

### Out of Memory Error
- Reduce batch size (try 8 or 4)
- Use smaller model (yolov8n.pt)
- Reduce image size to 416

### Training Too Slow
- Use GPU if available
- Reduce number of epochs
- Use smaller dataset (fewer classes)

### Low Accuracy
- Train for more epochs (try 100)
- Use larger model (yolov8m.pt)
- Check dataset quality
- Ensure labels are correct

### No GPU Detected
In `train_cards_yolo.py`, change:
```python
device=0  # Change to device='cpu'
```

---

## 📚 Additional Resources

- [YOLOv8 Documentation](https://docs.ultralytics.com/)
- [Roboflow Universe](https://universe.roboflow.com/)
- [YOLO Training Tutorial](https://docs.ultralytics.com/modes/train/)

---

## 💡 Tips for Best Results

1. **Start small**: Use 13 classes (card values) instead of 52
2. **Monitor training**: Watch the terminal output for progress
3. **Use checkpoints**: Compare early vs late epochs
4. **Visualize results**: Use the generated plots in your report
5. **Test predictions**: Try the best.pt model on new card images

Good luck with your assignment! 🎓
