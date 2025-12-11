"""
Playing Cards Detection with YOLO - Training Script with Checkpoints
This script trains a YOLO model on playing cards dataset with proper checkpoint saving
"""

from ultralytics import YOLO
import os
from datetime import datetime

# Configuration
CONFIG = {
    'model': 'yolov8n.pt',  # Options: yolov8n.pt (nano), yolov8s.pt (small), yolov8m.pt (medium)
    'data_yaml': 'data.yaml',  # Path to your dataset yaml file
    'epochs': 20,  # Number of training epochs
    'imgsz': 640,  # Image size
    'batch': 16,  # Batch size (adjust based on your GPU memory)
    'project': 'playing_cards_detection',  # Project name
    'name': 'training_run',  # Experiment name
    'save_period': 3,  # Save checkpoint every N epochs
}

def train_model():
    """
    Train YOLO model with checkpoint saving
    """
    print("="*60)
    print("🎴 Playing Cards Detection - YOLO Training")
    print("="*60)
    print(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Model: {CONFIG['model']}")
    print(f"Epochs: {CONFIG['epochs']}")
    print(f"Image Size: {CONFIG['imgsz']}")
    print(f"Batch Size: {CONFIG['batch']}")
    print(f"Checkpoint Save Period: Every {CONFIG['save_period']} epochs")
    print("="*60)
    
    # Load pretrained YOLO model
    model = YOLO(CONFIG['model'])
    
    # Train the model
    results = model.train(
        data=CONFIG['data_yaml'],
        epochs=CONFIG['epochs'],
        imgsz=CONFIG['imgsz'],
        batch=CONFIG['batch'],
        project=CONFIG['project'],
        name=CONFIG['name'],
        save=True,  # Save checkpoints
        save_period=CONFIG['save_period'],  # Save every N epochs
        plots=True,  # Generate plots
        verbose=True,  # Verbose output
        device=0,  # Use GPU 0, or 'cpu' for CPU training
    )
    
    print("\n" + "="*60)
    print("✅ Training Complete!")
    print("="*60)
    print(f"End Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"\nResults saved to: {CONFIG['project']}/{CONFIG['name']}/")
    print("\nCheckpoint files:")
    print(f"  - Best model: weights/best.pt")
    print(f"  - Last model: weights/last.pt")
    print(f"  - Periodic checkpoints: weights/epoch*.pt")
    print(f"\nMetrics and plots saved in the same directory")
    
    return results

def evaluate_checkpoints():
    """
    Optional: Evaluate saved checkpoints
    """
    checkpoint_dir = f"{CONFIG['project']}/{CONFIG['name']}/weights"
    
    if not os.path.exists(checkpoint_dir):
        print("No checkpoints found yet!")
        return
    
    print("\n" + "="*60)
    print("📊 Evaluating Checkpoints")
    print("="*60)
    
    # List all checkpoint files
    checkpoints = [f for f in os.listdir(checkpoint_dir) if f.endswith('.pt')]
    print(f"\nFound {len(checkpoints)} checkpoint(s):")
    for ckpt in sorted(checkpoints):
        print(f"  - {ckpt}")

if __name__ == "__main__":
    # Train the model
    results = train_model()
    
    # Optional: Evaluate checkpoints
    evaluate_checkpoints()
