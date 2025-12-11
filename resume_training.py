"""
Resume YOLO Training from Checkpoint
Use this script to continue training from a saved checkpoint
"""

from ultralytics import YOLO
from datetime import datetime
import os

# Configuration
RESUME_CONFIG = {
    # Path to checkpoint to resume from
    'checkpoint': 'playing_cards_detection/training_run3/weights/last.pt',
    
    # Training parameters (optional - will use saved values if not specified)
    'additional_epochs': 14,  # How many MORE epochs to train
    'data_yaml': 'data.yaml',  # Your dataset config
    'batch': 16,  # Batch size
    'device': 0,  # 'cpu' or 0 for GPU
    
    # Project settings
    'project': 'playing_cards_detection',
    'name': 'resumed_training',  # Different name to separate from original
}

def resume_training():
    """
    Resume training from a checkpoint
    """
    print("="*60)
    print("🔄 Resuming YOLO Training from Checkpoint")
    print("="*60)
    print(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Checkpoint: {RESUME_CONFIG['checkpoint']}")
    
    # Check if checkpoint exists
    if not os.path.exists(RESUME_CONFIG['checkpoint']):
        print(f"\n❌ ERROR: Checkpoint not found!")
        print(f"   Looking for: {RESUME_CONFIG['checkpoint']}")
        print("\nAvailable checkpoints:")
        
        weights_dir = 'playing_cards_detection/training_run/weights'
        if os.path.exists(weights_dir):
            for f in os.listdir(weights_dir):
                if f.endswith('.pt'):
                    print(f"   - {weights_dir}/{f}")
        else:
            print("   No checkpoints found. Please train first.")
        return
    
    print(f"Additional Epochs: {RESUME_CONFIG['additional_epochs']}")
    print("="*60)
    
    # Load checkpoint
    print("\n📦 Loading checkpoint...")
    model = YOLO(RESUME_CONFIG['checkpoint'])
    
    # Get the last epoch number from the checkpoint
    # This is stored in the model's training info
    try:
        last_epoch = model.ckpt.get('epoch', 0) if hasattr(model, 'ckpt') else 0
        print(f"✅ Loaded checkpoint from epoch {last_epoch}")
        target_epochs = last_epoch + RESUME_CONFIG['additional_epochs']
        print(f"📈 Will train from epoch {last_epoch + 1} to {target_epochs}")
    except:
        print("⚠️ Could not determine last epoch, will use config value")
        target_epochs = RESUME_CONFIG['additional_epochs']
    
    print("\n🚀 Resuming training...\n")
    
    # Resume training
    results = model.train(
        data=RESUME_CONFIG['data_yaml'],
        epochs=target_epochs,  # Total epochs (not additional!)
        batch=RESUME_CONFIG['batch'],
        project=RESUME_CONFIG['project'],
        name=RESUME_CONFIG['name'],
        save=True,
        save_period=5,
        plots=True,
        verbose=True,
        device=RESUME_CONFIG['device'],
        resume=True  # This is key for resuming
    )
    
    print("\n" + "="*60)
    print("✅ Training Complete!")
    print("="*60)
    print(f"End Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"\nResults saved to: {RESUME_CONFIG['project']}/{RESUME_CONFIG['name']}/")
    
    return results

def quick_resume():
    """
    Quick resume using YOLO's built-in resume feature
    This automatically resumes from the last training run
    """
    print("="*60)
    print("🔄 Quick Resume - Automatic Detection")
    print("="*60)
    
    try:
        # This automatically finds and resumes from last training
        model = YOLO(RESUME_CONFIG['checkpoint'])
        results = model.train(resume=True)
        
        print("\n✅ Training resumed and completed!")
        return results
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("Please use the manual resume function instead")
        return None

if __name__ == "__main__":
    # Choose method:
    
    # Method 1: Detailed resume with custom settings (RECOMMENDED)
    print("Choose resume method:")
    print("1. Resume with custom settings (recommended)")
    print("2. Quick auto-resume")
    
    choice = input("\nEnter choice (1 or 2): ").strip()
    
    if choice == "1":
        resume_training()
    elif choice == "2":
        quick_resume()
    else:
        print("Invalid choice. Running detailed resume...")
        resume_training()
