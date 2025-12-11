"""
Test/Inference Script for Playing Cards Detection
Use this to test your trained model on new images
"""

from ultralytics import YOLO
import cv2
import os
from pathlib import Path

def test_model(model_path, image_path, save_results=True):
    """
    Test trained model on an image or folder of images
    
    Args:
        model_path: Path to trained model (e.g., 'playing_cards_detection/training_run/weights/best.pt')
        image_path: Path to image file or folder
        save_results: Whether to save prediction images
    """
    print("="*60)
    print("🎴 Testing Playing Cards Detection Model")
    print("="*60)
    
    # Load trained model
    print(f"\n📦 Loading model: {model_path}")
    model = YOLO(model_path)
    
    # Run inference
    print(f"🔍 Running inference on: {image_path}")
    results = model.predict(
        source=image_path,
        save=save_results,  # Save images with predictions
        conf=0.25,  # Confidence threshold (adjust as needed)
        iou=0.45,   # IoU threshold for NMS
        show_labels=True,
        show_conf=True,
    )
    
    print("\n" + "="*60)
    print("✅ Inference Complete!")
    print("="*60)
    
    # Print results
    for i, result in enumerate(results):
        print(f"\n📷 Image {i+1}:")
        print(f"   Path: {result.path}")
        print(f"   Detections: {len(result.boxes)}")
        
        # Print each detection
        for j, box in enumerate(result.boxes):
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])
            class_name = result.names[class_id]
            print(f"   Detection {j+1}: {class_name} (confidence: {confidence:.2f})")
    
    if save_results:
        print(f"\n💾 Prediction images saved to: runs/detect/predict/")
    
    return results

def test_checkpoint_comparison(checkpoint_list, test_image):
    """
    Compare multiple checkpoints on the same image
    Useful for showing progress in your report
    
    Args:
        checkpoint_list: List of checkpoint paths
        test_image: Path to test image
    """
    print("\n" + "="*60)
    print("📊 CHECKPOINT COMPARISON")
    print("="*60)
    
    comparison_results = []
    
    for ckpt_path in checkpoint_list:
        print(f"\n🔍 Testing: {ckpt_path}")
        model = YOLO(ckpt_path)
        
        results = model.predict(
            source=test_image,
            save=True,
            conf=0.25,
            verbose=False  # Less output
        )
        
        num_detections = len(results[0].boxes)
        avg_confidence = sum([float(box.conf[0]) for box in results[0].boxes]) / num_detections if num_detections > 0 else 0
        
        comparison_results.append({
            'checkpoint': os.path.basename(ckpt_path),
            'detections': num_detections,
            'avg_confidence': avg_confidence
        })
        
        print(f"   Detections: {num_detections}")
        print(f"   Avg Confidence: {avg_confidence:.3f}")
    
    print("\n" + "="*60)
    print("COMPARISON SUMMARY")
    print("="*60)
    for result in comparison_results:
        print(f"{result['checkpoint']:20s} | Detections: {result['detections']:2d} | Avg Conf: {result['avg_confidence']:.3f}")

def test_webcam(model_path):
    """
    Real-time detection using webcam (optional, for demo)
    Press 'q' to quit
    
    Args:
        model_path: Path to trained model
    """
    print("\n🎥 Starting webcam detection...")
    print("Press 'q' to quit")
    
    model = YOLO(model_path)
    cap = cv2.VideoCapture(0)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Run inference
        results = model(frame, verbose=False)
        
        # Draw results on frame
        annotated_frame = results[0].plot()
        
        # Display
        cv2.imshow('Playing Cards Detection', annotated_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    print("✅ Webcam detection stopped")

if __name__ == "__main__":
    # Configuration
    MODEL_PATH = 'playing_cards_detection/training_run/weights/best.pt'
    TEST_IMAGE = 'path/to/your/test/image.jpg'
    
    # Check if model exists
    if not os.path.exists(MODEL_PATH):
        print(f"❌ Model not found: {MODEL_PATH}")
        print("Please train the model first using train_cards_yolo.py")
        print("Or update MODEL_PATH to point to your trained model")
        exit()
    
    # Option 1: Test on single image or folder
    if os.path.exists(TEST_IMAGE):
        test_model(MODEL_PATH, TEST_IMAGE)
    else:
        print(f"⚠️ Test image not found: {TEST_IMAGE}")
        print("Please update TEST_IMAGE with a valid path")
    
    # Option 2: Compare multiple checkpoints (for progress report)
    # Uncomment to use:
    # checkpoint_list = [
    #     'playing_cards_detection/training_run/weights/epoch5.pt',
    #     'playing_cards_detection/training_run/weights/epoch20.pt',
    #     'playing_cards_detection/training_run/weights/best.pt',
    # ]
    # test_checkpoint_comparison(checkpoint_list, TEST_IMAGE)
    
    # Option 3: Webcam demo (uncomment to use)
    # test_webcam(MODEL_PATH)
