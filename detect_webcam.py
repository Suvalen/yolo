"""
Webcam Real-time Card Detection
Detect playing cards in real-time using your webcam
"""

from ultralytics import YOLO
import cv2
import time
from collections import deque

# Configuration
MODEL_PATH = 'playing_cards_detection/training_run3/weights/best.pt'
CONFIDENCE = 0.3
CAMERA_ID = 0  # 0 for default webcam, 1 for external camera
SHOW_FPS = True
RECORD_VIDEO = False  # Set True to record output
OUTPUT_VIDEO = 'webcam_detection.mp4'

class WebcamDetector:
    def __init__(self, model_path, conf=0.3, camera_id=0):
        """
        Initialize webcam detector
        
        Args:
            model_path: Path to trained model
            conf: Confidence threshold
            camera_id: Camera index
        """
        print("="*60)
        print("🎥 Webcam Card Detection")
        print("="*60)
        
        # Load model
        print(f"📦 Loading model: {model_path}")
        self.model = YOLO(model_path)
        self.conf = conf
        
        # Open webcam
        print(f"📹 Opening camera {camera_id}...")
        self.cap = cv2.VideoCapture(camera_id)
        
        if not self.cap.isOpened():
            raise Exception("❌ Could not open webcam!")
        
        # Get webcam properties
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = int(self.cap.get(cv2.CAP_PROP_FPS))
        
        print(f"✅ Camera opened: {self.width}x{self.height} @ {self.fps}fps")
        print(f"Confidence threshold: {self.conf}")
        print("\nControls:")
        print("  'q' - Quit")
        print("  's' - Save screenshot")
        print("  'r' - Toggle recording")
        print("  '+' - Increase confidence")
        print("  '-' - Decrease confidence")
        print("="*60)
        
        # FPS tracking
        self.fps_queue = deque(maxlen=30)
        
        # Video writer
        self.recording = False
        self.video_writer = None
    
    def start(self, show_fps=True, record=False):
        """
        Start real-time detection
        
        Args:
            show_fps: Display FPS counter
            record: Record output video
        """
        frame_count = 0
        screenshot_count = 0
        
        if record:
            self.start_recording()
        
        while True:
            start_time = time.time()
            
            # Read frame
            ret, frame = self.cap.read()
            if not ret:
                print("❌ Failed to read frame")
                break
            
            # Run detection
            results = self.model(frame, conf=self.conf, verbose=False)
            
            # Get annotated frame
            annotated_frame = results[0].plot()
            
            # Calculate FPS
            fps = 1 / (time.time() - start_time)
            self.fps_queue.append(fps)
            avg_fps = sum(self.fps_queue) / len(self.fps_queue)
            
            # Get detection count
            num_detections = len(results[0].boxes)
            
            # Add overlays
            if show_fps:
                cv2.putText(annotated_frame, f'FPS: {avg_fps:.1f}', (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            cv2.putText(annotated_frame, f'Cards: {num_detections}', (10, 70),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            cv2.putText(annotated_frame, f'Conf: {self.conf:.2f}', (10, 110),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Recording indicator
            if self.recording:
                cv2.circle(annotated_frame, (self.width - 30, 30), 10, (0, 0, 255), -1)
                cv2.putText(annotated_frame, 'REC', (self.width - 80, 40),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            
            # Display
            cv2.imshow('Playing Cards Detection - Webcam', annotated_frame)
            
            # Write to video if recording
            if self.recording and self.video_writer is not None:
                self.video_writer.write(annotated_frame)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                print("\n👋 Quitting...")
                break
            
            elif key == ord('s'):
                # Save screenshot
                screenshot_count += 1
                filename = f'screenshot_{screenshot_count}.jpg'
                cv2.imwrite(filename, annotated_frame)
                print(f"📸 Screenshot saved: {filename}")
            
            elif key == ord('r'):
                # Toggle recording
                if self.recording:
                    self.stop_recording()
                else:
                    self.start_recording()
            
            elif key == ord('+') or key == ord('='):
                # Increase confidence
                self.conf = min(1.0, self.conf + 0.05)
                print(f"Confidence: {self.conf:.2f}")
            
            elif key == ord('-') or key == ord('_'):
                # Decrease confidence
                self.conf = max(0.0, self.conf - 0.05)
                print(f"Confidence: {self.conf:.2f}")
            
            frame_count += 1
        
        # Cleanup
        self.cleanup()
        
        print(f"\n✅ Processed {frame_count} frames")
        print(f"Average FPS: {sum(self.fps_queue)/len(self.fps_queue):.2f}")
    
    def start_recording(self):
        """Start recording video"""
        if not self.recording:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            self.video_writer = cv2.VideoWriter(
                OUTPUT_VIDEO, fourcc, 20.0, (self.width, self.height)
            )
            self.recording = True
            print(f"🔴 Recording started: {OUTPUT_VIDEO}")
    
    def stop_recording(self):
        """Stop recording video"""
        if self.recording:
            self.recording = False
            if self.video_writer is not None:
                self.video_writer.release()
                self.video_writer = None
            print(f"⏹️ Recording stopped: {OUTPUT_VIDEO}")
    
    def cleanup(self):
        """Release resources"""
        if self.recording:
            self.stop_recording()
        
        self.cap.release()
        cv2.destroyAllWindows()
        print("✅ Cleanup complete")

def simple_webcam_detection(model_path, conf=0.3):
    """
    Simple webcam detection without extra features
    
    Args:
        model_path: Path to trained model
        conf: Confidence threshold
    """
    print("🎥 Starting simple webcam detection...")
    print("Press 'q' to quit")
    
    model = YOLO(model_path)
    cap = cv2.VideoCapture(0)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Detect
        results = model(frame, conf=conf, verbose=False)
        
        # Display
        annotated_frame = results[0].plot()
        cv2.imshow('Card Detection', annotated_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    print("✅ Done")

if __name__ == "__main__":
    try:
        # Use full-featured detector
        detector = WebcamDetector(
            model_path=MODEL_PATH,
            conf=CONFIDENCE,
            camera_id=CAMERA_ID
        )
        
        detector.start(
            show_fps=SHOW_FPS,
            record=RECORD_VIDEO
        )
    
    except Exception as e:
        print(f"❌ Error: {e}")
        print("\nTrying simple mode...")
        
        # Fallback to simple mode
        simple_webcam_detection(MODEL_PATH, CONFIDENCE)
