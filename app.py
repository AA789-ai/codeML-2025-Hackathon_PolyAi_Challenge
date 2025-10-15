# For webcame emotion detection

import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import os
import pygame
import threading
import time

MODEL_PATH = 'retrained_model_epoch_1_acc_75.67.pth'
EMOTION_CATEGORIES = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
EMOTION_COLORS = {
    'angry': '#e74c3c',
    'disgust': '#8e44ad', 
    'fear': '#34495e',
    'happy': '#f39c12',
    'neutral': '#95a5a6',
    'sad': '#3498db',
    'surprise': '#e67e22'
}
EMOTION_EMOJIS = {
    'angry': 'ANGRY',
    'disgust': 'DISGUST',
    'fear': 'FEAR',
    'happy': 'HAPPY',
    'neutral': 'NEUTRAL',
    'sad': 'SAD',
    'surprise': 'SURPRISE'
}

class SoundManager:
    def __init__(self):
        pygame.mixer.init()
        self.sound_files = self.load_sound_files()
    
    def load_sound_files(self):
        """Load sound files for each emotion"""
        sound_files = {}
        sound_dir = "sounds"  # Directory containing sound files
        
        # Create sounds directory if it doesn't exist
        if not os.path.exists(sound_dir):
            os.makedirs(sound_dir)
            print(f"Created '{sound_dir}' directory. Please add your sound files:")
            for emotion in EMOTION_CATEGORIES:
                print(f"  - {emotion}.wav or {emotion}.mp3")
        
        # Try to load sound files for each emotion
        for emotion in EMOTION_CATEGORIES:
            sound_path = None
            
            # Try different file extensions
            for ext in ['.wav', '.mp3', '.ogg']:
                potential_path = os.path.join(sound_dir, f"{emotion}{ext}")
                if os.path.exists(potential_path):
                    sound_path = potential_path
                    break
            
            if sound_path:
                try:
                    sound_files[emotion] = pygame.mixer.Sound(sound_path)
                    print(f"Loaded sound for {emotion}: {sound_path}")
                except Exception as e:
                    print(f"Failed to load sound for {emotion}: {e}")
                    sound_files[emotion] = None
            else:
                print(f"No sound file found for {emotion}")
                sound_files[emotion] = None
        
        return sound_files
        
    def play_emotion_sound(self, emotion):
        """Play sound for a specific emotion"""
        # Play sound file if available, otherwise fall back to generated tone
        if emotion in self.sound_files and self.sound_files[emotion] is not None:
            try:
                # Play the loaded sound file
                self.sound_files[emotion].play()
                print(f"Playing sound for {emotion}")
            except Exception as e:
                print(f"Error playing sound file for {emotion}: {e}")
                # Fall back to generated tone
                self.play_fallback_tone(emotion)
        else:
            # Fall back to generated tone
            self.play_fallback_tone(emotion)
    
    def play_fallback_tone(self, emotion):
        """Play a simple fallback tone when sound files are not available"""
        try:
            # Simple, gentle fallback tones
            frequencies = {
                'angry': 220,
                'disgust': 200,
                'fear': 350,
                'happy': 440,
                'neutral': 330,
                'sad': 250,
                'surprise': 500
            }
            
            freq = frequencies.get(emotion, 330)
            duration = 0.3
            
            # Generate simple tone
            sample_rate = 22050
            frames = int(duration * sample_rate)
            mono_arr = np.zeros(frames)
            
            for i in range(frames):
                envelope = np.exp(-i / frames * 2) * 0.2
                mono_arr[i] = np.sin(2 * np.pi * freq * i / sample_rate) * envelope
            
            # Convert to stereo
            stereo_arr = np.zeros((frames, 2))
            stereo_arr[:, 0] = mono_arr
            stereo_arr[:, 1] = mono_arr
            
            # Convert to 16-bit integers with low volume
            stereo_arr = (stereo_arr * 8191).astype(np.int16)
            
            # Play the sound
            sound = pygame.sndarray.make_sound(stereo_arr)
            sound.play()
            
        except Exception as e:
            print(f"Fallback sound error: {e}")
    

class EmotionDetector:
    def __init__(self):
        self.device = torch.device("cpu")
        print(f"Using device: {self.device}")
        self.model = self.load_model()
        self.transform = self.get_transforms()
        
    def load_model(self):
        model = models.densenet121(weights=None)
        model.classifier = nn.Linear(model.classifier.in_features, 7)
        
        state_dict = torch.load(MODEL_PATH, map_location=self.device)
        model.load_state_dict(state_dict)
        model = model.to(self.device)
        model.eval()
        return model
    
    def get_transforms(self):
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.Grayscale(num_output_channels=3),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def detect_emotion(self, face_image):
        try:
            image_tensor = self.transform(face_image).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                outputs = self.model(image_tensor)
                probabilities = torch.softmax(outputs, dim=1)
                predicted_class = torch.argmax(outputs, dim=1).item()
            
            emotion = EMOTION_CATEGORIES[predicted_class]
            confidence = probabilities[0][predicted_class].item()
            all_probabilities = probabilities[0].cpu().numpy()
            
            return emotion, confidence, all_probabilities
            
        except Exception as e:
            return None, 0, None

class FaceDetector:
    def __init__(self):
        # Use OpenCV's built-in Haar cascade with optimized parameters
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        
        # Alternative: Try to load a more accurate cascade
        try:
            # Try to use the more accurate frontal face cascade
            alt_cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_alt2.xml'
            if os.path.exists(alt_cascade_path):
                self.face_cascade = cv2.CascadeClassifier(alt_cascade_path)
                print("Using enhanced face detection cascade")
        except:
            print("Using default face detection cascade")
    
    def detect_faces(self, frame):
        """Detect faces using optimized Haar cascade parameters"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Enhanced parameters for better face detection
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,      # Small scale steps
            minNeighbors=5,       # Require multiple detections
            minSize=(30, 30),     # Minimum face size
            maxSize=(400, 400),   # Maximum face size
            flags=cv2.CASCADE_SCALE_IMAGE
        )
        
        # Additional validation to reduce false positives
        valid_faces = []
        for (x, y, w, h) in faces:
            # Check aspect ratio (faces should be roughly square)
            aspect_ratio = w / h
            area = w * h
            
            # Validate face characteristics
            if (0.6 <= aspect_ratio <= 1.6 and  # Reasonable aspect ratio
                area > 900 and                   # Minimum area
                area < 160000):                  # Maximum area
                
                # Additional check: ensure the region has reasonable face-like features
                face_roi = gray[y:y+h, x:x+w]
                if self.is_likely_face(face_roi):
                    valid_faces.append((x, y, w, h))
        
        return valid_faces
    
    def is_likely_face(self, face_roi):
        """Simple validation to check if ROI looks like a face"""
        if face_roi.size == 0:
            return False
            
        # Check for reasonable brightness distribution (faces have varied lighting)
        mean_brightness = np.mean(face_roi)
        std_brightness = np.std(face_roi)
        
        # Faces typically have moderate brightness and some variation
        return 50 < mean_brightness < 200 and std_brightness > 20

# Global face detector instance
face_detector = None

def detect_faces(frame):
    global face_detector
    if face_detector is None:
        face_detector = FaceDetector()
    return face_detector.detect_faces(frame)

def main():
    detector = EmotionDetector()
    sound_manager = SoundManager()
    cap = cv2.VideoCapture(0)
    
    # Set camera resolution to 720p
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return
    
    print("Starting emotion detection...")
    print("Controls:")
    print("  'q' - Quit")
    print("  Click the 'PLAY SOUND' button to play sound for detected emotion")
    print("  Number keys 1-7 - Play specific emotion sounds")
    
    current_emotion = None
    
    # Button properties
    button_x = 50
    button_y = 100
    button_width = 300
    button_height = 80
    
    def mouse_callback(event, x, y, flags, param):
        nonlocal current_emotion
        if event == cv2.EVENT_LBUTTONDOWN:
            # Check if click is within button area
            if (button_x <= x <= button_x + button_width and 
                button_y <= y <= button_y + button_height):
                if current_emotion:
                    sound_manager.play_emotion_sound(current_emotion)
                    print(f"Playing sound for {current_emotion}")
                else:
                    print("No emotion detected to play sound for")
    
    # Set mouse callback
    cv2.namedWindow('Emotion Detection')
    cv2.setMouseCallback('Emotion Detection', mouse_callback)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        faces = detect_faces(frame)
        
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
            
            face_roi = frame[y:y+h, x:x+w]
            face_pil = Image.fromarray(cv2.cvtColor(face_roi, cv2.COLOR_BGR2RGB))
            
            emotion, confidence, probabilities = detector.detect_emotion(face_pil)
            
            if emotion and confidence > 0.5:
                current_emotion = emotion
                
                # Display emotion with text label
                emotion_text = EMOTION_EMOJIS[emotion]
                label = f"{emotion_text}: {confidence:.2f}"
                color = tuple(int(EMOTION_COLORS[emotion][i:i+2], 16) for i in (1, 3, 5))
                color = (color[2], color[1], color[0])  # BGR format
                
                cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                
                # Also display emotion text below the face
                cv2.putText(frame, emotion_text, (x + w//2 - 50, y + h + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            else:
                # Display neutral when no emotion is confidently detected
                neutral_color = tuple(int(EMOTION_COLORS['neutral'][i:i+2], 16) for i in (1, 3, 5))
                neutral_color = (neutral_color[2], neutral_color[1], neutral_color[0])  # BGR format
                cv2.putText(frame, "NEUTRAL", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, neutral_color, 2)
                current_emotion = 'neutral'
        
        # Draw the play button
        button_color = (0, 255, 0) if current_emotion else (128, 128, 128)  # Green if emotion detected, gray otherwise
        cv2.rectangle(frame, (button_x, button_y), (button_x + button_width, button_y + button_height), button_color, -1)
        cv2.rectangle(frame, (button_x, button_y), (button_x + button_width, button_y + button_height), (255, 255, 255), 2)
        
        # Add button text to click on it to play sound
        text = "PLAY SOUND (Click here)" if current_emotion else "NO EMOTION"
        text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
        text_x = button_x + (button_width - text_size[0]) // 2
        text_y = button_y + (button_height + text_size[1]) // 2
        cv2.putText(frame, text, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Display current emotion at the top
        cv2.putText(frame, f"Current emotion: {current_emotion or 'None'}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        cv2.imshow('Emotion Detection', frame)
        
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            break
        elif key == ord('1'):
            sound_manager.play_emotion_sound('angry')
        elif key == ord('2'):
            sound_manager.play_emotion_sound('disgust')
        elif key == ord('3'):
            sound_manager.play_emotion_sound('fear')
        elif key == ord('4'):
            sound_manager.play_emotion_sound('happy')
        elif key == ord('5'):
            sound_manager.play_emotion_sound('neutral')
        elif key == ord('6'):
            sound_manager.play_emotion_sound('sad')
        elif key == ord('7'):
            sound_manager.play_emotion_sound('surprise')
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
