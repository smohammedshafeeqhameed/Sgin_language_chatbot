import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
import pyttsx3
import time

def test_camera():
    print("Testing camera...")
    try:
        cap = cv2.VideoCapture(0)
        if cap.isOpened():
            print("✓ Camera is accessible")
            ret, frame = cap.read()
            if ret:
                print("✓ Camera can capture frames")
            else:
                print("✗ Camera cannot capture frames")
            cap.release()
        else:
            print("✗ Camera is not accessible")
    except Exception as e:
        print(f"✗ Camera error: {e}")

def test_model():
    print("Testing model...")
    try:
        model = tf.keras.models.load_model("modelAdditionalLayers5block.keras")
        print("✓ Model loaded successfully")
        
        # Test prediction with dummy data
        dummy_input = np.random.random((1, 128, 128, 1))
        prediction = model.predict(dummy_input, verbose=0)
        print("✓ Model can make predictions")
    except Exception as e:
        print(f"✗ Model error: {e}")

def test_tts():
    print("Testing text-to-speech...")
    try:
        engine = pyttsx3.init()
        print("✓ TTS engine initialized")
        
        # Test speech
        engine.say("Test")
        engine.runAndWait()
        print("✓ TTS can speak")
    except Exception as e:
        print(f"✗ TTS error: {e}")

def test_mediapipe():
    print("Testing MediaPipe...")
    try:
        mp_hands = mp.solutions.hands
        hands = mp_hands.Hands(static_image_mode=False,
                               max_num_hands=1,
                               min_detection_confidence=0.5,
                               min_tracking_confidence=0.5)
        print("✓ MediaPipe hands initialized")
    except Exception as e:
        print(f"✗ MediaPipe error: {e}")

if __name__ == "__main__":
    print("=== Component Test ===")
    test_camera()
    test_model()
    test_tts()
    test_mediapipe()
    print("=== Test Complete ===") 