import subprocess
import platform
import threading
import time

def test_windows_tts():
    """Test Windows TTS functionality"""
    try:
        print("Testing Windows TTS...")
        text = "Hello, this is a test of the speech system."
        
        # Test PowerShell TTS
        result = subprocess.run([
            'powershell', 
            '-Command', 
            f'Add-Type -AssemblyName System.Speech; (New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak("{text}")'
        ], capture_output=True, timeout=10)
        
        print(f"PowerShell TTS result: {result.returncode}")
        if result.returncode == 0:
            print("✓ Windows TTS working")
        else:
            print("✗ Windows TTS failed")
            
    except Exception as e:
        print(f"Error testing Windows TTS: {e}")

def test_simple_tts():
    """Test simple TTS with threading"""
    try:
        print("Testing simple TTS with threading...")
        
        def speak_in_thread():
            try:
                result = subprocess.run([
                    'powershell', 
                    '-Command', 
                    'Add-Type -AssemblyName System.Speech; (New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak("Test message from thread")'
                ], capture_output=True, timeout=10)
                print(f"Thread TTS result: {result.returncode}")
            except Exception as e:
                print(f"Error in thread TTS: {e}")
        
        # Start speech in thread
        speech_thread = threading.Thread(target=speak_in_thread, daemon=True)
        speech_thread.start()
        print("Speech thread started")
        
        # Wait a bit
        time.sleep(2)
        print("Test completed")
        
    except Exception as e:
        print(f"Error in simple TTS test: {e}")

if __name__ == "__main__":
    print("=== TTS Test ===")
    print(f"Platform: {platform.system()}")
    test_windows_tts()
    test_simple_tts()
    print("=== Test Complete ===") 