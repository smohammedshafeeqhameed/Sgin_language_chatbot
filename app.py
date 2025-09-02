import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
import time
import threading
import queue
import pyttsx3
from groq import Groq
from kivy.app import App
from kivy.lang import Builder
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.image import Image
from kivy.uix.label import Label
from kivy.uix.button import Button
from kivy.uix.textinput import TextInput
from kivy.uix.scrollview import ScrollView
from kivy.graphics import Color, RoundedRectangle, Rectangle, Ellipse, Line
from kivy.clock import Clock
from kivy.core.window import Window
from kivy.properties import StringProperty, ListProperty, BooleanProperty, NumericProperty
from kivy.metrics import dp
from kivy.graphics.texture import Texture

# Initialize Groq client
client = Groq(api_key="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")

# Load your trained model
model = tf.keras.models.load_model("modelAdditionalLayers5block.keras")

# Initialize MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False,
                       max_num_hands=1,
                       min_detection_confidence=0.5,
                       min_tracking_confidence=0.5)

mp_drawing = mp.solutions.drawing_utils
labels = [chr(i) for i in range(ord('A'), ord('Z') + 1)]  # ['A', 'B', ..., 'Z']


def draw_hand_landmarks_on_black(hand_landmarks, image_size=128):
    landmarks = np.array([[lm.x, lm.y] for lm in hand_landmarks.landmark])

    x_vals = landmarks[:, 0]
    y_vals = landmarks[:, 1]
    min_x, max_x = np.min(x_vals), np.max(x_vals)
    min_y, max_y = np.min(y_vals), np.max(y_vals)

    width = max_x - min_x
    height = max_y - min_y
    scale = 0.8 * image_size / max(width, height)

    landmarks[:, 0] = (landmarks[:, 0] - min_x) * scale
    landmarks[:, 1] = (landmarks[:, 1] - min_y) * scale

    offset_x = (image_size - width * scale) / 2
    offset_y = (image_size - height * scale) / 2
    landmarks[:, 0] += offset_x
    landmarks[:, 1] += offset_y

    black_img = np.zeros((image_size, image_size, 3), dtype=np.uint8)
    landmark_points = landmarks.astype(np.int32)

    for connection in mp_hands.HAND_CONNECTIONS:
        start = tuple(landmark_points[connection[0]])
        end = tuple(landmark_points[connection[1]])
        cv2.line(black_img, start, end, (0, 255, 0), 1)

    for point in landmark_points:
        cv2.circle(black_img, tuple(point), 1, (0, 255, 0), -1)

    return black_img


def generate_chat_response(prompt, response_queue):
    try:
        chat_completion = client.chat.completions.create(
            messages=[{"role":"system", "content":"""You are an ASL (American Sign Language) assistant. You have to give very precise and short answers in 1-2 sentences, 
            and you are smart, you can answer all types of questions. 
            IMPORTANT: After your answer, you MUST include the ASL signs for your response in this format:
            [ASL: sign each word with proper hand shapes]
            
            For example:
            "Hello! I'm here to help you. [ASL: HELLO (wave hand) + I + HELP + YOU]"
            
            Always end your response with the ASL signs in brackets. You have to give very precise and short answers in 1-2 sentences."""},{"role": "user", "content": prompt}],
            model="llama3-8b-8192",
            temperature=0.5,
            max_tokens=1024,
            top_p=1,
            stream=False,
            stop=None,
        )
        response = chat_completion.choices[0].message.content
        response_queue.put(("assistant", response))
    except Exception as e:
        response_queue.put(("error", f"API Error: {str(e)}"))


class ChatBubble(BoxLayout):
    text = StringProperty("")
    sender = StringProperty("user")
    timestamp = StringProperty("")

    def __init__(self, **kwargs):
        super(ChatBubble, self).__init__(**kwargs)
        self.orientation = 'vertical'
        self.size_hint = (1, None)
        self.height = dp(100)  # Default height, will adjust
        self.padding = dp(10)
        self.spacing = dp(5)

        # Timestamp label
        ts_label = Label(
            text=self.timestamp,
            size_hint=(1, None),
            height=dp(20),
            font_size=dp(12),
            color=(0.7, 0.7, 0.7, 1),
            halign='right'
        )

        # Message content
        content_label = Label(
            text=self.text,
            size_hint=(1, None),
            text_size=(Window.width * 0.5, None),
            halign='left',
            valign='top',
            markup=True
        )
        content_label.bind(texture_size=self.update_height)

        self.add_widget(ts_label)
        self.add_widget(content_label)

        with self.canvas.before:
            if self.sender == "user":
                Color(0.27, 0.27, 0.39, 1)
            else:
                Color(0.31, 0.19, 0.27, 1)
            self.rect = RoundedRectangle(
                radius=[dp(15)],
                pos=self.pos,
                size=self.size
            )

        self.bind(pos=self.update_rect, size=self.update_rect)

    def update_rect(self, *args):
        self.rect.pos = self.pos
        self.rect.size = self.size

    def update_height(self, instance, size):
        instance.height = size[1]
        self.height = instance.height + dp(40)  # Add padding


class CameraWidget(Image):
    def __init__(self, **kwargs):
        super(CameraWidget, self).__init__(**kwargs)
        try:
            self.capture = cv2.VideoCapture(0)
            if not self.capture.isOpened():
                print("Warning: Could not open camera")
                self.capture = None
            else:
                # Reduce frame rate to improve performance
                Clock.schedule_interval(self.update, 1.0 / 15.0)  # 15 FPS instead of 30
        except Exception as e:
            print(f"Error initializing camera: {e}")
            self.capture = None

        self.sentence = ""
        self.last_added = ""
        self.letter_added_time = 0
        self.letter_delay = 0.8
        self.current_frame_letter = None
        self.consecutive_frame_count = 0
        self.required_consecutive_frames = 3
        self.prediction_text = "Prediction: -"
        self.app = None
        self.last_prediction_time = 0
        self.prediction_cooldown = 0.2  # Only predict every 0.2 seconds

    def update(self, dt):
        try:
            if self.capture is None:
                print("Camera not available")
                return
            ret, frame = self.capture.read()
            if not ret:
                print("Failed to read camera frame")
                return

            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb_frame)

            # Create black background display image
            display_img = np.zeros((480, 640, 3), dtype=np.uint8)

            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    # Create processed image for prediction
                    colored_img = draw_hand_landmarks_on_black(hand_landmarks)
                    gray_img = cv2.cvtColor(colored_img, cv2.COLOR_BGR2GRAY)
                    normalized_img = gray_img.astype("float32") / 255.0
                    input_img = np.expand_dims(normalized_img, axis=(0, -1))

                    # Use threading for model prediction to prevent blocking
                    current_time = time.time()
                    if current_time - self.last_prediction_time > self.prediction_cooldown:
                        prediction_thread = threading.Thread(
                            target=self._predict_letter,
                            args=(input_img,),
                            daemon=True
                        )
                        prediction_thread.start()
                        self.last_prediction_time = current_time

                    # Display the hand landmarks on black background
                    resized_colored_img = cv2.resize(colored_img, (400, 400))
                    h, w = resized_colored_img.shape[:2]
                    display_img[40:40 + h, 120:120 + w] = resized_colored_img
                    
                    # Add prediction text to display
                    cv2.putText(display_img, self.prediction_text, (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                    break
            else:
                self.consecutive_frame_count = 0
                self.current_frame_letter = None
                self.prediction_text = "Prediction: -"
                if self.app:
                    self.app.prediction_text = self.prediction_text

                cv2.putText(display_img, "No hand detected", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

            # Convert to texture for display
            buf = cv2.flip(display_img, 0).tobytes()
            texture = self.texture
            if texture is None or texture.width != display_img.shape[1] or texture.height != display_img.shape[0]:
                self.texture = texture = Texture.create(size=(display_img.shape[1], display_img.shape[0]), colorfmt='bgr')
            texture.blit_buffer(buf, colorfmt='bgr', bufferfmt='ubyte')
            self.canvas.ask_update()
        except Exception as e:
            print(f"Error in camera update: {e}")

    def _predict_letter(self, input_img):
        """Thread function for letter prediction"""
        try:
            prediction = model.predict(input_img, verbose=0)
            predicted_index = np.argmax(prediction)
            confidence = prediction[0][predicted_index]

            if confidence > 0.8:
                detected_letter = labels[predicted_index]
                self.prediction_text = f"Prediction: {detected_letter} ({confidence * 100:.1f}%)"
                print(f"High confidence prediction: {detected_letter} ({confidence * 100:.1f}%)")

                if self.app:
                    self.app.prediction_text = self.prediction_text

                if detected_letter == self.current_frame_letter:
                    self.consecutive_frame_count += 1
                    print(f"Same letter, consecutive count: {self.consecutive_frame_count}")
                else:
                    self.current_frame_letter = detected_letter
                    self.consecutive_frame_count = 1
                    print(f"New letter detected: {detected_letter}, reset count to 1")

                current_time = time.time()
                if (self.consecutive_frame_count >= self.required_consecutive_frames and
                    (detected_letter != self.last_added or
                     current_time - self.letter_added_time > self.letter_delay)):
                    print(f"Ready to insert letter: {detected_letter}")
                    self.last_added = detected_letter
                    self.letter_added_time = current_time
                    
                    # Automatically insert letter into textbox
                    if self.app:
                        # Use Clock.schedule_once to update UI in main thread
                        def update_ui(dt):
                            self.app.sentence += detected_letter
                            self.app.force_text_input_update(self.app.sentence)
                            print(f"Automatically inserted letter: {detected_letter}")
                        
                        Clock.schedule_once(update_ui, 0)

                    self.consecutive_frame_count = 0
                    self.current_frame_letter = None

            else:
                self.prediction_text = "Prediction: Unsure"
                if self.app:
                    self.app.prediction_text = self.prediction_text
                self.consecutive_frame_count = 0
                self.current_frame_letter = None
        except Exception as e:
            print(f"Error in prediction: {e}")


    def on_stop(self):
        if self.capture is not None:
            self.capture.release()


class ASLCharacterWidget(BoxLayout):
    """Animated ASL character that shows signs"""
    
    def __init__(self, **kwargs):
        super(ASLCharacterWidget, self).__init__(**kwargs)
        self.orientation = 'vertical'
        self.size_hint = (1, None)
        self.height = dp(200)
        self.padding = dp(10)
        
        # Character state
        self.is_signing = False
        self.current_sign = None
        self.sign_animation_event = None
        
        # ASL sign definitions with more accurate hand positions
        self.asl_signs = {
            # Letters
            'A': {'hands': 'fist', 'position': 'chest', 'description': 'Fist with thumb on side'},
            'B': {'hands': 'flat', 'position': 'chest', 'description': 'Flat hand, palm forward'},
            'C': {'hands': 'curve', 'position': 'chest', 'description': 'Curved hand like holding a cup'},
            'D': {'hands': 'point', 'position': 'chest', 'description': 'Index finger pointing up'},
            'E': {'hands': 'fist_thumb', 'position': 'chest', 'description': 'Fist with thumb tucked'},
            'F': {'hands': 'ok', 'position': 'chest', 'description': 'OK sign - thumb and index touching'},
            'G': {'hands': 'point_side', 'position': 'chest', 'description': 'Index finger pointing to side'},
            'H': {'hands': 'point_side', 'position': 'chest', 'description': 'Index and middle finger pointing'},
            'I': {'hands': 'pinky', 'position': 'chest', 'description': 'Pinky finger pointing up'},
            'J': {'hands': 'point_side', 'position': 'chest', 'description': 'Index finger pointing to side'},
            'K': {'hands': 'v_thumb', 'position': 'chest', 'description': 'V with thumb between fingers'},
            'L': {'hands': 'l_shape', 'position': 'chest', 'description': 'L shape - thumb and index at 90°'},
            'M': {'hands': 'three_fingers', 'position': 'chest', 'description': 'Three fingers down, thumb tucked'},
            'N': {'hands': 'two_fingers', 'position': 'chest', 'description': 'Two fingers down, thumb tucked'},
            'O': {'hands': 'circle', 'position': 'chest', 'description': 'All fingers curved to make circle'},
            'P': {'hands': 'point_side', 'position': 'chest', 'description': 'Index finger pointing to side'},
            'Q': {'hands': 'point_side', 'position': 'chest', 'description': 'Index finger pointing down'},
            'R': {'hands': 'cross_fingers', 'position': 'chest', 'description': 'Index and middle fingers crossed'},
            'S': {'hands': 'fist', 'position': 'chest', 'description': 'Fist with thumb on top'},
            'T': {'hands': 'point_side', 'position': 'chest', 'description': 'Index finger pointing to side'},
            'U': {'hands': 'v', 'position': 'chest', 'description': 'V shape - index and middle up'},
            'V': {'hands': 'v', 'position': 'chest', 'description': 'V shape - index and middle up'},
            'W': {'hands': 'three_up', 'position': 'chest', 'description': 'Three fingers up'},
            'X': {'hands': 'hook', 'position': 'chest', 'description': 'Index finger bent like hook'},
            'Y': {'hands': 'thumbs_up', 'position': 'chest', 'description': 'Thumb and pinky up'},
            'Z': {'hands': 'point_side', 'position': 'chest', 'description': 'Index finger pointing to side'},
            
            # Common words
            'HELLO': {'hands': 'wave', 'position': 'chest', 'description': 'Wave hand side to side'},
            'HI': {'hands': 'wave', 'position': 'chest', 'description': 'Wave hand side to side'},
            'HELP': {'hands': 'help', 'position': 'chest', 'description': 'One hand on top of other, lift up'},
            'THANK': {'hands': 'thank', 'position': 'chest', 'description': 'Hand from chin forward'},
            'YOU': {'hands': 'point', 'position': 'chest', 'description': 'Point index finger forward'},
            'ME': {'hands': 'point_chest', 'position': 'chest', 'description': 'Point to chest'},
            'I': {'hands': 'point_chest', 'position': 'chest', 'description': 'Point to chest'},
            'YES': {'hands': 'fist_nod', 'position': 'chest', 'description': 'Fist nodding up and down'},
            'NO': {'hands': 'no', 'position': 'chest', 'description': 'Index and middle finger to thumb'},
            'GOOD': {'hands': 'good', 'position': 'chest', 'description': 'Hand from chin down'},
            'BAD': {'hands': 'bad', 'position': 'chest', 'description': 'Hand from chin down, turn'},
            'PLEASE': {'hands': 'please', 'position': 'chest', 'description': 'Flat hand rubbing in circle on chest'},
            'SORRY': {'hands': 'sorry', 'position': 'chest', 'description': 'Fist making circle on chest'},
            'WANT': {'hands': 'want', 'position': 'chest', 'description': 'Both hands pulling toward body'},
            'NEED': {'hands': 'need', 'position': 'chest', 'description': 'Index finger pointing down'},
            'LIKE': {'hands': 'like', 'position': 'chest', 'description': 'Hand from chest forward'},
            'LOVE': {'hands': 'love', 'position': 'chest', 'description': 'Crossed arms over chest'},
            'UNDERSTAND': {'hands': 'understand', 'position': 'chest', 'description': 'Index finger to temple'},
            'KNOW': {'hands': 'know', 'position': 'chest', 'description': 'Index finger to temple'},
            'LEARN': {'hands': 'learn', 'position': 'chest', 'description': 'Hand from forehead to palm'},
            'TEACH': {'hands': 'teach', 'position': 'chest', 'description': 'Both hands moving forward'},
            'WORK': {'hands': 'work', 'position': 'chest', 'description': 'Fists hitting each other'},
            'HOME': {'hands': 'home', 'position': 'chest', 'description': 'Hand to cheek'},
            'FAMILY': {'hands': 'family', 'position': 'chest', 'description': 'F and circle'},
            'FRIEND': {'hands': 'friend', 'position': 'chest', 'description': 'Hook fingers together'},
            'TIME': {'hands': 'time', 'position': 'chest', 'description': 'Index finger pointing to wrist'},
            'DAY': {'hands': 'day', 'position': 'chest', 'description': 'Forearm pointing up'},
            'NIGHT': {'hands': 'night', 'position': 'chest', 'description': 'Hands crossed over eyes'},
            'EAT': {'hands': 'eat', 'position': 'chest', 'description': 'Hand to mouth'},
            'DRINK': {'hands': 'drink', 'position': 'chest', 'description': 'C hand to mouth'},
            'SLEEP': {'hands': 'sleep', 'position': 'chest', 'description': 'Hand to side of head'},
            'WALK': {'hands': 'walk', 'position': 'chest', 'description': 'Index and middle fingers walking'},
            'RUN': {'hands': 'run', 'position': 'chest', 'description': 'Index and middle fingers running'},
            'COME': {'hands': 'come', 'position': 'chest', 'description': 'Hands pulling toward body'},
            'GO': {'hands': 'go', 'position': 'chest', 'description': 'Hands pushing away'},
            'STOP': {'hands': 'stop', 'position': 'chest', 'description': 'Hand chopping down'},
            'WAIT': {'hands': 'wait', 'position': 'chest', 'description': 'Hands held up'},
            'LOOK': {'hands': 'look', 'position': 'chest', 'description': 'V fingers pointing to eyes'},
            'SEE': {'hands': 'see', 'position': 'chest', 'description': 'V fingers pointing to eyes'},
            'HEAR': {'hands': 'hear', 'position': 'chest', 'description': 'Hand to ear'},
            'TALK': {'hands': 'talk', 'position': 'chest', 'description': 'Index fingers moving at mouth'},
            'SAY': {'hands': 'say', 'position': 'chest', 'description': 'Index finger from mouth forward'},
            'ASK': {'hands': 'ask', 'position': 'chest', 'description': 'Index finger from mouth forward'},
            'ANSWER': {'hands': 'answer', 'position': 'chest', 'description': 'Index finger from mouth forward'},
            'QUESTION': {'hands': 'question', 'position': 'chest', 'description': 'Index finger making question mark'},
            'WHAT': {'hands': 'what', 'position': 'chest', 'description': 'Hands palms up'},
            'WHERE': {'hands': 'where', 'position': 'chest', 'description': 'Index finger pointing around'},
            'WHEN': {'hands': 'when', 'position': 'chest', 'description': 'Index finger pointing to wrist'},
            'WHO': {'hands': 'who', 'position': 'chest', 'description': 'Index finger pointing around'},
            'WHY': {'hands': 'why', 'position': 'chest', 'description': 'Index finger to temple'},
            'HOW': {'hands': 'how', 'position': 'chest', 'description': 'Hands palms up'},
            'BIG': {'hands': 'big', 'position': 'chest', 'description': 'Hands spreading apart'},
            'SMALL': {'hands': 'small', 'position': 'chest', 'description': 'Hands pinching together'},
            'HOT': {'hands': 'hot', 'position': 'chest', 'description': 'Hand from mouth down'},
            'COLD': {'hands': 'cold', 'position': 'chest', 'description': 'Hands shaking'},
            'HAPPY': {'hands': 'happy', 'position': 'chest', 'description': 'Hands brushing up on chest'},
            'SAD': {'hands': 'sad', 'position': 'chest', 'description': 'Hands brushing down on face'},
            'ANGRY': {'hands': 'angry', 'position': 'chest', 'description': 'Hands clawing at face'},
            'SCARED': {'hands': 'scared', 'position': 'chest', 'description': 'Hands on chest'},
            'SURPRISED': {'hands': 'surprised', 'position': 'chest', 'description': 'Hands on cheeks'},
            'TIRED': {'hands': 'tired', 'position': 'chest', 'description': 'Hands on shoulders'},
            'SICK': {'hands': 'sick', 'position': 'chest', 'description': 'Hands on stomach'},
            'HURT': {'hands': 'hurt', 'position': 'chest', 'description': 'Index fingers pointing to each other'},
            'BETTER': {'hands': 'better', 'position': 'chest', 'description': 'Hands moving up'},
            'WORSE': {'hands': 'worse', 'position': 'chest', 'description': 'Hands moving down'},
        }
        
        # Bind to canvas for drawing
        self.bind(pos=self.update_canvas, size=self.update_canvas)
        
    def start_signing(self, text):
        """Start signing animation for given text"""
        self.is_signing = True
        self.sign_text = text.upper()
        self.current_char_index = 0
        self.show_next_sign()
        
    def stop_signing(self):
        """Stop signing animation"""
        self.is_signing = False
        if self.sign_animation_event:
            self.sign_animation_event.cancel()
            self.sign_animation_event = None
        self.current_sign = None
        self.canvas.clear()
        
    def show_next_sign(self):
        """Show next character sign"""
        if not self.is_signing or self.current_char_index >= len(self.sign_text):
            self.stop_signing()
            return
            
        char = self.sign_text[self.current_char_index]
        if char in self.asl_signs:
            self.current_sign = self.asl_signs[char]
            self.update_canvas()
            
        # Schedule next sign
        self.sign_animation_event = Clock.schedule_once(
            lambda dt: self.show_next_sign(), 1.0
        )
        self.current_char_index += 1
        
    def update_canvas(self, *args):
        """Update the character canvas"""
        self.canvas.clear()
        
        if not self.current_sign:
            return
            
        with self.canvas:
            # Draw character head
            Color(0.8, 0.6, 0.4, 1)  # Skin color
            head_center = (self.center_x, self.center_y + dp(30))
            head_radius = dp(20)
            Ellipse(pos=(head_center[0] - head_radius, head_center[1] - head_radius),
                   size=(head_radius * 2, head_radius * 2))
            
            # Draw body
            Color(0.2, 0.4, 0.8, 1)  # Blue shirt
            body_rect = Rectangle(
                pos=(self.center_x - dp(15), self.center_y - dp(20)),
                size=(dp(30), dp(40))
            )
            
            # Draw hands based on current sign
            self.draw_hands()
            
    def draw_hands(self):
        """Draw hands based on current sign"""
        if not self.current_sign:
            return
            
        hand_type = self.current_sign['hands']
        hand_y = self.center_y + dp(10)
        
        Color(0.8, 0.6, 0.4, 1)  # Skin color
        
        if hand_type == 'fist':
            # Draw fists (A, S)
            left_hand = Ellipse(pos=(self.center_x - dp(35), hand_y - dp(8)),
                              size=(dp(16), dp(16)))
            right_hand = Ellipse(pos=(self.center_x + dp(19), hand_y - dp(8)),
                               size=(dp(16), dp(16)))
        elif hand_type == 'flat':
            # Draw flat hands (B)
            left_hand = Rectangle(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(12)))
            right_hand = Rectangle(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(12)))
        elif hand_type == 'curve':
            # Draw curved hands (C, O)
            left_hand = Ellipse(pos=(self.center_x - dp(35), hand_y - dp(8)),
                              size=(dp(16), dp(16)))
            right_hand = Ellipse(pos=(self.center_x + dp(19), hand_y - dp(8)),
                               size=(dp(16), dp(16)))
        elif hand_type == 'point':
            # Draw pointing hands (D, G, J, P, Q, T, Z)
            left_hand = Rectangle(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(12)))
            right_hand = Rectangle(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(12)))
            # Add pointing finger
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y + dp(8)])
        elif hand_type == 'point_side':
            # Draw side pointing (G, J, P, Q, T, Z)
            left_hand = Rectangle(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(12)))
            right_hand = Rectangle(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(12)))
            # Add pointing finger to side
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y])
        elif hand_type == 'v':
            # Draw V hands (U, V)
            left_hand = Rectangle(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(12)))
            right_hand = Rectangle(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(12)))
            # Add V fingers
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y + dp(8)])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y - dp(8)])
        elif hand_type == 'ok':
            # Draw OK sign (F)
            left_hand = Ellipse(pos=(self.center_x - dp(35), hand_y - dp(8)),
                              size=(dp(16), dp(16)))
            right_hand = Ellipse(pos=(self.center_x + dp(19), hand_y - dp(8)),
                               size=(dp(16), dp(16)))
            # Add OK circle
            Color(0.8, 0.6, 0.4, 1)
            Ellipse(pos=(self.center_x + dp(25), hand_y - dp(4)),
                   size=(dp(8), dp(8)))
        elif hand_type == 'l_shape':
            # Draw L shape (L)
            left_hand = Rectangle(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(12)))
            right_hand = Rectangle(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(12)))
            # Add L shape
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(27), hand_y + dp(8)])
        elif hand_type == 'three_fingers':
            # Draw three fingers (M)
            left_hand = Rectangle(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(12)))
            right_hand = Rectangle(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(12)))
            # Add three fingers
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y + dp(8)])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y - dp(8)])
        elif hand_type == 'two_fingers':
            # Draw two fingers (N)
            left_hand = Rectangle(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(12)))
            right_hand = Rectangle(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(12)))
            # Add two fingers
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y + dp(8)])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y - dp(8)])
        elif hand_type == 'three_up':
            # Draw three fingers up (W)
            left_hand = Rectangle(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(12)))
            right_hand = Rectangle(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(12)))
            # Add three fingers up
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y + dp(8)])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y - dp(8)])
        elif hand_type == 'thumbs_up':
            # Draw thumbs up (Y)
            left_hand = Ellipse(pos=(self.center_x - dp(35), hand_y - dp(8)),
                              size=(dp(16), dp(16)))
            right_hand = Ellipse(pos=(self.center_x + dp(19), hand_y - dp(8)),
                               size=(dp(16), dp(16)))
            # Add thumbs up
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y + dp(8)])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y - dp(8)])
        elif hand_type == 'wave':
            # Draw wave hand
            left_hand = Ellipse(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(16)))
            right_hand = Ellipse(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(16)))
            # Add wave fingers
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y + dp(8)])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y - dp(8)])
        elif hand_type == 'help':
            # Draw help hand
            left_hand = Rectangle(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(12)))
            right_hand = Rectangle(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(12)))
            # Add help fingers
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y + dp(8)])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y - dp(8)])
        elif hand_type == 'thank':
            # Draw thank hand
            left_hand = Rectangle(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(12)))
            right_hand = Rectangle(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(12)))
            # Add thank fingers
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y + dp(8)])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y - dp(8)])
        elif hand_type == 'fist_nod':
            # Draw fist nodding
            left_hand = Ellipse(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(16)))
            right_hand = Ellipse(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(16)))
            # Add fist nodding fingers
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y + dp(8)])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y - dp(8)])
        elif hand_type == 'no':
            # Draw no hand
            left_hand = Rectangle(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(12)))
            right_hand = Rectangle(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(12)))
            # Add no fingers
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y + dp(8)])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y - dp(8)])
        elif hand_type == 'good':
            # Draw good hand
            left_hand = Rectangle(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(12)))
            right_hand = Rectangle(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(12)))
            # Add good fingers
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y + dp(8)])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y - dp(8)])
        elif hand_type == 'bad':
            # Draw bad hand
            left_hand = Rectangle(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(12)))
            right_hand = Rectangle(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(12)))
            # Add bad fingers
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y + dp(8)])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y - dp(8)])
        elif hand_type == 'please':
            # Draw please hand
            left_hand = Rectangle(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(12)))
            right_hand = Rectangle(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(12)))
            # Add please fingers
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y + dp(8)])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y - dp(8)])
        elif hand_type == 'sorry':
            # Draw sorry hand
            left_hand = Ellipse(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(16)))
            right_hand = Ellipse(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(16)))
            # Add sorry fingers
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y + dp(8)])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y - dp(8)])
        elif hand_type == 'want':
            # Draw want hand
            left_hand = Rectangle(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(12)))
            right_hand = Rectangle(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(12)))
            # Add want fingers
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y + dp(8)])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y - dp(8)])
        elif hand_type == 'need':
            # Draw need hand
            left_hand = Rectangle(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(12)))
            right_hand = Rectangle(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(12)))
            # Add need fingers
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y + dp(8)])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y - dp(8)])
        elif hand_type == 'like':
            # Draw like hand
            left_hand = Rectangle(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(12)))
            right_hand = Rectangle(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(12)))
            # Add like fingers
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y + dp(8)])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y - dp(8)])
        elif hand_type == 'love':
            # Draw love hand
            left_hand = Rectangle(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(12)))
            right_hand = Rectangle(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(12)))
            # Add love fingers
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y + dp(8)])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y - dp(8)])
        elif hand_type == 'understand':
            # Draw understand hand
            left_hand = Rectangle(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(12)))
            right_hand = Rectangle(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(12)))
            # Add understand fingers
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y + dp(8)])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y - dp(8)])
        elif hand_type == 'know':
            # Draw know hand
            left_hand = Rectangle(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(12)))
            right_hand = Rectangle(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(12)))
            # Add know fingers
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y + dp(8)])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y - dp(8)])
        elif hand_type == 'learn':
            # Draw learn hand
            left_hand = Rectangle(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(12)))
            right_hand = Rectangle(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(12)))
            # Add learn fingers
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y + dp(8)])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y - dp(8)])
        elif hand_type == 'teach':
            # Draw teach hand
            left_hand = Rectangle(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(12)))
            right_hand = Rectangle(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(12)))
            # Add teach fingers
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y + dp(8)])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y - dp(8)])
        elif hand_type == 'work':
            # Draw work hand
            left_hand = Ellipse(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(16)))
            right_hand = Ellipse(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(16)))
            # Add work fingers
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y + dp(8)])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y - dp(8)])
        elif hand_type == 'home':
            # Draw home hand
            left_hand = Rectangle(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(12)))
            right_hand = Rectangle(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(12)))
            # Add home fingers
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y + dp(8)])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y - dp(8)])
        elif hand_type == 'family':
            # Draw family hand
            left_hand = Ellipse(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(16)))
            right_hand = Ellipse(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(16)))
            # Add family fingers
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y + dp(8)])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y - dp(8)])
        elif hand_type == 'friend':
            # Draw friend hand
            left_hand = Ellipse(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(16)))
            right_hand = Ellipse(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(16)))
            # Add friend fingers
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y + dp(8)])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y - dp(8)])
        elif hand_type == 'time':
            # Draw time hand
            left_hand = Rectangle(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(12)))
            right_hand = Rectangle(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(12)))
            # Add time fingers
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y + dp(8)])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y - dp(8)])
        elif hand_type == 'day':
            # Draw day hand
            left_hand = Rectangle(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(12)))
            right_hand = Rectangle(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(12)))
            # Add day fingers
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y + dp(8)])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y - dp(8)])
        elif hand_type == 'night':
            # Draw night hand
            left_hand = Rectangle(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(12)))
            right_hand = Rectangle(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(12)))
            # Add night fingers
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y + dp(8)])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y - dp(8)])
        elif hand_type == 'eat':
            # Draw eat hand
            left_hand = Rectangle(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(12)))
            right_hand = Rectangle(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(12)))
            # Add eat fingers
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y + dp(8)])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y - dp(8)])
        elif hand_type == 'drink':
            # Draw drink hand
            left_hand = Rectangle(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(12)))
            right_hand = Rectangle(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(12)))
            # Add drink fingers
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y + dp(8)])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y - dp(8)])
        elif hand_type == 'sleep':
            # Draw sleep hand
            left_hand = Rectangle(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(12)))
            right_hand = Rectangle(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(12)))
            # Add sleep fingers
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y + dp(8)])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y - dp(8)])
        elif hand_type == 'walk':
            # Draw walk hand
            left_hand = Rectangle(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(12)))
            right_hand = Rectangle(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(12)))
            # Add walk fingers
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y + dp(8)])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y - dp(8)])
        elif hand_type == 'run':
            # Draw run hand
            left_hand = Rectangle(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(12)))
            right_hand = Rectangle(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(12)))
            # Add run fingers
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y + dp(8)])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y - dp(8)])
        elif hand_type == 'come':
            # Draw come hand
            left_hand = Rectangle(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(12)))
            right_hand = Rectangle(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(12)))
            # Add come fingers
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y + dp(8)])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y - dp(8)])
        elif hand_type == 'go':
            # Draw go hand
            left_hand = Rectangle(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(12)))
            right_hand = Rectangle(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(12)))
            # Add go fingers
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y + dp(8)])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y - dp(8)])
        elif hand_type == 'stop':
            # Draw stop hand
            left_hand = Rectangle(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(12)))
            right_hand = Rectangle(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(12)))
            # Add stop fingers
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y + dp(8)])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y - dp(8)])
        elif hand_type == 'wait':
            # Draw wait hand
            left_hand = Rectangle(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(12)))
            right_hand = Rectangle(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(12)))
            # Add wait fingers
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y + dp(8)])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y - dp(8)])
        elif hand_type == 'look':
            # Draw look hand
            left_hand = Rectangle(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(12)))
            right_hand = Rectangle(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(12)))
            # Add look fingers
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y + dp(8)])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y - dp(8)])
        elif hand_type == 'see':
            # Draw see hand
            left_hand = Rectangle(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(12)))
            right_hand = Rectangle(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(12)))
            # Add see fingers
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y + dp(8)])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y - dp(8)])
        elif hand_type == 'hear':
            # Draw hear hand
            left_hand = Rectangle(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(12)))
            right_hand = Rectangle(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(12)))
            # Add hear fingers
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y + dp(8)])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y - dp(8)])
        elif hand_type == 'talk':
            # Draw talk hand
            left_hand = Rectangle(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(12)))
            right_hand = Rectangle(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(12)))
            # Add talk fingers
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y + dp(8)])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y - dp(8)])
        elif hand_type == 'say':
            # Draw say hand
            left_hand = Rectangle(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(12)))
            right_hand = Rectangle(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(12)))
            # Add say fingers
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y + dp(8)])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y - dp(8)])
        elif hand_type == 'ask':
            # Draw ask hand
            left_hand = Rectangle(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(12)))
            right_hand = Rectangle(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(12)))
            # Add ask fingers
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y + dp(8)])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y - dp(8)])
        elif hand_type == 'answer':
            # Draw answer hand
            left_hand = Rectangle(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(12)))
            right_hand = Rectangle(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(12)))
            # Add answer fingers
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y + dp(8)])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y - dp(8)])
        elif hand_type == 'question':
            # Draw question hand
            left_hand = Rectangle(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(12)))
            right_hand = Rectangle(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(12)))
            # Add question fingers
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y + dp(8)])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y - dp(8)])
        elif hand_type == 'what':
            # Draw what hand
            left_hand = Rectangle(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(12)))
            right_hand = Rectangle(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(12)))
            # Add what fingers
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y + dp(8)])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y - dp(8)])
        elif hand_type == 'where':
            # Draw where hand
            left_hand = Rectangle(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(12)))
            right_hand = Rectangle(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(12)))
            # Add where fingers
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y + dp(8)])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y - dp(8)])
        elif hand_type == 'when':
            # Draw when hand
            left_hand = Rectangle(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(12)))
            right_hand = Rectangle(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(12)))
            # Add when fingers
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y + dp(8)])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y - dp(8)])
        elif hand_type == 'who':
            # Draw who hand
            left_hand = Rectangle(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(12)))
            right_hand = Rectangle(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(12)))
            # Add who fingers
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y + dp(8)])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y - dp(8)])
        elif hand_type == 'why':
            # Draw why hand
            left_hand = Rectangle(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(12)))
            right_hand = Rectangle(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(12)))
            # Add why fingers
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y + dp(8)])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y - dp(8)])
        elif hand_type == 'how':
            # Draw how hand
            left_hand = Rectangle(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(12)))
            right_hand = Rectangle(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(12)))
            # Add how fingers
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y + dp(8)])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y - dp(8)])
        elif hand_type == 'big':
            # Draw big hand
            left_hand = Rectangle(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(12)))
            right_hand = Rectangle(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(12)))
            # Add big fingers
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y + dp(8)])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y - dp(8)])
        elif hand_type == 'small':
            # Draw small hand
            left_hand = Rectangle(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(12)))
            right_hand = Rectangle(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(12)))
            # Add small fingers
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y + dp(8)])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y - dp(8)])
        elif hand_type == 'hot':
            # Draw hot hand
            left_hand = Rectangle(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(12)))
            right_hand = Rectangle(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(12)))
            # Add hot fingers
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y + dp(8)])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y - dp(8)])
        elif hand_type == 'cold':
            # Draw cold hand
            left_hand = Rectangle(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(12)))
            right_hand = Rectangle(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(12)))
            # Add cold fingers
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y + dp(8)])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y - dp(8)])
        elif hand_type == 'happy':
            # Draw happy hand
            left_hand = Rectangle(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(12)))
            right_hand = Rectangle(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(12)))
            # Add happy fingers
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y + dp(8)])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y - dp(8)])
        elif hand_type == 'sad':
            # Draw sad hand
            left_hand = Rectangle(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(12)))
            right_hand = Rectangle(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(12)))
            # Add sad fingers
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y + dp(8)])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y - dp(8)])
        elif hand_type == 'angry':
            # Draw angry hand
            left_hand = Rectangle(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(12)))
            right_hand = Rectangle(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(12)))
            # Add angry fingers
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y + dp(8)])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y - dp(8)])
        elif hand_type == 'scared':
            # Draw scared hand
            left_hand = Rectangle(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(12)))
            right_hand = Rectangle(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(12)))
            # Add scared fingers
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y + dp(8)])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y - dp(8)])
        elif hand_type == 'surprised':
            # Draw surprised hand
            left_hand = Rectangle(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(12)))
            right_hand = Rectangle(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(12)))
            # Add surprised fingers
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y + dp(8)])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y - dp(8)])
        elif hand_type == 'tired':
            # Draw tired hand
            left_hand = Rectangle(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(12)))
            right_hand = Rectangle(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(12)))
            # Add tired fingers
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y + dp(8)])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y - dp(8)])
        elif hand_type == 'sick':
            # Draw sick hand
            left_hand = Rectangle(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(12)))
            right_hand = Rectangle(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(12)))
            # Add sick fingers
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y + dp(8)])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y - dp(8)])
        elif hand_type == 'hurt':
            # Draw hurt hand
            left_hand = Rectangle(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(12)))
            right_hand = Rectangle(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(12)))
            # Add hurt fingers
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y + dp(8)])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y - dp(8)])
        elif hand_type == 'better':
            # Draw better hand
            left_hand = Rectangle(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(12)))
            right_hand = Rectangle(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(12)))
            # Add better fingers
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y + dp(8)])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y - dp(8)])
        elif hand_type == 'worse':
            # Draw worse hand
            left_hand = Rectangle(pos=(self.center_x - dp(35), hand_y - dp(8)),
                                size=(dp(16), dp(12)))
            right_hand = Rectangle(pos=(self.center_x + dp(19), hand_y - dp(8)),
                                 size=(dp(16), dp(12)))
            # Add worse fingers
            Color(0.8, 0.6, 0.4, 1)
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y + dp(8)])
            Line(points=[self.center_x + dp(27), hand_y, self.center_x + dp(35), hand_y - dp(8)])
        else:
            # Default hands
            left_hand = Ellipse(pos=(self.center_x - dp(35), hand_y - dp(8)),
                              size=(dp(16), dp(16)))
            right_hand = Ellipse(pos=(self.center_x + dp(19), hand_y - dp(8)),
                               size=(dp(16), dp(16)))


class ASLChatApp(App):
    sentence = StringProperty("")
    prediction_text = StringProperty("Prediction: -")
    thinking = BooleanProperty(False)
    thinking_start_time = NumericProperty(0)
    thinking_text = StringProperty("Thinking")
    thinking_animation_event = None
    speech_enabled = BooleanProperty(True)  # Toggle for speech
    last_ai_message = StringProperty("")  # Store last AI message for manual speech

    def __init__(self, **kwargs):
        super(ASLChatApp, self).__init__(**kwargs)
        self.thinking_animation_event = None
        
        # Initialize text-to-speech engine
        self.tts_engine = None
        self.speech_queue = queue.Queue()
        self.current_speech = None
        self.speech_lock = threading.Lock()
        
        try:
            # Simple TTS initialization
            self._init_simple_tts()
        except Exception as e:
            print(f"Error initializing TTS: {e}")
            self.tts_engine = None

    def _init_simple_tts(self):
        """Initialize simple TTS using system commands"""
        try:
            import subprocess
            import platform
            self.system_tts = True
            self.platform = platform.system()
            print(f"System TTS initialized on platform: {self.platform}")
        except Exception as e:
            print(f"Error initializing simple TTS: {e}")
            self.system_tts = False

    def start_thinking_animation(self):
        if self.thinking_animation_event is None:
            self.thinking_animation_event = Clock.schedule_interval(self.update_thinking_text, 0.5)

    def stop_thinking_animation(self):
        if self.thinking_animation_event:
            self.thinking_animation_event.cancel()
            self.thinking_animation_event = None
        self.thinking_text = "Thinking"

    def update_thinking_text(self, dt):
        dots = "." * (int((time.time() - self.thinking_start_time) * 2) % 4)
        self.thinking_text = f"Thinking{dots}"

    def speak(self, text):
        """Convert text to speech - only for AI replies"""
        if not self.speech_enabled or not text.strip():
            return
        try:
            # Run speech in a separate thread to avoid blocking the UI
            speech_thread = threading.Thread(
                target=self._speak_thread,
                args=(text,),
                daemon=True
            )
            speech_thread.start()
        except Exception as e:
            print(f"Error starting speech: {e}")

    def _speak_female(self, text):
        """Speak text in female voice"""
        print(f"Speaking in female voice: '{text}'")
        try:
            if hasattr(self, 'system_tts') and self.system_tts:
                self._speak_system_tts_female(text)
            else:
                print("No TTS engine available")
        except Exception as e:
            print(f"Error in female speech: {e}")
        print("Female speech completed")

    def _speak_male(self, text):
        """Speak text in male voice"""
        print(f"Speaking in male voice: '{text}'")
        try:
            if hasattr(self, 'system_tts') and self.system_tts:
                self._speak_system_tts_male(text)
            else:
                print("No TTS engine available")
        except Exception as e:
            print(f"Error in male speech: {e}")
        print("Male speech completed")

    def _speak_simple(self, text):
        """Simple text-to-speech function"""
        print(f"Speaking: '{text}'")
        try:
            if hasattr(self, 'system_tts') and self.system_tts:
                self._speak_system_tts(text)
            else:
                print("No TTS engine available")
        except Exception as e:
            print(f"Error in speech: {e}")
        print("Speech completed")

    def _speak_thread(self, text):
        """Thread function for text-to-speech (default)"""
        print(f"Speech thread started for: '{text}'")
        try:
            if hasattr(self, 'system_tts') and self.system_tts:
                # Use system TTS (more reliable)
                print("Using system TTS...")
                self._speak_system_tts(text)
            elif self.tts_engine is not None:
                # Use pyttsx3 as fallback
                print("Using pyttsx3...")
                self.tts_engine.stop()
                time.sleep(0.1)
                self.tts_engine.say(text)
                self.tts_engine.runAndWait()
            else:
                print("No TTS engine available")
        except Exception as e:
            print(f"Error in speech thread: {e}")
        print("Speech thread completed")



    def _speak_system_tts_female(self, text):
        """Use system TTS commands for female voice"""
        try:
            import subprocess
            print(f"Using system TTS for female voice on platform: {self.platform}")
            if self.platform == "Windows":
                # Windows TTS with female voice
                print("Running Windows PowerShell TTS for female voice...")
                result = subprocess.run(['powershell', '-Command', f'Add-Type -AssemblyName System.Speech; $synth = New-Object System.Speech.Synthesis.SpeechSynthesizer; $voices = $synth.GetInstalledVoices(); if ($voices.Count -gt 1) {{ $synth.SelectVoice($voices[1].VoiceInfo.Name) }}; $synth.Speak("{text}")'], 
                             capture_output=True, timeout=15)
                print(f"Windows TTS female result: {result.returncode}")
            elif self.platform == "Darwin":  # macOS
                print("Running macOS say command for female voice...")
                result = subprocess.run(['say', '-v', 'Victoria', text], capture_output=True, timeout=15)
                print(f"macOS TTS female result: {result.returncode}")
            elif self.platform == "Linux":
                print("Running Linux espeak command for female voice...")
                result = subprocess.run(['espeak', '-v', 'en+f2', text], capture_output=True, timeout=15)
                print(f"Linux TTS female result: {result.returncode}")
        except Exception as e:
            print(f"Error in system TTS female: {e}")

    def _speak_system_tts_male(self, text):
        """Use system TTS commands for male voice"""
        try:
            import subprocess
            print(f"Using system TTS for male voice on platform: {self.platform}")
            if self.platform == "Windows":
                # Windows TTS with male voice
                print("Running Windows PowerShell TTS for male voice...")
                result = subprocess.run(['powershell', '-Command', f'Add-Type -AssemblyName System.Speech; $synth = New-Object System.Speech.Synthesis.SpeechSynthesizer; $voices = $synth.GetInstalledVoices(); $synth.SelectVoice($voices[0].VoiceInfo.Name); $synth.Speak("{text}")'], 
                             capture_output=True, timeout=15)
                print(f"Windows TTS male result: {result.returncode}")
            elif self.platform == "Darwin":  # macOS
                print("Running macOS say command for male voice...")
                result = subprocess.run(['say', '-v', 'Alex', text], capture_output=True, timeout=15)
                print(f"macOS TTS male result: {result.returncode}")
            elif self.platform == "Linux":
                print("Running Linux espeak command for male voice...")
                result = subprocess.run(['espeak', '-v', 'en+m2', text], capture_output=True, timeout=15)
                print(f"Linux TTS male result: {result.returncode}")
        except Exception as e:
            print(f"Error in system TTS male: {e}")

    def _speak_system_tts(self, text):
        """Use system TTS commands (default)"""
        try:
            import subprocess
            print(f"Using system TTS on platform: {self.platform}")
            if self.platform == "Windows":
                # Windows TTS
                print("Running Windows PowerShell TTS...")
                result = subprocess.run(['powershell', '-Command', f'Add-Type -AssemblyName System.Speech; (New-Object System.Speech.Synthesis.SpeechSynthesizer).Speak("{text}")'], 
                             capture_output=True, timeout=15)
                print(f"Windows TTS result: {result.returncode}")
            elif self.platform == "Darwin":  # macOS
                print("Running macOS say command...")
                result = subprocess.run(['say', text], capture_output=True, timeout=15)
                print(f"macOS TTS result: {result.returncode}")
            elif self.platform == "Linux":
                print("Running Linux espeak command...")
                result = subprocess.run(['espeak', text], capture_output=True, timeout=15)
                print(f"Linux TTS result: {result.returncode}")
        except Exception as e:
            print(f"Error in system TTS: {e}")

    def _speak_with_timeout(self, text):
        """Speak with timeout protection to prevent hanging"""
        print(f"Starting speech for text: '{text}'")
        try:
            # Simple approach: just call the speech method directly
            # The threading is already handled in speak_last_message
            self._speak_thread(text)
        except Exception as e:
            print(f"Error in speech: {e}")
            # Try system TTS as fallback
            try:
                print("Trying system TTS fallback...")
                self._speak_system_tts(text)
            except Exception as e2:
                print(f"Error in fallback TTS: {e2}")

    def stop_speech(self):
        """Stop any ongoing speech"""
        if self.tts_engine is None:
            return
        try:
            self.tts_engine.stop()
        except Exception as e:
            print(f"Error stopping speech: {e}")

    def on_thinking(self, instance, value):
        if value:
            self.thinking_start_time = time.time()
            self.start_thinking_animation()
        else:
            self.stop_thinking_animation()

    def build(self):
        Window.size = (1000, 700)
        self.title = "ASL Chat Assistant"

        self.root = Builder.load_string("""
BoxLayout:
    orientation: 'horizontal'
    padding: dp(10)
    spacing: dp(10)

    BoxLayout:
        orientation: 'vertical'
        size_hint: 0.4, 1
        spacing: dp(10)
        padding: dp(5)

        BoxLayout:
            orientation: 'vertical'
            size_hint: 1, 0.7
            padding: dp(5)

            Label:
                text: "ASL Landmark Visualization"
                bold: True
                font_size: dp(18)
                color: 0.2, 0.2, 0.2, 1
                size_hint_y: None
                height: dp(30)

            CameraWidget:
                id: camera_widget

            Label:
                text: app.prediction_text
                bold: True
                font_size: dp(16)
                color: 0, 0.5, 0, 1
                size_hint_y: None
                height: dp(30)



        BoxLayout:
            orientation: 'vertical'
            size_hint: 1, 0.3
            padding: dp(5)
            spacing: dp(5)

            Label:
                text: "Your Message"
                bold: True
                font_size: dp(18)
                color: 0.2, 0.2, 0.2, 1
                size_hint_y: None
                height: dp(30)

            BoxLayout:
                orientation: 'horizontal'
                size_hint_y: None
                height: dp(40)
                padding: dp(5)
                canvas.before:
                    Color:
                        rgba: 0.95, 0.95, 0.95, 1
                    RoundedRectangle:
                        pos: self.pos
                        size: self.size
                        radius: [dp(10),]

                TextInput:
                    id: sentence_input
                    text: app.sentence
                    font_size: dp(18)
                    color: 0.4, 0.4, 0.4, 1
                    text_size: self.width, None
                    halign: 'left'
                    valign: 'middle'
                    padding: dp(10), 0
                    multiline: False
                    on_text: app.on_text_input()
                    on_text_validate: app.send_message()
                    hint_text: "Type using ASL or keyboard..."
                    on_focus: app.on_text_focus()
                    cursor: (len(app.sentence), 0)

            BoxLayout:
                orientation: 'horizontal'
                size_hint_y: None
                height: dp(40)
                spacing: dp(10)

                Button:
                    text: "SPACE"
                    font_size: dp(16)
                    background_normal: ''
                    background_color: 0.9, 0.9, 0.9, 1
                    color: 0.2, 0.2, 0.2, 1
                    on_press: app.add_space()

                Button:
                    text: "BACKSPACE"
                    font_size: dp(16)
                    background_normal: ''
                    background_color: 0.9, 0.9, 0.9, 1
                    color: 0.8, 0.4, 0.2, 1
                    on_press: app.backspace()

                Button:
                    text: "CLEAR"
                    font_size: dp(16)
                    background_normal: ''
                    background_color: 0.9, 0.9, 0.9, 1
                    color: 0.8, 0.2, 0.2, 1
                    on_press: app.clear_sentence()

                Button:
                    text: "SEND"
                    font_size: dp(16)
                    background_normal: ''
                    background_color: 0.2, 0.6, 0.2, 1
                    color: 1, 1, 1, 1
                    on_press: app.send_message()

    BoxLayout:
        orientation: 'vertical'
        size_hint: 0.6, 1
        padding: dp(5)
        spacing: dp(5)

        BoxLayout:
            orientation: 'horizontal'
            size_hint_y: None
            height: dp(50)
            padding: dp(5)

            Label:
                text: "ASL Chat Assistant"
                bold: True
                font_size: dp(22)
                color: 0.2, 0.2, 0.2, 1

            Button:
                text: "Clear Chat"
                size_hint_x: None
                width: dp(100)
                background_normal: ''
                background_color: 0.8, 0.2, 0.2, 1
                color: 1, 1, 1, 1
                on_press: app.clear_chat()

            Button:
                text: "Speech ON" if app.speech_enabled else "Speech OFF"
                size_hint_x: None
                width: dp(100)
                background_normal: ''
                background_color: 0.2, 0.6, 0.2, 1
                color: 1, 1, 1, 1
                on_press: app.toggle_speech()

        BoxLayout:
            orientation: 'horizontal'
            size_hint: 1, 0.3
            spacing: dp(10)

            ASLCharacterWidget:
                id: asl_character

            BoxLayout:
                orientation: 'vertical'
                size_hint: 0.7, 1
                padding: dp(5)

        ScrollView:
            id: scroll_view
            scroll_type: ['bars', 'content']
            bar_width: dp(10)

            BoxLayout:
                id: chat_container
                orientation: 'vertical'
                size_hint_y: None
                height: self.minimum_height
                padding: dp(10)
                spacing: dp(10)

        BoxLayout:
            orientation: 'horizontal'
            size_hint_y: None
            height: dp(30) if app.thinking else 0
            opacity: 1 if app.thinking else 0

            Label:
                text: app.thinking_text
                font_size: dp(18)
                color: 0.5, 0.8, 1, 1
                padding: dp(20), 0
        """)

        self.camera = self.root.ids.camera_widget
        self.camera.app = self
        print(f"Camera widget connected to app: {self.camera.app}")
        self.chat_container = self.root.ids.chat_container
        self.scroll_view = self.root.ids.scroll_view
        self.sentence_input = self.root.ids.sentence_input
        self.asl_character = self.root.ids.asl_character
        print(f"Text input initialized: {self.sentence_input}")
        # Bind the sentence property to update text input
        self.bind(sentence=self.on_sentence_changed)
        self.response_queue = queue.Queue()
        
        # Focus the text input so pyautogui knows where to type
        Clock.schedule_once(self.focus_text_input, 1.0)

        Clock.schedule_interval(self.check_queue, 0.1)
        Clock.schedule_interval(self.process_speech_queue, 0.1)
        welcome_message = "Hello! I'm your ASL assistant. Start signing to build a message, then press SEND when you're ready."
        self.add_message("assistant", welcome_message, time.time())

        return self.root

    def on_stop(self):
        self.camera.on_stop()
        self.stop_thinking_animation()
        self.stop_speech() # Stop speech on app exit

    def add_message(self, sender, text, timestamp):
        time_str = time.strftime("%H:%M", time.localtime(timestamp))
        bubble = ChatBubble(
            text=text,
            sender=sender,
            timestamp=time_str
        )
        self.chat_container.add_widget(bubble)
        Clock.schedule_once(self.scroll_to_bottom, 0.1)

    def scroll_to_bottom(self, dt):
        self.scroll_view.scroll_y = 0

    def check_queue(self, dt):
        try:
            if not self.response_queue.empty():
                role, message = self.response_queue.get()
                if role == "assistant":
                    self.add_message("assistant", message, time.time())
                    # Store the last AI message for manual speech
                    self.last_ai_message = message
                    # Queue the AI response for speech (don't block the UI)
                    Clock.schedule_once(lambda dt: self.speak_ai_message(message), 0.5)
                elif role == "error":
                    self.add_message("system", message, time.time())
                self.thinking = False
        except Exception as e:
            print(f"Error processing queue: {e}")

    def add_space(self):
        """Add space to the current sentence"""
        self.sentence += " "
        # Add space to the camera widget's sentence as well
        if hasattr(self, 'camera') and self.camera:
            self.camera.sentence += " "
        # Update text input directly
        if hasattr(self, 'sentence_input'):
            self.sentence_input.text = self.sentence

    def backspace(self):
        if self.sentence:
            self.sentence = self.sentence[:-1]
        # Remove last character from the camera widget's sentence as well
        if hasattr(self, 'camera') and self.camera and self.camera.sentence:
            self.camera.sentence = self.camera.sentence[:-1]
        # Update text input directly
        if hasattr(self, 'sentence_input'):
            self.sentence_input.text = self.sentence

    def clear_sentence(self):
        
        self.sentence = ""
        # Clear the camera widget's sentence as well
        if hasattr(self, 'camera') and self.camera:
            self.camera.sentence = ""
        # Clear the text input
        if hasattr(self, 'sentence_input'):
            self.sentence_input.text = ""
        # Force update the prediction text
        self.prediction_text = "Prediction: -"

    def clear_chat(self):
        self.chat_container.clear_widgets()
        self.sentence = ""
        # Clear the camera widget's sentence as well
        if hasattr(self, 'camera') and self.camera:
            self.camera.sentence = ""
        # Clear the text input
        if hasattr(self, 'sentence_input'):
            self.sentence_input.text = ""
        self.prediction_text = "Prediction: -"
        self.add_message("assistant",
                        "Chat cleared. Start signing to build a new message.",
                        time.time())

    def send_message(self):
        if not self.sentence.strip():
            return

        # Store message before clearing
        message_text = self.sentence.strip()

        # Add to chat immediately
        self.add_message("user", message_text, time.time())

        # Automatically read the user's message (with delay to prevent interruption)
        Clock.schedule_once(lambda dt: self.speak_user_message(message_text), 0.2)

        # Clear input field immediately after sending
        self.sentence = ""
        # Clear the camera widget's sentence as well
        if hasattr(self, 'camera') and self.camera:
            self.camera.sentence = ""
        # Clear the text input
        if hasattr(self, 'sentence_input'):
            self.sentence_input.text = ""
        self.prediction_text = "Prediction: -"

        # Show thinking indicator
        self.thinking = True
        self.thinking_start_time = time.time()

        # Start response generation in background
        threading.Thread(
            target=generate_chat_response,
            args=(message_text, self.response_queue),
            daemon=True
        ).start()

    def on_text_input(self):
       
        # Update the sentence property with keyboard input
        input_text = self.sentence_input.text
        # Only update if it's different to prevent infinite loops
        if self.sentence != input_text:
            self.sentence = input_text
            # Also update camera widget's sentence to keep them in sync
            if hasattr(self, 'camera') and self.camera:
                self.camera.sentence = input_text

    def on_text_focus(self):
       
        # This ensures the text input is properly bound to the sentence property
        pass

    def update_text_input_from_asl(self, new_sentence):
       
        print(f"update_text_input_from_asl called with: {new_sentence}")
        print(f"Has sentence_input: {hasattr(self, 'sentence_input')}")
        if hasattr(self, 'sentence_input'):
            print(f"Current text input text: '{self.sentence_input.text}'")
            
            # Update the sentence property first
            self.sentence = new_sentence
            
            # Then update the text input directly
            self.sentence_input.text = new_sentence
            self.sentence_input.cursor = (len(new_sentence), 0)
            
            # Force the text input to refresh
            self.sentence_input.focus = False
            self.sentence_input.focus = True
            
            print(f"Updated text input from ASL: {new_sentence}")
        else:
            print("ERROR: sentence_input not found!")

    def force_text_input_update(self, new_sentence):
       
        if hasattr(self, 'sentence_input'):
            self.sentence_input.text = new_sentence
            self.sentence_input.cursor = (len(new_sentence), 0)
            print(f"Force updated text input: {new_sentence}")

    def speak_user_message(self, message):
        
        if not self.speech_enabled or not message.strip():
            return
        try:
            self.speech_queue.put(("female", message))
            print(f"Queued user message for speech: {message}")
        except Exception as e:
            print(f"Error queuing user speech: {e}")

    def speak_ai_message(self, message):
        
        if not self.speech_enabled or not message.strip():
            return
        try:
            self.speech_queue.put(("male", message))
            print(f"Queued AI message for speech: {message}")
            
            # Extract ASL signs from the message and start ASL character animation
            if hasattr(self, 'asl_character'):
                asl_signs = self.extract_asl_signs(message)
                if asl_signs:
                    self.asl_character.start_signing(asl_signs)
                else:
                    # If no ASL signs found, use the full message
                    self.asl_character.start_signing(message)
        except Exception as e:
            print(f"Error queuing AI speech: {e}")

    def extract_asl_signs(self, message):
       
        try:
            # Look for ASL signs in brackets
            import re
            asl_match = re.search(r'\[ASL:\s*(.*?)\]', message, re.IGNORECASE)
            if asl_match:
                asl_content = asl_match.group(1).strip()
                # Clean up the ASL content - remove parentheses and extra text
                asl_content = re.sub(r'\([^)]*\)', '', asl_content)  # Remove parentheses content
                asl_content = re.sub(r'\+', ' ', asl_content)  # Replace + with spaces
                asl_content = re.sub(r'\s+', ' ', asl_content)  # Clean up multiple spaces
                return asl_content.strip()
            return None
        except Exception as e:
            print(f"Error extracting ASL signs: {e}")
            return None

    def process_speech_queue(self, dt):
       
        try:
            if not self.speech_queue.empty() and self.current_speech is None:
                voice_type, message = self.speech_queue.get()
                print(f"Processing speech: {voice_type} voice for '{message}'")
                
                # Run speech in a separate thread to avoid blocking
                self.current_speech = threading.Thread(
                    target=self._speak_with_voice,
                    args=(voice_type, message),
                    daemon=True
                )
                self.current_speech.start()
        except Exception as e:
            print(f"Error processing speech queue: {e}")

    def _speak_with_voice(self, voice_type, message):
       
        try:
            with self.speech_lock:
                if voice_type == "female":
                    self._speak_female(message)
                elif voice_type == "male":
                    self._speak_male(message)
                    # Stop ASL animation when male speech ends
                    if hasattr(self, 'asl_character'):
                        self.asl_character.stop_signing()
                else:
                    self._speak_simple(message)
        except Exception as e:
            print(f"Error in speech with voice {voice_type}: {e}")
        finally:
            self.current_speech = None

    def speak_last_message(self):
        print(f"SPEAK button pressed. Message: '{self.last_ai_message}', Speech enabled: {self.speech_enabled}")
        if self.last_ai_message and self.speech_enabled:
            # Run speech in a completely separate thread with timeout
            speech_thread = threading.Thread(
                target=self._speak_with_timeout,
                args=(self.last_ai_message,),
                daemon=True
            )
            speech_thread.start()
            print("Speech thread started")
        elif not self.last_ai_message:
            print("No AI message to speak")
        elif not self.speech_enabled:
            print("Speech is disabled")

    def focus_text_input(self, dt):
        if hasattr(self, 'sentence_input'):
            self.sentence_input.focus = True
            print("Text input focused for pyautogui typing")

    def on_sentence_changed(self, instance, value):
        print(f"Sentence property changed to: '{value}'")
        if hasattr(self, 'sentence_input'):
            # Only update if the text input doesn't already have this value
            if self.sentence_input.text != value:
                self.sentence_input.text = value
                self.sentence_input.cursor = (len(value), 0)
                print(f"Updated text input from sentence property: {value}")

    def toggle_speech(self):
        self.speech_enabled = not self.speech_enabled
        if self.speech_enabled:
            print("Speech enabled")
        else:
            print("Speech disabled")




if __name__ == "__main__":
    ASLChatApp().run()