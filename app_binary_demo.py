
import streamlit as st
import cv2
import numpy as np
import mediapipe as mp
import tensorflow as tf
import winsound
import threading
import time
from collections import deque

# --- Configuration ---
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input, BatchNormalization, Masking, Bidirectional
import pyttsx3

MODEL_PATH = "binary_model_fold5.h5"
SEQUENCE_LENGTH = 90
NUM_FEATURES = 1440 # 1434 landmarks + 6 extra (EAR, MAR, Pose)
NUM_CLASSES = 2
CLASSES = ["Safe", "Dangerous"] # 0: Safe, 1: Dangerous
CONFIDENCE_THRESHOLD = 0.5 

# --- Sound Alert Logic ---
# Global flag or lock to prevent overlapping sounds
sound_lock = threading.Lock()

def play_beep():
    """Plays a beep sound in a separate thread."""
    if sound_lock.acquire(blocking=False):
        try:
            # Frequency 2500Hz, Duration 1000ms
            winsound.Beep(2500, 1000)
        finally:
            sound_lock.release()

def play_tts(text):
    """Plays TTS in a separate thread."""
    if sound_lock.acquire(blocking=False):
        try:
            engine = pyttsx3.init()
            # Optional: Set voice or rate here if needed
            engine.say(text)
            engine.runAndWait()
        except Exception as e:
            print(f"TTS Error: {e}")
        finally:
            sound_lock.release()

# --- Helper Functions for Features ---
LEFT_EYE = [33, 160, 158, 133, 153, 144] 
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

def calculate_ear(landmarks, indices):
    p1 = np.array([landmarks[indices[0]].x, landmarks[indices[0]].y])
    p2 = np.array([landmarks[indices[1]].x, landmarks[indices[1]].y])
    p3 = np.array([landmarks[indices[2]].x, landmarks[indices[2]].y])
    p4 = np.array([landmarks[indices[3]].x, landmarks[indices[3]].y])
    p5 = np.array([landmarks[indices[4]].x, landmarks[indices[4]].y])
    p6 = np.array([landmarks[indices[5]].x, landmarks[indices[5]].y])

    dist_p2_p6 = np.linalg.norm(p2 - p6)
    dist_p3_p5 = np.linalg.norm(p3 - p5)
    dist_p1_p4 = np.linalg.norm(p1 - p4)

    ear = (dist_p2_p6 + dist_p3_p5) / (2.0 * dist_p1_p4 + 1e-6)
    return ear

def calculate_mar(landmarks):
    p_left = np.array([landmarks[61].x, landmarks[61].y])
    p_right = np.array([landmarks[291].x, landmarks[291].y])
    
    p_u1 = np.array([landmarks[81].x, landmarks[81].y])
    p_l1 = np.array([landmarks[178].x, landmarks[178].y])
    
    p_u2 = np.array([landmarks[13].x, landmarks[13].y])
    p_l2 = np.array([landmarks[14].x, landmarks[14].y])
    
    p_u3 = np.array([landmarks[311].x, landmarks[311].y])
    p_l3 = np.array([landmarks[402].x, landmarks[402].y])
    
    d_v1 = np.linalg.norm(p_u1 - p_l1)
    d_v2 = np.linalg.norm(p_u2 - p_l2)
    d_v3 = np.linalg.norm(p_u3 - p_l3)
    d_hor = np.linalg.norm(p_left - p_right)
    
    mar = (d_v1 + d_v2 + d_v3) / (3.0 * d_hor + 1e-6)
    return mar

def get_head_pose(landmarks, img_w, img_h):
    model_points = np.array([
        (0.0, 0.0, 0.0),             # Nose tip
        (0.0, -330.0, -65.0),        # Chin
        (-225.0, 170.0, -135.0),     # Left eye left corner
        (225.0, 170.0, -135.0),      # Right eye right corner
        (-150.0, -150.0, -125.0),    # Left Mouth corner
        (150.0, -150.0, -125.0)      # Right mouth corner
    ])
    
    image_points = np.array([
        (landmarks[1].x * img_w, landmarks[1].y * img_h),
        (landmarks[152].x * img_w, landmarks[152].y * img_h),
        (landmarks[33].x * img_w, landmarks[33].y * img_h),
        (landmarks[263].x * img_w, landmarks[263].y * img_h),
        (landmarks[61].x * img_w, landmarks[61].y * img_h),
        (landmarks[291].x * img_w, landmarks[291].y * img_h)
    ], dtype="double")
    
    focal_length = img_w
    center = (img_w / 2, img_h / 2)
    camera_matrix = np.array([
        [focal_length, 0, center[0]],
        [0, focal_length, center[1]],
        [0, 0, 1]
    ], dtype="double")
    
    dist_coeffs = np.zeros((4, 1))
    
    success, rotation_vector, translation_vector = cv2.solvePnP(
        model_points, image_points, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
    )
    
    rmat, _ = cv2.Rodrigues(rotation_vector)
    angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)
    return angles[0], angles[1], angles[2]

# --- Model Loading ---
@st.cache_resource
def build_model():
    model = Sequential()
    model.add(Input(shape=(SEQUENCE_LENGTH, NUM_FEATURES)))
    model.add(BatchNormalization()) 
    model.add(Masking(mask_value=0.0))
    
    # CuDNN LSTM
    model.add(Bidirectional(LSTM(64, return_sequences=True)))
    model.add(Dropout(0.3))
    model.add(Bidirectional(LSTM(32, return_sequences=False)))
    model.add(Dropout(0.3))
    
    model.add(Dense(32, activation='relu'))
    model.add(Dense(NUM_CLASSES, activation='softmax')) # 2 Classes
    return model

@st.cache_resource
def load_model():
    try:
        # Build architecture manually to avoid config issues (like batch_shape mismatch)
        model = build_model()
        # Load weights only
        model.load_weights(MODEL_PATH)
        print("Model loaded successfully via load_weights")
        return model
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None

# --- Feature Extraction ---
class FeatureExtractor:
    def __init__(self):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

    def extract(self, frame):
        # MediaPipe requires RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb_frame.flags.writeable = False
        results = self.face_mesh.process(rgb_frame)
        
        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0].landmark
            
            # Extract 478 landmarks (x, y, z)
            # Flatten to 1D array of size 1434
            flat_landmarks = []
            for lm in landmarks:
                flat_landmarks.extend([lm.x, lm.y, lm.z]) # x, y, z sequentially

            # Extra Features
            h, w, c = frame.shape
            ear_left = calculate_ear(landmarks, LEFT_EYE)
            ear_right = calculate_ear(landmarks, RIGHT_EYE)
            mar = calculate_mar(landmarks)
            pitch, yaw, roll = get_head_pose(landmarks, w, h)
            
            # Combine all features (1434 + 6 = 1440)
            # Normalize pose by 180.0 as in training
            features = flat_landmarks + [ear_left, ear_right, mar, pitch/180.0, yaw/180.0, roll/180.0]
            
            return np.array(features)
            
        else:
            # Return zeros if no face detected
            return np.zeros(NUM_FEATURES)

# --- Main App ---
def main():
    st.set_page_config(page_title="Binary Drowsiness Detection", layout="wide")
    st.title("🚗 Binary Drowsiness Detection (Safe vs Dangerous)")
    
    col1, col2 = st.columns([2, 1])
    
    with col2:
        st.subheader("Status Check")
        status_text = st.empty()
        meter = st.progress(0)
        start_button = st.button("Start Camera", key="start_btn")
        stop_button = st.button("Stop Camera", key="stop_btn")

    with col1:
        st.subheader("Live Camera Feed")
        frame_placeholder = st.empty()

    # Initialize components
    model = load_model()
    if not model:
        st.stop()
        
    extractor = FeatureExtractor()
    
    # Session state for control
    if "run_camera" not in st.session_state:
        st.session_state.run_camera = False

    if start_button:
        st.session_state.run_camera = True
    if stop_button:
        st.session_state.run_camera = False

    # Main Loop
    if st.session_state.run_camera:
        cap = cv2.VideoCapture(0) # 0 is usually default webcam
        
        if not cap.isOpened():
            st.error("Cannot open camera.")
            return

        # Buffer for sequence length
        sequence_buffer = deque(maxlen=SEQUENCE_LENGTH)
        
        while st.session_state.run_camera:
            ret, frame = cap.read()
            if not ret:
                st.warning("Failed to capture frame.")
                break
                
            # Flip frame for mirror effect (optional but intuitive)
            frame = cv2.flip(frame, 1)
            
            # 1. Extract Features
            features = extractor.extract(frame)
            sequence_buffer.append(features)
            
            # 2. Prediction
            label = "Waiting for data..."
            color = (255, 255, 255) # White
            prob_dangerous = 0.0
            
            if len(sequence_buffer) == SEQUENCE_LENGTH:
                # Prepare input shape: (1, 90, 1440)
                input_data = np.array(sequence_buffer).reshape(1, SEQUENCE_LENGTH, NUM_FEATURES)
                
                prediction = model.predict(input_data, verbose=0)
                # Prediction shape (1, 2)
                # Class 0: Safe, Class 1: Dangerous
                probs = prediction[0]
                safe_prob = probs[0]
                dangerous_prob = probs[1]
                
                prob_dangerous = dangerous_prob
                
                if dangerous_prob > safe_prob:
                    label = "DANGEROUS! ⚠️"
                    color = (0, 0, 255) # Red
                    # Play TTS Alert
                    threading.Thread(target=play_tts, args=("Cảnh báo! Nguy hiểm!",), daemon=True).start()
                else:
                    label = "Safe ✅"
                    color = (0, 255, 0) # Green
            
            # 3. Visualization
            cv2.putText(frame, label, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, color, 3)
            
            # Show Feed
            # Convert BGR to RGB for Streamlit
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_placeholder.image(frame_rgb, channels="RGB")
            
            # Update Status UI
            status_text.markdown(f"**Prediction:** {label}")
            meter.progress(min(float(prob_dangerous), 1.0))
            
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
