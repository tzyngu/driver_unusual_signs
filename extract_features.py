import cv2
import mediapipe as mp
import numpy as np
import os
from tqdm import tqdm

def extract_features(data_root="Data_Final", output_root="Data_Features"):
    # Initialize MediaPipe Face Mesh
    mp_face_mesh = mp.solutions.face_mesh
    
    # Configure FaceMesh: refine_landmarks=True for 478 landmarks
    # static_image_mode=False for video stream (uses previous frame to track)
    face_mesh = mp_face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    # Walk through the directory struct
    # We expect data_root -> Class Folders -> Video Files
    
    # First, gather all files to process for a total count for tqdm
    files_to_process = []
    
    # We want to support the user's structure. If Data_Final is not found, check root folders directly.
    # Based on previous context, the folders might be in root (0_Normal, etc.)
    # Let's adjust logic to handle both cases or assume root if Data_Final matches.
    
    if not os.path.exists(data_root):
        # Fallback: check if subfolders exist in current directory
        # If so, treat current dir as root, but we need to be careful not to scan unrelated folders.
        # User defined structure: 0_Normal, 1_Talking, 2_Drowsy, 3_Warning
        target_classes = ["0_Normal", "1_Talking", "2_Drowsy", "3_Warning"]
        root_scanned = "."
        valid_root = False
        for c in target_classes:
            if os.path.exists(c):
                valid_root = True
                break
        
        if valid_root:
            print(f"'{data_root}' not found. Scanning root directory for class folders...")
            data_root = "." 
        else:
            print(f"Error: Data directory '{data_root}' not found.")
            return

    for root, dirs, files in os.walk(data_root):
        for file in files:
            if file.lower().endswith(('.avi', '.mp4')):
                # Check if it belongs to one of our classes
                # (Simple check: parent folder name)
                parent_folder = os.path.basename(root)
                # Filter to only known classes if running from root to avoid scanning irrelevant stuff
                if data_root == "." and parent_folder not in ["0_Normal", "1_Talking", "2_Drowsy", "3_Warning"]:
                    continue
                    
                input_path = os.path.join(root, file)
                
                # Construct output path
                rel_path = os.path.relpath(input_path, data_root)
                output_path_npy = os.path.join(output_root, os.path.splitext(rel_path)[0] + ".npy")
                
                # Skip if exists? User didn't specify, but good practice.
                # But maybe they want to overwrite. Let's process everything to be safe or maybe check.
                # For now, let's overwrite to ensure fresh features.
                
                files_to_process.append((input_path, output_path_npy))

    print(f"Found {len(files_to_process)} videos to process.")
    
    # Progress bar
    # Define Eye Landmark Indices (MediaPipe)
    LEFT_EYE = [33, 160, 158, 133, 153, 144] 
    RIGHT_EYE = [362, 385, 387, 263, 373, 380]
    
    # Define Mouth Landmark Indices (Simple set for MAR)
    MOUTH_INDICES = [61, 291, 13, 14, 81, 178, 311, 402] 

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

    # --- MAIN FILTERING & PROCESSING LOOP ---
    
    # Filter 2: Only Augmented Videos (Complementary Run)
    filtered_files = []
    for input_p, output_p in files_to_process:
        fname = os.path.basename(input_p)
        # Check if it IS an augmented file
        # We process it if it has one of the suffixes
        if any(x in fname for x in ["_Dark", "_Flip", "_Rot", "_Fast", "_Light"]):
             filtered_files.append((input_p, output_p))
        # Else it's an original, skip it (already done)
    
    print(f"Augmented videos found: {len(filtered_files)} (Processing only these)")

    SEQUENCE_LENGTH = 90
    STEP_SIZE = 90

    for input_path, output_base_path in tqdm(filtered_files, desc="Extracting Features", unit="video"):
        
        # Determine output base name (without .npy)
        base_dir = os.path.dirname(output_base_path)
        base_name = os.path.splitext(os.path.basename(output_base_path))[0]
        os.makedirs(base_dir, exist_ok=True)

        # Check if output already exists (Resume capability)
        possible_outputs = [
            os.path.join(base_dir, f"{base_name}_mid.npy"),
            os.path.join(base_dir, f"{base_name}_pad.npy"),
            os.path.join(base_dir, f"{base_name}_part0.npy")
        ]
        if any(os.path.exists(p) for p in possible_outputs):
            # Already processed
            continue
        
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            print(f"Error opening {input_path}")
            continue
        
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        video_features = []
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb_frame.flags.writeable = False
            results = face_mesh.process(rgb_frame)
            
            # [Landmarks (1434)] + [EAR_L, EAR_R (2)] + [MAR (1)] + [Pose (3)] = 1440
            
            if results.multi_face_landmarks:
                landmarks = results.multi_face_landmarks[0].landmark
                
                flat_landmarks = []
                for lm in landmarks:
                    flat_landmarks.extend([lm.x, lm.y, lm.z])
                
                ear_left = calculate_ear(landmarks, LEFT_EYE)
                ear_right = calculate_ear(landmarks, RIGHT_EYE)
                mar = calculate_mar(landmarks)
                pitch, yaw, roll = get_head_pose(landmarks, w, h)
                
                # Normalize Pose /180.0
                frame_features = flat_landmarks + [ear_left, ear_right, mar, pitch/180.0, yaw/180.0, roll/180.0]
            else:
                frame_features = [0.0] * 1440
                
            video_features.append(frame_features)
            
        cap.release()
        
        if not video_features:
            continue

        np_features = np.array(video_features, dtype=np.float32)
        total_frames = np_features.shape[0]
        
        # --- LOGIC 2 & 3: SPLIT / CROP / PAD ---
        
        save_ops = [] # List of (suffix, data_chunk)
        
        if total_frames >= 180:
            # Sliding Window
            # 0-90, 90-180, 180-270...
            # Until we run out of full 90 blocks
            num_chunks = total_frames // SEQUENCE_LENGTH 
            # Note: User said step=90 (non-overlapping)
            
            for i in range(num_chunks):
                start = i * SEQUENCE_LENGTH
                end = start + SEQUENCE_LENGTH
                chunk = np_features[start:end]
                save_ops.append((f"_part{i}", chunk))
                
        elif total_frames >= 90: # 90 <= frames < 180
            # Center Crop
            start = (total_frames - SEQUENCE_LENGTH) // 2
            end = start + SEQUENCE_LENGTH
            chunk = np_features[start:end]
            save_ops.append(("_mid", chunk))
            
        else: # frames < 90
            # Zero Padding
            padding = np.zeros((SEQUENCE_LENGTH - total_frames, 1440), dtype=np.float32)
            chunk = np.vstack((np_features, padding))
            save_ops.append(("_pad", chunk))
            
        # Execute Saves
        for suffix, data_chunk in save_ops:
            final_path = os.path.join(base_dir, f"{base_name}{suffix}.npy")
            np.save(final_path, data_chunk)
            
    face_mesh.close()
    print("Feature extraction (Demo Optimized) complete.")

if __name__ == "__main__":
    # Check if we should run on "Data_Final" or root
    # Adjust as per user environment
    extract_features(data_root="Data_Final", output_root="Data_Features")
