import cv2
import os
import numpy as np
import random

def adjust_gamma(image, gamma=1.0):
    invGamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** invGamma) * 255
        for i in np.arange(0, 256)]).astype("uint8")
    return cv2.LUT(image, table)

def rotate_image(image, angle):
    image_center = tuple(np.array(image.shape[1::-1]) / 2)
    rot_mat = cv2.getRotationMatrix2D(image_center, angle, 1.0)
    result = cv2.warpAffine(image, rot_mat, image.shape[1::-1], flags=cv2.INTER_LINEAR)
    return result

def augment_video(input_path, output_path, mode="dark"):
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print(f"Error opening video: {input_path}")
        return

    # Get video properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    fourcc = cv2.VideoWriter_fourcc(*'XVID') # XVID for .avi

    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()

    if not frames:
        return

    # Process based on mode
    if mode == "dark":
        for frame in frames:
            # Apply gamma correction to darken
            gamma = 0.5 
            augmented_frame = adjust_gamma(frame, gamma=gamma)
            out.write(augmented_frame)
            
    elif mode == "flip":
        for frame in frames:
            # Horizontal flip
            augmented_frame = cv2.flip(frame, 1)
            out.write(augmented_frame)
            
    elif mode == "rot":
        # Random angle between -15 and 15 once per video or per frame?
        # Usually per video to simulate fixed camera angle or head tilt.
        angle = random.uniform(-15, 15)
        for frame in frames:
            augmented_frame = rotate_image(frame, angle)
            out.write(augmented_frame)
            
    elif mode == "fast":
        # Speed up by 1.3x -> dropping frames
        # New length = Old length / 1.3
        # We take frames at indices: 0, 1.3, 2.6...
        speed_factor = 1.3
        indices = np.arange(0, len(frames), speed_factor)
        for i in indices:
            idx = int(i)
            if idx < len(frames):
                out.write(frames[idx])
    
    out.release()
    # print(f"Generated: {output_path}")

def process_dataset(root_dir):
    # Existing logic for Dark/Flip + NEW logic for Rot/Fast
    # Classes: 0_Normal, 1_Talking, 2_Drowsy, 3_Warning
    
    # 1. Standard Enhancements (Old logic preserved/refined?)
    # Old logic: Normal/Talking/Drowsy -> Dark; Warning -> Flip
    # New logic: ADD Rot and Fast for ALL classes.
    
    classes = ["0_Normal", "1_Talking", "2_Drowsy", "3_Warning"]
    
    # Define primary augmentations (Historic)
    primary_augment = {
        "0_Normal": "dark",
        "1_Talking": "dark",
        "2_Drowsy": "dark",
        "3_Warning": "flip"
    }

    print("Starting augmentation process...")

    for class_folder in classes:
        folder_path = os.path.join(root_dir, class_folder)
        if not os.path.exists(folder_path):
            print(f"Skipping {class_folder} (not found)")
            continue

        print(f"Processing folder: {class_folder}")
        
        files = os.listdir(folder_path)
        for filename in files:
            # Skip valid video files only
            if not (filename.lower().endswith(('.avi', '.mp4'))):
                continue
            
            # Skip already augmented files to avoid re-augmenting augmented ones
            if any(x in filename for x in ["_Dark", "_Flip", "_Rot", "_Fast"]):
                continue

            name, ext = os.path.splitext(filename)
            input_path = os.path.join(folder_path, filename)
            
            # --- 1. Primary Augmentation (Old Request) ---
            # Maintain this if user wants to keep the old Dark/Flip logic
            primary_mode = primary_augment.get(class_folder, "dark")
            suffix_primary = "_Dark" if primary_mode == "dark" else "_Flip"
            out_primary = os.path.join(folder_path, f"{name}{suffix_primary}.avi")
            
            if not os.path.exists(out_primary):
                augment_video(input_path, out_primary, mode=primary_mode)

            # --- 2. New Augmentation: Rotation ---
            out_rot = os.path.join(folder_path, f"{name}_Rot.avi")
            if not os.path.exists(out_rot):
                augment_video(input_path, out_rot, mode="rot")
                
            # --- 3. New Augmentation: Fast Speed ---
            out_fast = os.path.join(folder_path, f"{name}_Fast.avi")
            if not os.path.exists(out_fast):
                augment_video(input_path, out_fast, mode="fast")

    print("Augmentation complete.")

if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    process_dataset(current_dir)
