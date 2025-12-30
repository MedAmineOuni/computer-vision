"""
Reorganizes LeapGestRecog dataset into a flat structure for training.
"""
import os
import shutil

SOURCE_DIR = "leapGestRecog"
OUTPUT_DIR = "data/gestures"

# Class mapping
CLASSES = {
    "01_palm": "palm",
    "02_l": "l_shape",
    "03_fist": "fist",
    "04_fist_moved": "fist_moved",
    "05_thumb": "thumb",
    "06_index": "index",
    "07_ok": "ok",
    "08_palm_moved": "palm_moved",
    "09_c": "c_shape",
    "10_down": "down"
}

def prepare_dataset():
    # Create output directories
    for class_name in CLASSES.values():
        os.makedirs(os.path.join(OUTPUT_DIR, class_name), exist_ok=True)
    
    # Copy images from all subject folders (00-09)
    img_count = 0
    for subject_folder in os.listdir(SOURCE_DIR):
        subject_path = os.path.join(SOURCE_DIR, subject_folder)
        if not os.path.isdir(subject_path):
            continue
            
        for gesture_folder in os.listdir(subject_path):
            if gesture_folder not in CLASSES:
                continue
                
            src_folder = os.path.join(subject_path, gesture_folder)
            dst_folder = os.path.join(OUTPUT_DIR, CLASSES[gesture_folder])
            
            for img_file in os.listdir(src_folder):
                src_path = os.path.join(src_folder, img_file)
                # Rename to avoid duplicates
                new_name = f"{subject_folder}_{img_file}"
                dst_path = os.path.join(dst_folder, new_name)
                shutil.copy2(src_path, dst_path)
                img_count += 1
    
    print(f"Dataset prepared: {img_count} images copied to {OUTPUT_DIR}")
    print(f"Classes: {list(CLASSES.values())}")

if __name__ == "__main__":
    prepare_dataset()
