import cv2
import mediapipe as mp
import numpy as np
import os
import csv
from pathlib import Path
from tqdm import tqdm

mp_pose = mp.solutions.pose
SEQUENCE_LENGTH = 30

# Gesture label mapping from CSV
LABEL_MAP = {
    'Left Swipe': 0,
    'Right Swipe': 1,
    'Stop Gesture': 2,
    'Thumbs Down': 3,
    'Thumbs Up': 4
}

GESTURE_NAMES = {
    0: 'left_swipe',
    1: 'right_swipe',
    2: 'stop',
    3: 'thumbs_down',
    4: 'thumbs_up'
}

def extract_keypoints_from_frames(frame_dir):
    #Extract keypoints from a folder of PNG frames.
    frame_paths = sorted(Path(frame_dir).glob('*.png'))
    if not frame_paths:
        frame_paths = sorted(Path(frame_dir).glob('*.jpg'))
    
    keypoints = []
    with mp_pose.Pose(static_image_mode=True,
                      min_detection_confidence=0.3) as pose:
        for fp in frame_paths:
            frame = cv2.imread(str(fp))
            if frame is None:
                keypoints.append([[0.0] * 4] * 33)
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = pose.process(rgb)
            if result.pose_landmarks:
                lm = result.pose_landmarks.landmark
                frame_kp = [[l.x, l.y, l.z, l.visibility] for l in lm]
            else:
                frame_kp = [[0.0] * 4] * 33
            keypoints.append(frame_kp)
    
    return np.array(keypoints, dtype=np.float32)

def sample_or_pad(seq, length=SEQUENCE_LENGTH):
    T = len(seq)
    if T == 0:
        return np.zeros((length, 33, 4), dtype=np.float32)
    if T >= length:
        idxs = np.linspace(0, T - 1, length, dtype=int)
        return seq[idxs]
    pad = np.zeros((length - T, 33, 4), dtype=np.float32)
    return np.concatenate([seq, pad], axis=0)

def process_split(split, csv_path, data_dir, output_dir):
    #Process train or val split.
    # Read CSV to get folder to label mapping
    folder_to_label = {}
    with open(csv_path, 'r') as f:
        reader = csv.reader(f, delimiter=';')
        for row in reader:
            if len(row) < 3:
                continue
            folder_name = row[0].strip()
            label = int(row[2].strip())
            folder_to_label[folder_name] = label

    # Create output dirs
    for label_idx, gesture_name in GESTURE_NAMES.items():
        os.makedirs(os.path.join(output_dir, split, gesture_name), exist_ok=True)

    processed, skipped = 0, 0
    folders = list(Path(data_dir).iterdir())
    
    for folder in tqdm(folders, desc=f'Processing {split}'):
        folder_name = folder.name
        if folder_name not in folder_to_label:
            skipped += 1
            continue
        
        label = folder_to_label[folder_name]
        gesture_name = GESTURE_NAMES[label]
        
        out_path = os.path.join(output_dir, split, gesture_name, 
                                folder_name.replace(' ', '_') + '.npy')
        
        if os.path.exists(out_path):
            processed += 1
            continue
        
        seq = extract_keypoints_from_frames(folder)
        seq = sample_or_pad(seq)           # (30, 33, 4)
        
        # Pad to 75 landmarks to match model's expected input
        # model expects (30, 75, 4). pad missing hand landmarks with zeros
        padded = np.zeros((SEQUENCE_LENGTH, 75, 4), dtype=np.float32)
        padded[:, :33, :] = seq
        
        seq_flat = padded.reshape(SEQUENCE_LENGTH, -1)  # (30, 300)
        np.save(out_path, seq_flat)
        processed += 1

    print(f'{split}: processed={processed}, skipped={skipped}')

def main():
    base = 'data/gesture_finetune_raw'
    output = 'data/gesture_keypoints'

    process_split(
        split='train',
        csv_path=os.path.join(base, 'train.csv'),
        data_dir=os.path.join(base, 'train'),
        output_dir=output
    )
    process_split(
        split='val',
        csv_path=os.path.join(base, 'val.csv'),
        data_dir=os.path.join(base, 'val'),
        output_dir=output
    )

if __name__ == '__main__':
    main()