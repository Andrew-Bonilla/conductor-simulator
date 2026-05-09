import cv2
import numpy as np
import torch
import torch.nn as nn
import mediapipe as mp
from collections import deque
import sys
import time
import random
import threading
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'scripts', 'multistream'))
from model_multistream import MultiStreamGestureLSTM
from audio_engine import OrchestraEngine

_HERE = os.path.dirname(__file__)

DEVICE = 'cpu'
SEQUENCE_LENGTH = 30
CONFIDENCE_THRESHOLD = 0.6
GESTURE_COOLDOWN = 1.0

GESTURE_NAMES = ['left_swipe', 'right_swipe', 'stop', 'thumbs_down', 'thumbs_up']
GESTURE_COLORS = {
    'left_swipe':  (255, 100, 0),
    'right_swipe': (0, 100, 255),
    'stop':        (0, 0, 200),
    'thumbs_down': (0, 200, 200),
    'thumbs_up':   (0, 220, 0),
    'waiting...':  (100, 100, 100),
}
GESTURE_SYMBOLS = {
    'left_swipe':  '<< SWIPE LEFT',
    'right_swipe': 'SWIPE RIGHT >>',
    'stop':        'STOP!',
    'thumbs_down': 'THUMBS DOWN',
    'thumbs_up':   'THUMBS UP',
}

POSE_CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (24, 26), (26, 28)
]

# Load Model
print("Loading model...")
model = MultiStreamGestureLSTM(num_classes=5)
model.classifier = nn.Linear(128, 5)
model.load_state_dict(torch.load(os.path.join(_HERE, 'finetuned_gesture_holistic.pt'), map_location='cpu'))
model.eval()
print("Model loaded.")

# MediaPipe
BaseOptions = mp.tasks.BaseOptions
PoseLandmarker = mp.tasks.vision.PoseLandmarker
PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

pose_options = PoseLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=os.path.join(_HERE, 'pose_landmarker.task')),
    running_mode=VisionRunningMode.IMAGE
)
hand_options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=os.path.join(_HERE, 'hand_landmarker.task')),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=2
)

# Landmark Extraction 
def extract_landmarks(frame, pose_landmarker, hand_landmarker):
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)

    pose_result = pose_landmarker.detect(mp_image)
    pose_lms_raw = None
    if pose_result.pose_landmarks:
        pose_lms_raw = pose_result.pose_landmarks[0]
        pose_kp = [[l.x, l.y, l.z, l.visibility] for l in pose_lms_raw]
    else:
        pose_kp = [[0.0] * 4] * 33

    hand_result = hand_landmarker.detect(mp_image)
    left_kp  = [[0.0] * 4] * 21
    right_kp = [[0.0] * 4] * 21
    if hand_result.hand_landmarks:
        for i, handedness in enumerate(hand_result.handedness):
            label = handedness[0].category_name
            kp = [[l.x, l.y, l.z, 1.0] for l in hand_result.hand_landmarks[i]]
            if label == 'Left':
                left_kp = kp
            else:
                right_kp = kp

    combined = np.array(pose_kp + left_kp + right_kp, dtype=np.float32)
    return combined, pose_lms_raw, hand_result

def predict_gesture(frame_buffer):
    seq = np.array(frame_buffer, dtype=np.float32)
    seq_flat = seq.reshape(SEQUENCE_LENGTH, -1)
    x = torch.tensor(seq_flat, dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)
        conf, pred = probs.max(dim=1)
    return GESTURE_NAMES[pred.item()], conf.item()

# Skeleton Drawing
def draw_skeleton(frame, pose_landmarks, hand_result, color=(0, 255, 0)):
    h, w = frame.shape[:2]
    if pose_landmarks:
        for a, b in POSE_CONNECTIONS:
            if a < len(pose_landmarks) and b < len(pose_landmarks):
                if pose_landmarks[a].visibility > 0.3 and pose_landmarks[b].visibility > 0.3:
                    ax = w - int(pose_landmarks[a].x * w)  # flipped
                    ay = int(pose_landmarks[a].y * h)
                    bx = w - int(pose_landmarks[b].x * w)  # flipped
                    by = int(pose_landmarks[b].y * h)
                    cv2.line(frame, (ax, ay), (bx, by), color, 2)
        for lm in pose_landmarks:
            if lm.visibility > 0.3:
                cx = w - int(lm.x * w)  # flipped
                cy = int(lm.y * h)
                cv2.circle(frame, (cx, cy), 4, (255, 255, 255), -1)
                cv2.circle(frame, (cx, cy), 4, color, 1)
    if hand_result and hand_result.hand_landmarks:
        for hand_lms in hand_result.hand_landmarks:
            for lm in hand_lms:
                cx = w - int(lm.x * w)  # flipped
                cy = int(lm.y * h)
                cv2.circle(frame, (cx, cy), 3, (255, 200, 0), -1)

# Game Ball Class
class Ball:
    def __init__(self, w, h):
        self.gesture = random.choice(GESTURE_NAMES)
        self.radius = 45
        self.color = GESTURE_COLORS[self.gesture]
        self.alive = True
        self.hit = False
        self.hit_timer = 0
        self.miss = False
        self.miss_timer = 0
        self.h = h
        self.w = w
        self.speed = random.randint(3, 6)
        self.y = 0

        # Spawn position based on gesture
        if self.gesture == 'right_swipe':
            self.x = random.randint(w // 2 + 50, w - 80)
        elif self.gesture == 'left_swipe':
            self.x = random.randint(80, w // 2 - 50)
        else:
            self.x = random.randint(80, w - 80)

    def update(self):
        if self.alive and not self.hit:
            self.y += self.speed
            if self.y > self.h - 100:
                self.miss = True
                self.alive = False
                self.miss_timer = 20
        if self.hit_timer > 0:
            self.hit_timer -= 1
        if self.miss_timer > 0:
            self.miss_timer -= 1

    def draw(self, frame):
        if self.alive:
            # Ball
            cv2.circle(frame, (self.x, self.y), self.radius, self.color, -1)
            cv2.circle(frame, (self.x, self.y), self.radius, (255, 255, 255), 2)
            # Gesture label
            symbol = GESTURE_SYMBOLS[self.gesture]
            font_scale = 0.45
            text_size = cv2.getTextSize(symbol, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)[0]
            tx = self.x - text_size[0] // 2
            ty = self.y + text_size[1] // 2
            cv2.putText(frame, symbol, (tx, ty),
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 1)

        if self.hit_timer > 0:
            # Explosion effect
            radius = self.radius + (20 - self.hit_timer) * 3
            alpha_val = self.hit_timer / 20.0
            overlay = frame.copy()
            cv2.circle(overlay, (self.x, self.y), radius, self.color, -1)
            cv2.addWeighted(overlay, alpha_val * 0.5, frame, 1 - alpha_val * 0.5, 0, frame)
            cv2.putText(frame, 'HIT!', (self.x - 20, self.y),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 100), 2)

        if self.miss_timer > 0:
            cv2.putText(frame, 'MISS', (self.x - 25, self.h - 110),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

# Main Game Loop
def main():
    print("Initializing orchestra...")
    engine = OrchestraEngine(os.path.join(_HERE, 'orchestra.mid'), os.path.join(_HERE, 'orchestra.sf2'))
    print("Orchestra started!")

    cap = cv2.VideoCapture(0)
    ret, frame = cap.read()
    h, w = frame.shape[:2]

    frame_buffer = deque(maxlen=SEQUENCE_LENGTH)
    current_gesture = "waiting..."
    confidence = 0.0
    frame_count = 0
    last_gesture_time = 0

    # Game state
    balls = []
    score = 0
    misses = 0
    spawn_timer = 0
    SPAWN_INTERVAL = 90  # frames between ball spawns
    flash_frames = 0
    flash_color = (255, 255, 255)
    flash_hit = False

    print("Game started! Press Q to quit.")

    with PoseLandmarker.create_from_options(pose_options) as pose_lm, \
         HandLandmarker.create_from_options(hand_options) as hand_lm:

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # Extract landmarks from UNFLIPPED frame
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            landmarks, pose_lms_raw, hand_result = extract_landmarks(rgb, pose_lm, hand_lm)
            frame_buffer.append(landmarks)

            # NOW flip for display
            frame = cv2.flip(frame, 1)

            # Draw skeleton on flipped frame (skeleton position will be mirrored but that's fine visually)
            skel_color = GESTURE_COLORS.get(current_gesture, (0, 255, 0))
            draw_skeleton(frame, pose_lms_raw, hand_result, color=skel_color)

            # Predict gesture
            detected_gesture = None
            if len(frame_buffer) == SEQUENCE_LENGTH and frame_count % 10 == 0:
                gesture, conf = predict_gesture(frame_buffer)
                now = time.time()
                if conf >= CONFIDENCE_THRESHOLD and (now - last_gesture_time) > GESTURE_COOLDOWN:
                    current_gesture = gesture
                    confidence = conf
                    detected_gesture = gesture
                    last_gesture_time = now
                elif conf < CONFIDENCE_THRESHOLD:
                    current_gesture = "waiting..."
                    confidence = 0.0

            # Spawn balls
            spawn_timer += 1
            if spawn_timer >= SPAWN_INTERVAL:
                balls.append(Ball(w, h))
                spawn_timer = 0

            # Check gesture against balls
            if detected_gesture:
                for ball in balls:
                    if ball.alive and ball.gesture == detected_gesture:
                        ball.alive = False
                        ball.hit = True
                        ball.hit_timer = 20
                        score += 1
                        flash_hit = True
                        flash_color = GESTURE_COLORS[detected_gesture]
                        flash_frames = 8
                        # Music response
                        if detected_gesture == 'right_swipe':
                            engine.increase_tempo(0.3)
                        elif detected_gesture == 'left_swipe':
                            engine.decrease_tempo(0.3)
                        elif detected_gesture == 'thumbs_up':
                            engine.increase_volume(0.2)
                        elif detected_gesture == 'thumbs_down':
                            engine.decrease_volume(0.2)
                        elif detected_gesture == 'stop':
                            engine.silence()
                        break  # only hit one ball per gesture

            # Update balls
            for ball in balls:
                ball.update()
                if ball.miss and ball.miss_timer == 19:
                    misses += 1
                    engine.decrease_volume(0.1)  # miss penalty

            # Remove dead balls with no timers
            balls = [b for b in balls if b.alive or b.hit_timer > 0 or b.miss_timer > 0]

            # Screen flash
            if flash_frames > 0:
                overlay = frame.copy()
                cv2.rectangle(overlay, (0, 0), (w, h), flash_color, -1)
                cv2.addWeighted(overlay, 0.15 * (flash_frames / 8), frame,
                                1 - 0.15 * (flash_frames / 8), 0, frame)
                flash_frames -= 1

            # Draw balls
            for ball in balls:
                ball.draw(frame)

            # HUD

            # Top bar
            cv2.rectangle(frame, (0, 0), (w, 50), (20, 20, 20), -1)
            cv2.putText(frame, 'Conductor Simulator',
                        (w//2 - 150, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)

            # Score
            cv2.putText(frame, f"Score: {score}",
                        (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 100), 2)
            cv2.putText(frame, f"Misses: {misses}",
                        (w - 150, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

            # Audio state
            cv2.rectangle(frame, (0, 55), (200, 120), (30, 30, 30), -1)
            cv2.putText(frame, f"Tempo:  {engine.tempo_scale:.2f}x",
                        (8, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            cv2.putText(frame, f"Volume: {engine.volume:.0%}",
                        (8, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            cv2.putText(frame, f"Time:   {engine.current_time:.0f}s",
                        (8, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

            # Current gesture
            g_color = GESTURE_COLORS.get(current_gesture, (200, 200, 200))
            cv2.rectangle(frame, (0, h - 70), (w, h), (0, 0, 0), -1)
            cv2.putText(frame,
                        f"Detected: {current_gesture.replace('_', ' ').upper()}  ({confidence:.0%})",
                        (10, h - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, g_color, 2)

            # Buffer
            cv2.putText(frame, f"Buffer: {len(frame_buffer)}/{SEQUENCE_LENGTH}",
                        (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)

            cv2.imshow('Conductor Simulator', frame)
            frame_count += 1

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()
    engine.stop()
    print(f"\nGame Over! Score: {score} | Misses: {misses}")

if __name__ == '__main__':
    main()