# Conducting Simulator Using Deep Learning

A real-time gesture-controlled orchestra system. Wave your arms in front of a webcam and control the tempo and volume of a live orchestral rendering of Beethoven's 5th Symphony using deep learning.

**95.9% test accuracy** on 5 gesture classes, running in real time on CPU.

---

## Demo

Five gestures control the orchestra in real time:

| Gesture | Effect |
|---|---|
| Left swipe | Decrease tempo |
| Right swipe | Increase tempo |
| Stop | Silence orchestra |
| Thumbs down | Decrease volume |
| Thumbs up | Increase volume |

---

## How It Works

1. **Webcam** captures live frames at 30 fps
2. **MediaPipe Holistic** extracts 75 body and hand landmarks per frame (33 pose + 21 left hand + 21 right hand)
3. A **30-frame rolling buffer** feeds into a multi-stream BiLSTM model every 10 frames
4. The predicted gesture triggers a **real-time audio change** via FluidSynth

### Model Architecture

A multi-stream bidirectional LSTM processes each body region through its own parallel stream:

- **Pose stream** — 33 landmarks, hidden=128, output=256
- **Left hand stream** — 21 landmarks, hidden=64, output=128
- **Right hand stream** — 21 landmarks, hidden=64, output=128

Outputs are attention-pooled across 30 frames, concatenated to 512-dim, compressed through a fusion MLP to 128-dim, then classified.

### Transfer Learning

The model is pretrained on the [ASL Citizen dataset](https://www.microsoft.com/en-us/research/project/asl-citizen/) (100 ASL sign classes, 3,544 training samples) achieving **99.8% validation accuracy**, then fine-tuned on a 5-class gesture dataset (663 training samples) achieving **95.9% test accuracy** — a **+6.1% improvement** over training from scratch (89.8%).

---

## Installation

### Requirements

- Python 3.9+
- macOS with Homebrew
- A webcam

### 1. Install system dependencies

```bash
brew install sdl2 sdl2_image sdl2_mixer sdl2_ttf fluid-synth
```

### 2. Clone the repo and create a virtual environment

```bash
git clone https://github.com/YOUR_USERNAME/conductor-simulator.git
cd conductor-simulator
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Python dependencies

```bash
pip install torch torchvision mediapipe opencv-python numpy \
            pretty_midi pygame pyfluidsynth
```

### 4. Download the SoundFont

This is the only file too large for GitHub (141MB). Download it and place it in `demo/`:

```bash
curl -L -o demo/orchestra.sf2 "https://github.com/urish/cinto/raw/master/media/FluidR3%20GM.sf2"
```

Everything else — model weights, MediaPipe task files, and the MIDI file — is already included in the repo inside `demo/`.

---

## Running the Demo

```bash
cd demo
python3 conductor_simulator.py
```

Make sure your upper body and both hands are visible in the frame. Hold each gesture for about one second. Press **Q** to quit.

---

## Reproducing Training

All training scripts are in `scripts/`. Run everything from the repo root.

### 1. Pretrain on ASL Citizen

Download the [ASL Citizen dataset](https://www.kaggle.com/datasets/nguyenchitinh/asl-citizen) (pre-extracted MediaPipe keypoints) from Kaggle and place in `data/asl_citizen/`.

```bash
python scripts/multistream/train_multistream.py
```

Produces `checkpoints/multistream/best_model.pt` — 99.8% validation accuracy.

### 2. Extract gesture keypoints

Download the [gesture recognition dataset](https://www.kaggle.com/datasets/imsparsh/gesture-recognition) from Kaggle and place raw videos in `data/gesture_finetune_raw/`.

```bash
python scripts/extract_keypoints_gesture_holistic.py
```

Produces `data/gesture_keypoints_holistic/{train,val,test}/`.

### 3. Fine-tune on gesture data

```bash
python scripts/multistream/finetune_gesture_holistic.py
```

Produces `checkpoints/multistream/finetuned_gesture_holistic.pt` — 95.9% test accuracy.

### 4. Run ablation (optional)

```bash
python scripts/multistream/train_gesture_scratch.py
```

Trains from scratch without ASL pretraining — 89.8% test accuracy, confirming the +6.1% transfer learning gain.

---

## Results

| Model | Approach | Test Accuracy |
|---|---|---|
| Multi-stream BiLSTM | ASL pretrain + fine-tune (Holistic) | **95.9%** |
| Multi-stream BiLSTM | From scratch, no pretraining | 89.8% |
| Multi-stream BiLSTM | Frozen head only | 74.0% (val) |
| Multi-stream BiLSTM | ASL pretraining only | 99.8% (val, 100 classes) |

---

## Project Structure

```
conductor-simulator/
├── demo/
│   ├── conductor_simulator.py       # main real-time demo
│   ├── audio_engine.py              # FluidSynth orchestra engine
│   ├── finetuned_gesture_holistic.pt  # trained model weights
│   ├── pose_landmarker.task         # MediaPipe pose model
│   ├── hand_landmarker.task         # MediaPipe hand model
│   └── orchestra.mid                # Beethoven 5th Symphony (public domain)
│   # orchestra.sf2 goes here too — download separately (see Installation)
├── scripts/
│   ├── multistream/
│   │   ├── model_multistream.py           # BiLSTM architecture
│   │   ├── train_multistream.py           # ASL pretraining
│   │   ├── finetune_gesture_holistic.py   # gesture fine-tuning
│   │   ├── finetune_gesture_proper.py     # proper split retraining
│   │   └── train_gesture_scratch.py       # ablation baseline
│   └── extract_keypoints_gesture_holistic.py
└── docs/
    ├── ConductorSimulator_Writeup.pdf
    └── ConductorSimulator_Poster.pdf
```

---

## Course

Columbia University — COMS BC3168 Deep Learning for Computer Graphics — Spring 2026

**Andrew Bonilla**