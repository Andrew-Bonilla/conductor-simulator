import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import sys
sys.path.append('scripts')
from multistream.model_multistream import MultiStreamGestureLSTM

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using: {DEVICE}")

GESTURE_NAMES = ['left_swipe', 'right_swipe', 'stop', 'thumbs_down', 'thumbs_up']

class GestureDataset(Dataset):
    def __init__(self, root_dir, subset='train', augment=False):
        self.samples = []
        self.labels = []
        self.augment = augment
        for i, gesture in enumerate(GESTURE_NAMES):
            gesture_dir = Path(root_dir) / subset / gesture
            for npy_file in gesture_dir.glob('*.npy'):
                self.samples.append(str(npy_file))
                self.labels.append(i)
        print(f"{subset}: {len(self.samples)} samples")

    def augment_seq(self, seq):
        seq = seq + np.random.randn(*seq.shape).astype(np.float32) * 0.01
        shift = np.random.randint(-3, 3)
        seq = np.roll(seq, shift, axis=0)
        seq = seq * np.random.uniform(0.9, 1.1)
        return seq

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        seq = np.load(self.samples[idx])
        if self.augment:
            seq = self.augment_seq(seq)
        x = torch.tensor(seq, dtype=torch.float32)
        y = torch.tensor(self.labels[idx], dtype=torch.long)
        return x, y

def main():
    print("Entered main()")
    Path('checkpoints/multistream').mkdir(exist_ok=True, parents=True)
    Path('results/multistream').mkdir(exist_ok=True, parents=True)

    train_ds = GestureDataset('data/gesture_keypoints_holistic', subset='train', augment=True)
    val_ds   = GestureDataset('data/gesture_keypoints_holistic', subset='val',   augment=False)

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=16, shuffle=False, num_workers=0)

    # Load pretrained ASL model
    model = MultiStreamGestureLSTM(num_classes=100).to(DEVICE)
    model.load_state_dict(torch.load('checkpoints/multistream/best_model.pt'))
    print("Loaded pretrained ASL model (99.8% accuracy)")

    # Replace classifier head, train all weights
    model.classifier = nn.Linear(128, 5).to(DEVICE)
    print("Full fine-tuning with holistic keypoints")

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100)

    best_val_acc = 0
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}

    for epoch in range(1, 101):
        model.train()
        total_loss, correct = 0, 0
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
            correct += (out.argmax(1) == y).sum().item()
        tr_loss = total_loss / len(train_loader)
        tr_acc = correct / len(train_ds)

        model.eval()
        total_loss, correct = 0, 0
        all_preds, all_labels = [], []
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                out = model(x)
                loss = criterion(out, y)
                total_loss += loss.item()
                preds = out.argmax(1)
                correct += (preds == y).sum().item()
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(y.cpu().numpy())
        vl_loss = total_loss / len(val_loader)
        vl_acc = correct / len(val_ds)
        scheduler.step()

        history['train_loss'].append(tr_loss)
        history['val_loss'].append(vl_loss)
        history['train_acc'].append(tr_acc)
        history['val_acc'].append(vl_acc)

        print(f"Epoch {epoch:3d} | Train Loss {tr_loss:.3f} Acc {tr_acc:.3f} | Val Loss {vl_loss:.3f} Acc {vl_acc:.3f}")

        if vl_acc > best_val_acc:
            best_val_acc = vl_acc
            torch.save(model.state_dict(), 'checkpoints/multistream/finetuned_gesture_holistic.pt')
            print(f"  ✓ Best: {best_val_acc:.3f}")

    # Curves
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(history['train_loss'], label='Train')
    axes[0].plot(history['val_loss'], label='Val')
    axes[0].set_title('Loss'); axes[0].legend()
    axes[1].plot(history['train_acc'], label='Train')
    axes[1].plot(history['val_acc'], label='Val')
    axes[1].axhline(y=best_val_acc, color='red', linestyle='--',
                    alpha=0.5, label=f'Best: {best_val_acc:.1%}')
    axes[1].set_title('Accuracy'); axes[1].legend()
    plt.tight_layout()
    plt.savefig('results/multistream/finetune_holistic_curves.png')

    cm = confusion_matrix(all_labels, all_preds)
    fig, ax = plt.subplots(figsize=(8, 8))
    ConfusionMatrixDisplay(cm, display_labels=GESTURE_NAMES).plot(
        ax=ax, xticks_rotation=45)
    plt.title(f'Holistic Fine-tuned Model - Val Accuracy: {best_val_acc:.1%}')
    plt.tight_layout()
    plt.savefig('results/multistream/finetune_holistic_confusion_matrix.png')

    print(f"\nBest val accuracy: {best_val_acc:.4f}")

if __name__ == '__main__':
    main()