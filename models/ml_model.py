"""
=============================================================
 Speech Emotion Recognition — Enhanced ML Pipeline
 Model   : Wav2Vec2 (superb/wav2vec2-base-superb-er)
 Dataset : RAVDESS (Speech + Song)
 Emotions: Angry, Calm, Fearful, Happy, Neutral, Sad
=============================================================
Enhancements over baseline:
  • Uses BOTH Speech & Song subsets for more data
  • Full 6-emotion RAVDESS mapping
  • Audio data augmentation (noise, pitch, speed)
  • Proper train/val/test stratified split (70/15/15)
  • Weighted fine-tuning of the classification head
  • Comprehensive metrics: accuracy, precision, recall, F1,
    per-class report
  • Dark-themed publication-quality plots exported as PNG
  • All outputs saved to app/static/ for the web frontend
  • Saved model weights + label encoder for the Flask server
=============================================================
"""

# -----------------------------------------
# 0. IMPORTS & DEVICE
# -----------------------------------------
import os
import sys
import time
import json
import pickle
import warnings
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import librosa

import matplotlib
matplotlib.use("Agg")  # headless backend — no GUI needed
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

from transformers import (
    Wav2Vec2FeatureExtractor,
    Wav2Vec2ForSequenceClassification
)

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from sklearn.manifold import TSNE

try:
    import hdbscan
    HAS_HDBSCAN = True
except ImportError:
    HAS_HDBSCAN = False

from sklearn.metrics import adjusted_rand_score

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

print("=" * 60)
print("  Speech Emotion Recognition — Enhanced Pipeline")
print(f"  Device : {DEVICE}")
print(f"  PyTorch: {torch.__version__}")
print("=" * 60)

# -----------------------------------------
# 1. CONFIGURATION
# -----------------------------------------
# -------- PATHS --------
# Try multiple possible dataset locations
DATASET_CANDIDATES = [
    os.path.join(os.path.dirname(os.path.dirname(__file__)), "Datasets", "RAVDESS"),
    r"C:\Users\eshwa\Downloads\COMBO dataset",
    r"C:\Users\eshwa\OneDrive\Desktop\speech_emotion_project\Datasets\RAVDESS",
]

DATASET_ROOT = None
for candidate in DATASET_CANDIDATES:
    if os.path.isdir(candidate):
        DATASET_ROOT = candidate
        break

if DATASET_ROOT is None:
    print("❌ Could not find RAVDESS dataset directory.")
    print("   Searched:", DATASET_CANDIDATES)
    sys.exit(1)

# Output directory for plots & artifacts consumed by the web app
OUTPUT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), "app", "static"
)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# -------- FULL 6-EMOTION RAVDESS MAP --------
#  RAVDESS filename format: Modality-VocalChannel-Emotion-Intensity-Statement-Repetition-Actor.wav
#  Emotion code is the 3rd segment (1-indexed)
EMOTION_MAP = {
    "01": "Neutral",
    "02": "Calm",
    "03": "Happy",
    "04": "Sad",
    "05": "Angry",
    "06": "Fearful",
    # "07": "Disgust",   # excluded — small sample & ambiguous
    # "08": "Surprised", # excluded — small sample & ambiguous
}

EMOTION_EMOJI = {
    "Angry": "😡",
    "Calm": "😌",
    "Fearful": "😨",
    "Happy": "😄",
    "Neutral": "😐",
    "Sad": "😢",
}

# -------- HYPERPARAMETERS --------
SAMPLE_RATE = 16_000       # Wav2Vec2 expected rate
MAX_AUDIO_SEC = 6.0        # Truncate/pad to this length
FINE_TUNE_EPOCHS = 5       # Epochs for classification-head fine-tuning
FINE_TUNE_LR = 2e-4
FINE_TUNE_BATCH = 8
AUGMENT_FACTOR = 2         # Each training sample → N augmented copies

# -------- PLOT STYLE --------
PALETTE = ["#f87171", "#6ee7b7", "#fbbf24", "#a78bfa", "#60a5fa", "#06b6d4"]
plt.style.use("dark_background")
sns.set_style("darkgrid", {"axes.facecolor": "#0e0e18"})
PLOT_BG = "#0a0a0f"
AXES_BG = "#0e0e18"
GRID_COLOR = "#2a2a40"


# =========================================================
# 2. DATASET LOADING
# =========================================================
def discover_audio_files(root_dir):
    """
    Walk the RAVDESS directory tree and collect .wav paths + labels.
    Handles both Speech and Song subsets automatically.
    """
    audio_paths = []
    labels = []
    skipped = 0

    for dirpath, dirnames, filenames in os.walk(root_dir):
        for fname in filenames:
            if not fname.lower().endswith(".wav"):
                continue
            parts = fname.replace(".wav", "").split("-")
            if len(parts) < 3:
                skipped += 1
                continue
            emotion_code = parts[2]
            if emotion_code in EMOTION_MAP:
                audio_paths.append(os.path.join(dirpath, fname))
                labels.append(EMOTION_MAP[emotion_code])
            else:
                skipped += 1

    print(f"\n📂 Dataset root : {root_dir}")
    print(f"   Loaded       : {len(audio_paths)} samples")
    print(f"   Skipped      : {skipped} (unmapped emotions)")
    return audio_paths, labels


audio_paths, labels = discover_audio_files(DATASET_ROOT)

if len(audio_paths) == 0:
    print("❌ No audio files found. Check the dataset path.")
    sys.exit(1)

# Encode labels
le = LabelEncoder()
y_all = le.fit_transform(labels)
NUM_CLASSES = len(le.classes_)

print(f"   Classes ({NUM_CLASSES}): {le.classes_.tolist()}")

# Distribution
from collections import Counter
dist = Counter(labels)
for cls in le.classes_:
    print(f"     {EMOTION_EMOJI.get(cls, '  ')} {cls:8s}: {dist[cls]}")


# =========================================================
# 3. STRATIFIED TRAIN / VAL / TEST SPLIT  (70 / 15 / 15)
# =========================================================
X_temp, X_test, y_temp, y_test = train_test_split(
    audio_paths, y_all,
    test_size=0.15,
    stratify=y_all,
    random_state=SEED
)

X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp,
    test_size=round(0.15 / 0.85, 4),   # ≈ 0.1765 → overall 70:15:15
    stratify=y_temp,
    random_state=SEED
)

print(f"\n📊 Split sizes:")
print(f"   Train : {len(X_train)}")
print(f"   Val   : {len(X_val)}")
print(f"   Test  : {len(X_test)}")


# =========================================================
# 4. AUDIO UTILITIES + DATA AUGMENTATION
# =========================================================
def load_audio(path, sr=SAMPLE_RATE, max_sec=MAX_AUDIO_SEC):
    """Load audio, resample to 16 kHz, truncate/pad to fixed length."""
    audio, _ = librosa.load(path, sr=sr)
    target_len = int(sr * max_sec)
    if len(audio) > target_len:
        audio = audio[:target_len]
    elif len(audio) < target_len:
        audio = np.pad(audio, (0, target_len - len(audio)))
    return audio


def augment_audio(audio, sr=SAMPLE_RATE):
    """
    Apply random augmentation to an audio signal.
    Randomly picks ONE of:
      • Additive Gaussian noise
      • Pitch shift  (+/- 2 semitones)
      • Time stretch  (0.85x – 1.15x)
      • Combined noise + pitch
    """
    choice = np.random.randint(4)

    if choice == 0:
        # Gaussian noise
        noise_amp = np.random.uniform(0.002, 0.008)
        noise = np.random.randn(len(audio)) * noise_amp
        return audio + noise

    elif choice == 1:
        # Pitch shift
        n_steps = np.random.uniform(-2, 2)
        return librosa.effects.pitch_shift(audio, sr=sr, n_steps=n_steps)

    elif choice == 2:
        # Time stretch (then pad/truncate back to original length)
        rate = np.random.uniform(0.85, 1.15)
        stretched = librosa.effects.time_stretch(audio, rate=rate)
        target_len = len(audio)
        if len(stretched) > target_len:
            stretched = stretched[:target_len]
        else:
            stretched = np.pad(stretched, (0, target_len - len(stretched)))
        return stretched

    else:
        # Noise + slight pitch
        noise_amp = np.random.uniform(0.001, 0.005)
        audio = audio + np.random.randn(len(audio)) * noise_amp
        n_steps = np.random.uniform(-1, 1)
        return librosa.effects.pitch_shift(audio, sr=sr, n_steps=n_steps)


# =========================================================
# 5. PyTorch DATASET & DATALOADER
# =========================================================
class EmotionAudioDataset(Dataset):
    """
    Loads audio files lazily, applies optional augmentation,
    and returns Wav2Vec2-ready tensors.
    """
    def __init__(self, paths, labels, feature_extractor,
                 augment=False, augment_factor=1):
        self.paths = paths
        self.labels = labels
        self.fe = feature_extractor
        self.augment = augment
        self.augment_factor = augment_factor if augment else 1

    def __len__(self):
        return len(self.paths) * self.augment_factor

    def __getitem__(self, idx):
        real_idx = idx % len(self.paths)
        path = self.paths[real_idx]
        label = self.labels[real_idx]

        audio = load_audio(path)

        # Augment if not the first copy
        if self.augment and (idx // len(self.paths)) > 0:
            audio = augment_audio(audio)

        inputs = self.fe(
            audio,
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt",
            padding="max_length",
            max_length=int(SAMPLE_RATE * MAX_AUDIO_SEC),
            truncation=True,
        )

        return {
            "input_values": inputs.input_values.squeeze(0),
            "attention_mask": inputs.attention_mask.squeeze(0),
            "label": torch.tensor(label, dtype=torch.long),
        }


# =========================================================
# 6. LOAD PRETRAINED WAV2VEC2
# =========================================================
print("\n⏳ Loading Wav2Vec2 feature extractor...")
feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(
    "superb/wav2vec2-base-superb-er"
)

print("⏳ Loading Wav2Vec2 classifier...")
model = Wav2Vec2ForSequenceClassification.from_pretrained(
    "superb/wav2vec2-base-superb-er",
    num_labels=NUM_CLASSES,
    ignore_mismatched_sizes=True,   # allows resizing classifier head
).to(DEVICE)

print(f"✅ Model loaded — {sum(p.numel() for p in model.parameters()):,} parameters")


# =========================================================
# 7. FINE-TUNE CLASSIFICATION HEAD
# =========================================================
def fine_tune_head(model, train_paths, train_labels,
                   val_paths, val_labels, epochs=FINE_TUNE_EPOCHS):
    """
    Freeze the Wav2Vec2 encoder, only train the classification head.
    Uses augmented training data + early stopping on validation loss.
    """
    print("\n" + "=" * 60)
    print("  FINE-TUNING CLASSIFICATION HEAD")
    print("=" * 60)

    # Freeze encoder layers
    for param in model.wav2vec2.parameters():
        param.requires_grad = False

    # Only train the classifier + projector
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"  Trainable params : {sum(p.numel() for p in trainable):,}")
    print(f"  Frozen params    : {sum(p.numel() for p in model.parameters() if not p.requires_grad):,}")

    optimizer = torch.optim.AdamW(trainable, lr=FINE_TUNE_LR, weight_decay=0.01)

    # Class weights for imbalanced data
    class_counts = np.bincount(train_labels, minlength=NUM_CLASSES).astype(float)
    class_weights = 1.0 / (class_counts + 1e-8)
    class_weights = class_weights / class_weights.sum() * NUM_CLASSES
    class_weights = torch.tensor(class_weights, dtype=torch.float32).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # Datasets
    train_dataset = EmotionAudioDataset(
        train_paths, train_labels, feature_extractor,
        augment=True, augment_factor=AUGMENT_FACTOR
    )
    val_dataset = EmotionAudioDataset(
        val_paths, val_labels, feature_extractor,
        augment=False
    )

    train_loader = DataLoader(
        train_dataset, batch_size=FINE_TUNE_BATCH,
        shuffle=True, num_workers=0, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=FINE_TUNE_BATCH,
        shuffle=False, num_workers=0, pin_memory=True
    )

    best_val_loss = float("inf")
    best_state = None
    history = {"train_loss": [], "val_loss": [], "val_acc": []}

    for epoch in range(1, epochs + 1):
        # ---- Training ----
        model.train()
        train_loss = 0.0
        n_batches = 0

        for batch in train_loader:
            input_values = batch["input_values"].to(DEVICE)
            attention_mask = batch["attention_mask"].to(DEVICE)
            labels_batch = batch["label"].to(DEVICE)

            optimizer.zero_grad()
            outputs = model(
                input_values=input_values,
                attention_mask=attention_mask,
            )
            loss = criterion(outputs.logits, labels_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
            optimizer.step()

            train_loss += loss.item()
            n_batches += 1

        avg_train_loss = train_loss / max(n_batches, 1)

        # ---- Validation ----
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        n_val_batches = 0

        with torch.no_grad():
            for batch in val_loader:
                input_values = batch["input_values"].to(DEVICE)
                attention_mask = batch["attention_mask"].to(DEVICE)
                labels_batch = batch["label"].to(DEVICE)

                outputs = model(
                    input_values=input_values,
                    attention_mask=attention_mask,
                )
                loss = criterion(outputs.logits, labels_batch)
                val_loss += loss.item()
                n_val_batches += 1

                preds = torch.argmax(outputs.logits, dim=1)
                val_correct += (preds == labels_batch).sum().item()
                val_total += labels_batch.size(0)

        avg_val_loss = val_loss / max(n_val_batches, 1)
        val_acc = val_correct / max(val_total, 1) * 100

        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(avg_val_loss)
        history["val_acc"].append(val_acc)

        print(f"  Epoch {epoch}/{epochs}  |  "
              f"Train Loss: {avg_train_loss:.4f}  |  "
              f"Val Loss: {avg_val_loss:.4f}  |  "
              f"Val Acc: {val_acc:.1f}%")

        # Early stopping checkpoint
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    # Restore best weights
    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(DEVICE)
        print(f"\n  ✅ Restored best checkpoint (val_loss={best_val_loss:.4f})")

    # Unfreeze for potential full fine-tuning later
    for param in model.wav2vec2.parameters():
        param.requires_grad = True

    model.eval()
    return history


# Run fine-tuning
training_history = fine_tune_head(
    model,
    X_train, y_train,
    X_val, y_val,
    epochs=FINE_TUNE_EPOCHS,
)


# =========================================================
# 8. TRAINING CURVES PLOT → PNG
# =========================================================
def plot_training_curves(history, save_path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fig.patch.set_facecolor(PLOT_BG)
    for ax in [ax1, ax2]:
        ax.set_facecolor(AXES_BG)
        for spine in ax.spines.values():
            spine.set_color(GRID_COLOR)
        ax.tick_params(colors="gray")

    epochs_range = range(1, len(history["train_loss"]) + 1)

    # Loss curve
    ax1.plot(epochs_range, history["train_loss"], "-o",
             color="#a78bfa", linewidth=2, markersize=6, label="Train Loss")
    ax1.plot(epochs_range, history["val_loss"], "-o",
             color="#06b6d4", linewidth=2, markersize=6, label="Val Loss")
    ax1.set_xlabel("Epoch", color="gray")
    ax1.set_ylabel("Loss", color="gray")
    ax1.set_title("Training & Validation Loss", fontsize=14, color="white", pad=10)
    ax1.legend(framealpha=0.3, labelcolor="white")
    ax1.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))

    # Accuracy curve
    ax2.plot(epochs_range, history["val_acc"], "-o",
             color="#6ee7b7", linewidth=2, markersize=6, label="Val Accuracy")
    ax2.set_xlabel("Epoch", color="gray")
    ax2.set_ylabel("Accuracy (%)", color="gray")
    ax2.set_title("Validation Accuracy", fontsize=14, color="white", pad=10)
    ax2.legend(framealpha=0.3, labelcolor="white")
    ax2.xaxis.set_major_locator(mticker.MaxNLocator(integer=True))

    fig.tight_layout(pad=3)
    fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"✅ Training curves saved → {save_path}")


plot_training_curves(
    training_history,
    os.path.join(OUTPUT_DIR, "training_curves.png")
)


# =========================================================
# 9. TEST-SET EVALUATION — EMBEDDINGS + PREDICTIONS
# =========================================================
print("\n" + "=" * 60)
print("  EVALUATING ON TEST SET")
print("=" * 60)

X_feats = []
y_true_list = []
y_pred_list = []
y_probs_list = []

model.eval()

for i, (path, label) in enumerate(zip(X_test, y_test)):
    audio = load_audio(path)

    inputs = feature_extractor(
        audio,
        sampling_rate=SAMPLE_RATE,
        return_tensors="pt",
        padding="max_length",
        max_length=int(SAMPLE_RATE * MAX_AUDIO_SEC),
        truncation=True,
    )

    with torch.no_grad():
        outputs = model(
            input_values=inputs.input_values.to(DEVICE),
            attention_mask=inputs.attention_mask.to(DEVICE),
            output_hidden_states=True,
        )

    # Mean-pooled embedding from last hidden state
    frame_emb = outputs.hidden_states[-1]        # (1, T, 768)
    utt_emb = frame_emb.mean(dim=1).cpu().numpy()[0]
    X_feats.append(utt_emb)

    # Prediction
    logits = outputs.logits[0]
    probs = torch.nn.functional.softmax(logits, dim=0).cpu().numpy()
    y_probs_list.append(probs)
    y_pred_list.append(int(np.argmax(probs)))
    y_true_list.append(label)

    if (i + 1) % 20 == 0 or (i + 1) == len(X_test):
        print(f"  Processed {i+1}/{len(X_test)} test samples")

X_feats = np.array(X_feats)
y_true = np.array(y_true_list)
y_pred = np.array(y_pred_list)
y_probs = np.array(y_probs_list)

print(f"\n  Embedding shape: {X_feats.shape}")


# =========================================================
# 10. CLASSIFICATION METRICS → JSON
# =========================================================
acc  = accuracy_score(y_true, y_pred)
prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
rec  = recall_score(y_true, y_pred, average="weighted", zero_division=0)
f1   = f1_score(y_true, y_pred, average="weighted", zero_division=0)

# Per-class report
report_str = classification_report(
    y_true, y_pred,
    target_names=le.classes_,
    zero_division=0
)
print(f"\n{'=' * 60}")
print("  CLASSIFICATION REPORT")
print("=" * 60)
print(report_str)

# Per-class metrics dict
report_dict = classification_report(
    y_true, y_pred,
    target_names=le.classes_,
    output_dict=True,
    zero_division=0,
)

metrics = {
    "accuracy": round(acc * 100, 2),
    "precision": round(prec * 100, 2),
    "recall": round(rec * 100, 2),
    "f1_score": round(f1, 4),
    "classes": le.classes_.tolist(),
    "per_class": {},
    "dataset_size": {
        "train": len(X_train),
        "val": len(X_val),
        "test": len(X_test),
        "total": len(audio_paths),
    },
    "model": "Wav2Vec2 (superb/wav2vec2-base-superb-er)",
    "fine_tuned": True,
    "epochs": FINE_TUNE_EPOCHS,
}

for cls in le.classes_:
    if cls in report_dict:
        metrics["per_class"][cls] = {
            "precision": round(report_dict[cls]["precision"] * 100, 2),
            "recall": round(report_dict[cls]["recall"] * 100, 2),
            "f1": round(report_dict[cls]["f1-score"], 4),
            "support": int(report_dict[cls]["support"]),
        }

metrics_path = os.path.join(OUTPUT_DIR, "metrics.json")
with open(metrics_path, "w") as f:
    json.dump(metrics, f, indent=2)

print(f"\n✅ Metrics saved → {metrics_path}")
print(f"   Accuracy : {metrics['accuracy']}%")
print(f"   Precision: {metrics['precision']}%")
print(f"   Recall   : {metrics['recall']}%")
print(f"   F1 Score : {metrics['f1_score']}")


# =========================================================
# 11. CONFUSION MATRIX → PNG
# =========================================================
def plot_confusion_matrix(y_true, y_pred, class_names, save_path):
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype("float") / cm.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(8, 7))
    fig.patch.set_facecolor(PLOT_BG)
    ax.set_facecolor(AXES_BG)

    sns.heatmap(
        cm_norm, annot=True, fmt=".2f",
        xticklabels=class_names,
        yticklabels=class_names,
        cmap="BuPu",
        linewidths=0.5,
        linecolor=GRID_COLOR,
        ax=ax,
        cbar_kws={"shrink": 0.8},
        annot_kws={"size": 12, "fontweight": "bold"},
    )

    # Overlay raw counts in smaller text
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            ax.text(
                j + 0.5, i + 0.72,
                f"n={cm[i][j]}",
                ha="center", va="center",
                fontsize=8, color="rgba(255,255,255,0.5)",
            )

    ax.set_xlabel("Predicted", fontsize=12, color="gray", labelpad=10)
    ax.set_ylabel("True", fontsize=12, color="gray", labelpad=10)
    ax.set_title("Confusion Matrix — Wav2Vec2 (Fine-Tuned)",
                 fontsize=14, color="white", pad=14)
    ax.tick_params(colors="gray")

    fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"✅ Confusion matrix saved → {save_path}")


plot_confusion_matrix(
    y_true, y_pred, le.classes_,
    os.path.join(OUTPUT_DIR, "confusion_matrix.png")
)


# =========================================================
# 12. PER-CLASS METRICS BAR CHART → PNG
# =========================================================
def plot_per_class_metrics(metrics_dict, class_names, save_path):
    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor(PLOT_BG)
    ax.set_facecolor(AXES_BG)

    x = np.arange(len(class_names))
    width = 0.25

    precisions = [metrics_dict["per_class"].get(c, {}).get("precision", 0) for c in class_names]
    recalls = [metrics_dict["per_class"].get(c, {}).get("recall", 0) for c in class_names]
    f1s = [metrics_dict["per_class"].get(c, {}).get("f1", 0) * 100 for c in class_names]

    bars1 = ax.bar(x - width, precisions, width, label="Precision", color="#a78bfa", alpha=0.85)
    bars2 = ax.bar(x, recalls, width, label="Recall", color="#60a5fa", alpha=0.85)
    bars3 = ax.bar(x + width, f1s, width, label="F1 Score", color="#06b6d4", alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{EMOTION_EMOJI.get(c, '')} {c}" for c in class_names],
                       fontsize=10, color="gray")
    ax.set_ylabel("Score (%)", color="gray")
    ax.set_title("Per-Class Model Performance", fontsize=14, color="white", pad=12)
    ax.legend(framealpha=0.3, labelcolor="white", fontsize=10)
    ax.tick_params(colors="gray")
    ax.set_ylim(0, 105)
    for spine in ax.spines.values():
        spine.set_color(GRID_COLOR)

    fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"✅ Per-class metrics chart saved → {save_path}")


plot_per_class_metrics(
    metrics, le.classes_,
    os.path.join(OUTPUT_DIR, "per_class_metrics.png")
)


# =========================================================
# 13. t-SNE 2D VISUALIZATION → PNG
# =========================================================
def plot_tsne(X, y, class_names, save_path):
    print("⏳ Computing t-SNE projection...")
    perp = min(30, max(5, len(X) // 5))

    tsne = TSNE(
        n_components=2,
        perplexity=perp,
        random_state=SEED,
        init="pca",
        n_iter=1000,
    )
    X_2d = tsne.fit_transform(X)

    fig, ax = plt.subplots(figsize=(8, 7))
    fig.patch.set_facecolor(PLOT_BG)
    ax.set_facecolor(AXES_BG)

    for i, cls in enumerate(np.unique(y)):
        mask = y == cls
        color = PALETTE[cls % len(PALETTE)]
        ax.scatter(
            X_2d[mask, 0], X_2d[mask, 1],
            label=f"{EMOTION_EMOJI.get(class_names[cls], '')} {class_names[cls]}",
            alpha=0.7, s=45, edgecolors="none", color=color,
        )

    ax.legend(framealpha=0.3, fontsize=10, labelcolor="white",
              loc="best", markerscale=1.2)
    ax.set_title("t-SNE — Wav2Vec2 Emotion Embeddings",
                 fontsize=14, color="white", pad=12)
    ax.tick_params(colors="gray")
    for spine in ax.spines.values():
        spine.set_color(GRID_COLOR)

    fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"✅ t-SNE saved → {save_path}")
    return X_2d


X_tsne = plot_tsne(
    X_feats, y_true, le.classes_,
    os.path.join(OUTPUT_DIR, "tsne_plot.png")
)


# =========================================================
# 14. PCA (FROM SCRATCH) → PNG
# =========================================================
def plot_pca(X, y, class_names, save_path):
    """Manual PCA implementation (eigendecomposition of covariance matrix)."""
    X_centered = X - X.mean(axis=0)
    cov = np.cov(X_centered, rowvar=False)
    eig_vals, eig_vecs = np.linalg.eigh(cov)

    # Sort descending
    sort_idx = np.argsort(eig_vals)[::-1]
    eig_vals = eig_vals[sort_idx]
    eig_vecs = eig_vecs[:, sort_idx]

    # Project
    X_pca = X_centered @ eig_vecs[:, :2]

    # Explained variance
    total_var = eig_vals.sum()
    ev1 = eig_vals[0] / total_var * 100
    ev2 = eig_vals[1] / total_var * 100

    fig, ax = plt.subplots(figsize=(8, 7))
    fig.patch.set_facecolor(PLOT_BG)
    ax.set_facecolor(AXES_BG)

    for cls in np.unique(y):
        mask = y == cls
        color = PALETTE[cls % len(PALETTE)]
        ax.scatter(
            X_pca[mask, 0], X_pca[mask, 1],
            label=f"{EMOTION_EMOJI.get(class_names[cls], '')} {class_names[cls]}",
            alpha=0.7, s=45, edgecolors="none", color=color,
        )

    ax.set_xlabel(f"PC1 ({ev1:.1f}% var)", color="gray")
    ax.set_ylabel(f"PC2 ({ev2:.1f}% var)", color="gray")
    ax.legend(framealpha=0.3, fontsize=10, labelcolor="white",
              loc="best", markerscale=1.2)
    ax.set_title("PCA (from scratch) — Wav2Vec2 Embeddings",
                 fontsize=14, color="white", pad=12)
    ax.tick_params(colors="gray")
    for spine in ax.spines.values():
        spine.set_color(GRID_COLOR)

    fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"✅ PCA saved → {save_path}")


plot_pca(
    X_feats, y_true, le.classes_,
    os.path.join(OUTPUT_DIR, "pca_plot.png")
)


# =========================================================
# 15. HDBSCAN CLUSTERING + ARI → PNG
# =========================================================
def plot_clusters(X_2d, y_true, X_feats, class_names, save_path):
    if not HAS_HDBSCAN:
        print("⚠  hdbscan not installed — skipping cluster plot")
        return

    clusterer = hdbscan.HDBSCAN(min_cluster_size=10, metric="euclidean")
    clusters = clusterer.fit_predict(X_feats)
    ari = adjusted_rand_score(y_true, clusters)
    n_clusters = len(set(clusters) - {-1})
    print(f"  HDBSCAN → {n_clusters} clusters, ARI = {ari:.4f}")

    fig, ax = plt.subplots(figsize=(8, 7))
    fig.patch.set_facecolor(PLOT_BG)
    ax.set_facecolor(AXES_BG)

    unique_clusters = sorted(set(clusters))
    for c in unique_clusters:
        mask = clusters == c
        label = f"Cluster {c}" if c >= 0 else "Noise"
        color = PALETTE[c % len(PALETTE)] if c >= 0 else "#555555"
        alpha = 0.7 if c >= 0 else 0.3
        ax.scatter(
            X_2d[mask, 0], X_2d[mask, 1],
            label=label, alpha=alpha, s=40,
            edgecolors="none", color=color,
        )

    ax.legend(framealpha=0.3, fontsize=9, labelcolor="white",
              loc="best", markerscale=1.2)
    ax.set_title(f"HDBSCAN Clustering (ARI = {ari:.3f})",
                 fontsize=14, color="white", pad=12)
    ax.tick_params(colors="gray")
    for spine in ax.spines.values():
        spine.set_color(GRID_COLOR)

    fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"✅ Cluster plot saved → {save_path}")

    return ari


ari_score = plot_clusters(
    X_tsne, y_true, X_feats, le.classes_,
    os.path.join(OUTPUT_DIR, "cluster_plot.png")
)


# =========================================================
# 16. DATASET DISTRIBUTION → PNG
# =========================================================
def plot_dataset_distribution(labels, class_names, save_path):
    counts = Counter(labels)
    classes = list(class_names)
    values = [counts.get(c, 0) for c in classes]
    colors_list = PALETTE[:len(classes)]

    fig, ax = plt.subplots(figsize=(9, 5))
    fig.patch.set_facecolor(PLOT_BG)
    ax.set_facecolor(AXES_BG)

    bars = ax.barh(
        [f"{EMOTION_EMOJI.get(c, '')} {c}" for c in classes],
        values, color=colors_list, edgecolor="none", height=0.6
    )

    for bar, val in zip(bars, values):
        ax.text(bar.get_width() + 2, bar.get_y() + bar.get_height() / 2,
                str(val), va="center", fontsize=11, color="gray",
                fontweight="bold")

    ax.set_xlabel("Number of Samples", color="gray")
    ax.set_title("Dataset Distribution (RAVDESS)", fontsize=14, color="white", pad=12)
    ax.tick_params(colors="gray")
    ax.invert_yaxis()
    for spine in ax.spines.values():
        spine.set_color(GRID_COLOR)

    fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"✅ Distribution chart saved → {save_path}")


plot_dataset_distribution(
    labels, le.classes_,
    os.path.join(OUTPUT_DIR, "dataset_distribution.png")
)


# =========================================================
# 17. SAVE MODEL & LABEL ENCODER
# =========================================================
print("\n" + "=" * 60)
print("  SAVING ARTIFACTS")
print("=" * 60)

# Save label encoder
le_path = os.path.join(OUTPUT_DIR, "label_encoder.pkl")
with open(le_path, "wb") as f:
    pickle.dump(le, f)
print(f"✅ Label encoder → {le_path}")

# Save fine-tuned model weights
model_save_dir = os.path.join(OUTPUT_DIR, "wav2vec2_emotion_finetuned")
model.save_pretrained(model_save_dir)
feature_extractor.save_pretrained(model_save_dir)
print(f"✅ Fine-tuned model → {model_save_dir}/")


# =========================================================
# 18. SUMMARY
# =========================================================
print("\n" + "=" * 60)
print("  🎉 PIPELINE COMPLETE")
print("=" * 60)
print(f"\n  📁 All outputs saved to: {OUTPUT_DIR}")
print(f"\n  Generated files:")

for fname in sorted(os.listdir(OUTPUT_DIR)):
    fpath = os.path.join(OUTPUT_DIR, fname)
    if os.path.isfile(fpath):
        size_kb = os.path.getsize(fpath) / 1024
        print(f"     • {fname:35s} ({size_kb:.1f} KB)")
    elif os.path.isdir(fpath):
        print(f"     • {fname}/  (model weights)")

print(f"\n  Next step: python app/server.py")
print(f"  Then open: http://localhost:5000")
print("=" * 60)
