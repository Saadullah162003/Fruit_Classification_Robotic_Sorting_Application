# utils.py - Utility helpers: bin mapping, evaluation, plotting

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (classification_report, confusion_matrix,
                             ConfusionMatrixDisplay)

# Allow imports from parent dir when running directly
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import SORTING_BINS, CLASS_NAMES, MODEL_DIR


# ──────────────────────────────────────────────────────────────────────────────
# Sorting / Bin Mapping
# ──────────────────────────────────────────────────────────────────────────────

def get_sorting_bin(fruit_name: str) -> str:
    """Return the sorting bin for a predicted fruit class."""
    return SORTING_BINS.get(fruit_name, "Unknown Bin")


# ──────────────────────────────────────────────────────────────────────────────
# Evaluation
# ──────────────────────────────────────────────────────────────────────────────

def evaluate_model(model, test_generator):
    """
    Run inference on a test generator and print:
      - Classification report (precision / recall / F1 per class)
      - Confusion matrix (saved as PNG)
    """
    print("\n⏳  Running evaluation on test set …")
    y_true = test_generator.classes
    y_pred_probs = model.predict(test_generator, verbose=1)
    y_pred = np.argmax(y_pred_probs, axis=1)

    # Get class names in generator order
    label_map = test_generator.class_indices          # {"Apple": 0, …}
    idx_to_label = {v: k for k, v in label_map.items()}
    labels = [idx_to_label[i] for i in sorted(idx_to_label)]

    # ── Classification report ──────────────────────────────────────────────
    print("\n📊  Classification Report:")
    print(classification_report(y_true, y_pred, target_names=labels))

    # ── Confusion matrix ───────────────────────────────────────────────────
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(10, 8))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(ax=ax, xticks_rotation=45, colorbar=False, cmap="Blues")
    ax.set_title("Confusion Matrix – Fruit Classification", fontsize=14, pad=15)
    plt.tight_layout()

    os.makedirs(MODEL_DIR, exist_ok=True)
    save_path = os.path.join(MODEL_DIR, "confusion_matrix.png")
    plt.savefig(save_path, dpi=150)
    print(f"✅  Confusion matrix saved → {save_path}")
    plt.show()

    return y_true, y_pred, labels


# ──────────────────────────────────────────────────────────────────────────────
# Training History Plotting
# ──────────────────────────────────────────────────────────────────────────────

def plot_training_history(history):
    """Plot accuracy and loss curves from a Keras History object."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Accuracy
    axes[0].plot(history.history["accuracy"],     label="Train Accuracy", linewidth=2)
    axes[0].plot(history.history["val_accuracy"], label="Val Accuracy",   linewidth=2, linestyle="--")
    axes[0].set_title("Model Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Loss
    axes[1].plot(history.history["loss"],     label="Train Loss", linewidth=2)
    axes[1].plot(history.history["val_loss"], label="Val Loss",   linewidth=2, linestyle="--")
    axes[1].set_title("Model Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.suptitle("Training History – Fruit Classification CNN", fontsize=14)
    plt.tight_layout()

    save_path = os.path.join(MODEL_DIR, "training_history.png")
    os.makedirs(MODEL_DIR, exist_ok=True)
    plt.savefig(save_path, dpi=150)
    print(f"✅  Training history saved → {save_path}")
    plt.show()


# ──────────────────────────────────────────────────────────────────────────────
# Directory helpers
# ──────────────────────────────────────────────────────────────────────────────

def ensure_dirs():
    """Create all required project directories if they don't exist."""
    from src.config import TRAIN_DIR, TEST_DIR, MODEL_DIR, CLASS_NAMES

    for split_dir in [TRAIN_DIR, TEST_DIR]:
        for cls in CLASS_NAMES:
            path = os.path.join(split_dir, cls)
            os.makedirs(path, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)
    print("✅  Project directories verified / created.")
