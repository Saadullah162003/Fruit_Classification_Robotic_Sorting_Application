# config.py - Central configuration for the Fruit Classification System

import os

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR        = os.path.join(BASE_DIR, "MY_data")
TRAIN_DIR       = os.path.join(DATA_DIR, "train")
TEST_DIR        = os.path.join(DATA_DIR, "test")
MODEL_DIR       = os.path.join(BASE_DIR, "models")
MODEL_PATH      = os.path.join(MODEL_DIR, "best_fruit_model.h5")

# ─── Image Settings ───────────────────────────────────────────────────────────
IMG_SIZE        = (224, 224)       # MobileNetV2 input size
IMG_CHANNELS    = 3

# ─── Training Hyperparameters ─────────────────────────────────────────────────
BATCH_SIZE      = 16
EPOCHS          = 30
LEARNING_RATE   = 1e-4
VALIDATION_SPLIT = 0.2
PATIENCE        = 7                # Early stopping patience

# ─── Classes ──────────────────────────────────────────────────────────────────
CLASS_NAMES = [
    "apple fruit", "banana fruit", "grape fruit", "cherry fruit", "mango fruit",
    "orange fruit", "chickoo fruit", "kiwi fruit", "strawberry fruit", "watermelon fruit"
]

# ─── Sorting Bins ─────────────────────────────────────────────────────────────
SORTING_BINS = {
    "apple fruit":       "Bin A",
    "banana fruit":      "Bin B",
    "orange fruit":      "Bin C",
    "mango fruit":       "Bin D",
    "strawberry fruit":  "Bin E",
    "cherry fruit":        "Bin F",
    "chickoo fruit":        "Bin G",
    "grape fruit":       "Bin H",
    "kiwi fruit":   "Bin I",
    "Watermelon fruit":  "Bin J",
}

# ─── Confidence Threshold ─────────────────────────────────────────────────────
CONFIDENCE_THRESHOLD = 60.0        # Below this → "Low confidence" warning