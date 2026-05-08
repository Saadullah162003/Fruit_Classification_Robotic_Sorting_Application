# predict_fruit.py - CLI prediction tool for the fruit classifier

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import tensorflow as tf

from src.config import MODEL_PATH, TRAIN_DIR, CONFIDENCE_THRESHOLD
from src.preprocessing import preprocess_image
from src.utils import get_sorting_bin


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def load_class_names() -> list:
    """
    Derive class names from the training folder structure.
    Falls back to config.CLASS_NAMES if the folder doesn't exist.
    """
    if os.path.exists(TRAIN_DIR):
        names = sorted(
            d for d in os.listdir(TRAIN_DIR)
            if os.path.isdir(os.path.join(TRAIN_DIR, d))
        )
        if names:
            return names

    from src.config import CLASS_NAMES
    print("⚠️   Train directory not found – using default class list from config.")
    return CLASS_NAMES


# ──────────────────────────────────────────────────────────────────────────────
# Core prediction function
# ──────────────────────────────────────────────────────────────────────────────

def predict_image(img_path: str, model=None, class_names: list = None):
    """
    Predict the fruit class for a single image.

    Args:
        img_path    : Path to the image file.
        model       : (Optional) Pre-loaded Keras model. Loaded from disk if None.
        class_names : (Optional) List of class names. Derived automatically if None.

    Returns:
        dict with keys: fruit_name, confidence, sorting_bin, all_scores
    """
    # ── Validate inputs ───────────────────────────────────────────────────
    if not os.path.exists(img_path):
        raise FileNotFoundError(f"Image not found: {img_path}")

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Trained model not found at '{MODEL_PATH}'.\n"
            "Please run  python src/train.py  first."
        )

    # ── Load model (once) ─────────────────────────────────────────────────
    if model is None:
        print("⏳  Loading model …")
        model = tf.keras.models.load_model(MODEL_PATH)

    # ── Load class names ──────────────────────────────────────────────────
    if class_names is None:
        class_names = load_class_names()

    # ── Preprocess & predict ──────────────────────────────────────────────
    img_array = preprocess_image(img_path)
    scores    = model.predict(img_array, verbose=0)[0]   # shape: (num_classes,)

    class_idx   = int(np.argmax(scores))
    confidence  = float(100 * scores[class_idx])
    fruit_name  = class_names[class_idx] if class_idx < len(class_names) \
                  else f"Class {class_idx}"
    sorting_bin = get_sorting_bin(fruit_name)

    all_scores = {class_names[i]: float(scores[i] * 100)
                  for i in range(len(class_names))}

    return {
        "fruit_name":  fruit_name,
        "confidence":  confidence,
        "sorting_bin": sorting_bin,
        "all_scores":  all_scores,
    }


# ──────────────────────────────────────────────────────────────────────────────
# CLI entry-point
# ──────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 50)
    print("  🍎  Fruit Classification System  🍊")
    print("=" * 50)
    print("\n💡  Tip: Enter the path to an IMAGE FILE (e.g. apple1.jpg)")
    print("         NOT a folder path.\n")

    img_path = input("Enter the full path to your fruit image: ").strip().strip('"')

    # ── Friendly check: user passed a folder instead of a file ────────────
    if os.path.isdir(img_path):
        # Try to find an image inside that folder automatically
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        found = [
            os.path.join(img_path, f)
            for f in os.listdir(img_path)
            if os.path.splitext(f)[1].lower() in exts
        ]
        if found:
            img_path = found[0]
            print(f"\n📂  Folder detected – using first image found:\n    {img_path}\n")
        else:
            print(f"\n❌  You entered a folder path, not an image file.")
            print(f"    Please enter the path to a specific image, e.g.:")
            print(f"      E:\\p\\Fruit_Classification_Project\\MY_data\\test\\Apple\\apple1.jpg")
            sys.exit(1)

    try:
        result = predict_image(img_path)
    except (FileNotFoundError, Exception) as e:
        print(f"\n❌  Error: {e}")
        sys.exit(1)

    print("\n" + "─" * 40)
    print(f"  Fruit       : {result['fruit_name']}")
    print(f"  Confidence  : {result['confidence']:.2f}%")
    print(f"  Sorting Bin : {result['sorting_bin']}")

    if result["confidence"] < CONFIDENCE_THRESHOLD:
        print(f"\n  ⚠️   Low confidence (<{CONFIDENCE_THRESHOLD:.0f}%). "
              "Result may be unreliable.")

    print("\n  Top-3 predictions:")
    top3 = sorted(result["all_scores"].items(), key=lambda x: x[1], reverse=True)[:3]
    for rank, (name, score) in enumerate(top3, 1):
        print(f"    {rank}. {name:12s}  {score:.2f}%")
    print("─" * 40)


if __name__ == "__main__":
    main()
