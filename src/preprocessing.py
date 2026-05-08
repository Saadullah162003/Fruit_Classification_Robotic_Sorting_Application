# preprocessing.py - Data loading, augmentation, and generator creation

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from src.config import (IMG_SIZE, BATCH_SIZE, VALIDATION_SPLIT,
                        TRAIN_DIR, TEST_DIR)


# ──────────────────────────────────────────────────────────────────────────────
# Generators
# ──────────────────────────────────────────────────────────────────────────────

def get_train_val_generators(train_dir: str = TRAIN_DIR,
                             batch_size: int = BATCH_SIZE,
                             img_size: tuple = IMG_SIZE):
    """
    Build training and validation ImageDataGenerators with augmentation.
    The same folder is split 80 / 20 using validation_split.
    """
    # Augmentation for training
    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        validation_split=VALIDATION_SPLIT,
        rotation_range=20,
        width_shift_range=0.15,
        height_shift_range=0.15,
        shear_range=0.15,
        zoom_range=0.15,
        horizontal_flip=True,
        brightness_range=[0.8, 1.2],
        fill_mode="nearest",
    )

    # Only rescaling for validation (no augmentation)
    val_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        validation_split=VALIDATION_SPLIT,
    )

    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode="categorical",
        subset="training",
        shuffle=True,
        seed=42,
    )

    val_generator = val_datagen.flow_from_directory(
        train_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode="categorical",
        subset="validation",
        shuffle=False,
        seed=42,
    )

    print(f"  Train samples : {train_generator.samples}")
    print(f"  Val   samples : {val_generator.samples}")
    print(f"  Classes found : {list(train_generator.class_indices.keys())}")

    return train_generator, val_generator


def get_test_generator(test_dir: str = TEST_DIR,
                       batch_size: int = BATCH_SIZE,
                       img_size: tuple = IMG_SIZE):
    """
    Build a test generator (no augmentation, no shuffle).
    Used for final model evaluation.
    """
    test_datagen = ImageDataGenerator(rescale=1.0 / 255)

    test_generator = test_datagen.flow_from_directory(
        test_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode="categorical",
        shuffle=False,
    )

    print(f"  Test samples : {test_generator.samples}")
    return test_generator


# ──────────────────────────────────────────────────────────────────────────────
# Single-image preprocessing (used by predict_fruit.py and app.py)
# ──────────────────────────────────────────────────────────────────────────────

def preprocess_image(img_path: str, img_size: tuple = IMG_SIZE):
    """
    Load a single image from disk, resize, and normalise to [0, 1].
    Returns a (1, H, W, 3) numpy array ready for model.predict().
    """
    import numpy as np
    from tensorflow.keras.preprocessing import image as keras_image

    img = keras_image.load_img(img_path, target_size=img_size)
    arr = keras_image.img_to_array(img)        # (H, W, 3)  float32
    arr = arr / 255.0                          # normalise
    return arr[np.newaxis, ...]                # add batch dim → (1, H, W, 3)


def preprocess_pil_image(pil_img, img_size: tuple = IMG_SIZE):
    """
    Preprocess a PIL Image object (used by the Streamlit app).
    Returns a (1, H, W, 3) numpy array.
    """
    import numpy as np
    from PIL import Image

    pil_img = pil_img.convert("RGB").resize(img_size)
    arr = np.array(pil_img, dtype="float32") / 255.0
    return arr[np.newaxis, ...]
