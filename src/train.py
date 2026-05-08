# train.py - Train a MobileNetV2-based fruit classifier via Transfer Learning

import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tensorflow as tf
from tensorflow.keras import Model
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import (GlobalAveragePooling2D, Dense,
                                     Dropout, BatchNormalization)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import (ModelCheckpoint, EarlyStopping,
                                        ReduceLROnPlateau)

from src.config import (IMG_SIZE, BATCH_SIZE, EPOCHS, LEARNING_RATE,
                        MODEL_PATH, MODEL_DIR, TRAIN_DIR, TEST_DIR)
from src.preprocessing import get_train_val_generators, get_test_generator
from src.utils import plot_training_history, evaluate_model, ensure_dirs


# ──────────────────────────────────────────────────────────────────────────────
# Build model
# ──────────────────────────────────────────────────────────────────────────────

def build_model(num_classes: int) -> Model:
    """
    MobileNetV2 base (ImageNet weights, frozen) + custom classification head.
    """
    base = MobileNetV2(
        input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
        include_top=False,
        weights="imagenet",
    )
    base.trainable = False          # freeze all base layers initially

    # Custom head
    x = base.output
    x = GlobalAveragePooling2D()(x)
    x = BatchNormalization()(x)
    x = Dense(256, activation="relu")(x)
    x = Dropout(0.4)(x)
    x = Dense(128, activation="relu")(x)
    x = Dropout(0.3)(x)
    outputs = Dense(num_classes, activation="softmax")(x)

    model = Model(inputs=base.input, outputs=outputs)
    return model, base


def fine_tune_model(model, base_model, num_unfreeze: int = 30):
    """
    Unfreeze the last `num_unfreeze` layers of the base for fine-tuning.
    Use a lower learning rate after calling this.
    """
    base_model.trainable = True
    for layer in base_model.layers[:-num_unfreeze]:
        layer.trainable = False
    return model


# ──────────────────────────────────────────────────────────────────────────────
# Main training routine
# ──────────────────────────────────────────────────────────────────────────────

def main():
    ensure_dirs()

    print("\n🔍  Loading data generators …")
    train_gen, val_gen = get_train_val_generators()
    num_classes = len(train_gen.class_indices)
    print(f"  Number of classes: {num_classes}")

    # ── Phase 1 : train head only ──────────────────────────────────────────
    print("\n🏗️   Building MobileNetV2 model …")
    model, base_model = build_model(num_classes)

    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    os.makedirs(MODEL_DIR, exist_ok=True)

    callbacks = [
        ModelCheckpoint(
            filepath=MODEL_PATH,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        EarlyStopping(
            monitor="val_loss",
            patience=7,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1,
        ),
    ]

    print("\n🚀  Phase 1 – Training classification head …")
    history1 = model.fit(
        train_gen,
        steps_per_epoch=max(1, train_gen.samples // BATCH_SIZE),
        epochs=EPOCHS // 2,
        validation_data=val_gen,
        validation_steps=max(1, val_gen.samples // BATCH_SIZE),
        callbacks=callbacks,
    )

    # ── Phase 2 : fine-tune top layers ────────────────────────────────────
    print("\n🔧  Phase 2 – Fine-tuning base layers …")
    model = fine_tune_model(model, base_model, num_unfreeze=30)

    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE / 10),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    history2 = model.fit(
        train_gen,
        steps_per_epoch=max(1, train_gen.samples // BATCH_SIZE),
        epochs=EPOCHS // 2,
        validation_data=val_gen,
        validation_steps=max(1, val_gen.samples // BATCH_SIZE),
        callbacks=callbacks,
    )

    # ── Merge histories for plotting ───────────────────────────────────────
    class MergedHistory:
        def __init__(self, h1, h2):
            self.history = {
                k: h1.history[k] + h2.history[k]
                for k in h1.history
            }

    merged = MergedHistory(history1, history2)
    plot_training_history(merged)

    # ── Evaluate on test set (if available and non-empty) ─────────────────
    if os.path.exists(TEST_DIR):
        test_gen = get_test_generator()
        if test_gen.samples == 0:
            print("\n⚠️   Test set folders exist but contain NO images.")
            print("     Skipping evaluation.")
            print("     → Add images to  MY_data/test/<FruitName>/  and re-run train.py.")
        else:
            print("\n📈  Evaluating on test set …")
            best_model = tf.keras.models.load_model(MODEL_PATH)
            evaluate_model(best_model, test_gen)
    else:
        print("\n⚠️   No test set found – skipping evaluation.")

    print(f"\n✅  Training complete!  Best model saved → {MODEL_PATH}")


if __name__ == "__main__":
    main()
