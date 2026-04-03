"""
Train a simple FER2013 emotion classifier.
Expected folder format:
fer2013/
  train/
    angry/
    disgust/
    fear/
    happy/
    sad/
    surprise/
    neutral/
  test/
    angry/
    disgust/
    fear/
    happy/
    sad/
    surprise/
    neutral/

Run:
python train_emotion_model.py --data_dir fer2013 --epochs 20
"""
from __future__ import annotations
import argparse
from pathlib import Path
import json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--img_size", type=int, default=48)
    parser.add_argument("--batch_size", type=int, default=64)
    args = parser.parse_args()

    import tensorflow as tf
    from tensorflow.keras import layers, models

    data_dir = Path(args.data_dir)
    train_dir = data_dir / "train"
    test_dir = data_dir / "test"
    model_dir = Path("model")
    model_dir.mkdir(exist_ok=True)

    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        labels="inferred",
        label_mode="categorical",
        color_mode="grayscale",
        batch_size=args.batch_size,
        image_size=(args.img_size, args.img_size),
        shuffle=True,
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        labels="inferred",
        label_mode="categorical",
        color_mode="grayscale",
        batch_size=args.batch_size,
        image_size=(args.img_size, args.img_size),
        shuffle=False,
    )

    class_names = train_ds.class_names

    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.cache().prefetch(AUTOTUNE)
    val_ds = val_ds.cache().prefetch(AUTOTUNE)

    data_aug = tf.keras.Sequential([
        layers.Rescaling(1./255),
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.05),
        layers.RandomZoom(0.05),
    ])

    model = models.Sequential([
        layers.Input(shape=(args.img_size, args.img_size, 1)),
        data_aug,
        layers.Conv2D(32, 3, activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),
        layers.Conv2D(128, 3, activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D(),
        layers.Dropout(0.3),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dropout(0.4),
        layers.Dense(len(class_names), activation="softmax"),
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(model_dir / "emotion_model.h5"),
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
        ),
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=5, restore_best_weights=True),
    ]

    history = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=callbacks)

    with (model_dir / "labels.json").open("w", encoding="utf-8") as f:
        json.dump(class_names, f, indent=2)

    print("Saved model to model/emotion_model.h5")
    print("Saved labels to model/labels.json")


if __name__ == "__main__":
    main()
