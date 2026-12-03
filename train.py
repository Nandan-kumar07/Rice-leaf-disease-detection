"""Train a CNN to classify rice leaf images stored in class-named folders."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import tensorflow as tf


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = PROJECT_DIR / "A Rice Leaf Disease Image Dataset for Multi-Class"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "models"
IMAGE_SIZE = 128
SEED = 42


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="Folder containing one subfolder per disease class.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Where to save the model, class names, and training history.",
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE)
    return parser.parse_args()


def validate_dataset(data_dir: Path) -> list[str]:
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Dataset folder does not exist: {data_dir}")

    class_names = sorted(path.name for path in data_dir.iterdir() if path.is_dir())
    if len(class_names) < 2:
        raise ValueError(
            "Dataset must contain at least two class subfolders with images."
        )

    supported_extensions = {".bmp", ".gif", ".jpeg", ".jpg", ".png"}
    empty_classes = [
        name
        for name in class_names
        if not any(
            path.is_file() and path.suffix.lower() in supported_extensions
            for path in (data_dir / name).iterdir()
        )
    ]
    if empty_classes:
        raise ValueError(
            "No supported images found in class folder(s): "
            + ", ".join(empty_classes)
        )
    return class_names


def build_model(num_classes: int, image_size: int) -> tf.keras.Model:
    inputs = tf.keras.Input(shape=(image_size, image_size, 3))
    x = tf.keras.layers.Rescaling(1.0 / 255)(inputs)
    x = tf.keras.layers.RandomFlip("horizontal")(x)
    x = tf.keras.layers.RandomRotation(0.08)(x)
    x = tf.keras.layers.RandomZoom(0.1)(x)

    for filters in (32, 64, 128):
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Activation("relu")(x)
        x = tf.keras.layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.Activation("relu")(x)
        x = tf.keras.layers.MaxPooling2D()(x)
        x = tf.keras.layers.Dropout(0.15)(x)

    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.35)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs, name="rice_leaf_cnn")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main() -> None:
    args = parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.image_size < 32:
        raise ValueError("epochs and batch-size must be positive; image-size >= 32.")

    data_dir = args.data_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    class_names = validate_dataset(data_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tf.keras.utils.set_random_seed(SEED)

    train_dataset = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        labels="inferred",
        label_mode="int",
        class_names=class_names,
        image_size=(args.image_size, args.image_size),
        batch_size=args.batch_size,
        validation_split=0.2,
        subset="training",
        seed=SEED,
        shuffle=True,
    )
    validation_dataset = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        labels="inferred",
        label_mode="int",
        class_names=class_names,
        image_size=(args.image_size, args.image_size),
        batch_size=args.batch_size,
        validation_split=0.2,
        subset="validation",
        seed=SEED,
        shuffle=True,
    )

    autotune = tf.data.AUTOTUNE
    train_dataset = train_dataset.prefetch(autotune)
    validation_dataset = validation_dataset.prefetch(autotune)
    model_path = output_dir / "rice_leaf_model.keras"
    model = build_model(len(class_names), args.image_size)
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=model_path,
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-6,
            verbose=1,
        ),
        tf.keras.callbacks.CSVLogger(output_dir / "training_history.csv"),
    ]

    model.fit(
        train_dataset,
        validation_data=validation_dataset,
        epochs=args.epochs,
        callbacks=callbacks,
        shuffle=False,
    )

    best_model = tf.keras.models.load_model(model_path)
    validation_loss, validation_accuracy = best_model.evaluate(
        validation_dataset, verbose=0
    )
    (output_dir / "class_names.json").write_text(
        json.dumps(class_names, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Best model saved to: {model_path}")
    print(f"Class names saved to: {output_dir / 'class_names.json'}")
    print(f"Validation loss: {validation_loss:.4f}")
    print(f"Validation accuracy: {validation_accuracy:.4%}")


if __name__ == "__main__":
    main()
