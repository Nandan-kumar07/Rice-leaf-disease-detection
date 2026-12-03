"""Flask interface for the trained rice leaf disease classifier."""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
from typing import Protocol

import numpy as np
from flask import Flask, render_template, request
from PIL import Image, ImageOps, UnidentifiedImageError


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "models" / "rice_leaf_model.keras"
CLASS_NAMES_PATH = PROJECT_DIR / "models" / "class_names.json"
IMAGE_SIZE = 128
MAX_UPLOAD_BYTES = 8 * 1024 * 1024
ALLOWED_EXTENSIONS = {".bmp", ".gif", ".jpeg", ".jpg", ".png"}


class Predictor(Protocol):
    def predict(self, x: np.ndarray, verbose: int = 0) -> np.ndarray: ...


def create_app(
    model_path: Path = MODEL_PATH,
    class_names_path: Path = CLASS_NAMES_PATH,
    *,
    predictor: Predictor | None = None,
    class_names: list[str] | None = None,
) -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES

    if predictor is None:
        if not model_path.is_file() or not class_names_path.is_file():
            missing = [
                str(path)
                for path in (model_path, class_names_path)
                if not path.is_file()
            ]
            app.config["MODEL_STATUS"] = (
                "Model files are missing: "
                + ", ".join(missing)
                + ". Run `python train.py` first."
            )
        else:
            import tensorflow as tf

            predictor = tf.keras.models.load_model(model_path)
            class_names = json.loads(class_names_path.read_text(encoding="utf-8"))
    if predictor is not None and class_names is None:
        raise ValueError("Class names are required when a predictor is provided.")
    if class_names is not None and (
        not isinstance(class_names, list)
        or not class_names
        or not all(isinstance(name, str) for name in class_names)
    ):
        raise ValueError("class_names.json must contain a non-empty list of strings.")

    image_size = IMAGE_SIZE
    if predictor is not None:
        input_shape = getattr(predictor, "input_shape", None)
        if (
            isinstance(input_shape, (tuple, list))
            and len(input_shape) == 4
            and isinstance(input_shape[1], int)
        ):
            image_size = input_shape[1]
        output_shape = getattr(predictor, "output_shape", None)
        if (
            isinstance(output_shape, (tuple, list))
            and output_shape
            and isinstance(output_shape[-1], int)
            and len(class_names) != output_shape[-1]
        ):
            raise ValueError(
                "Number of class names does not match model output classes."
            )

    app.config["PREDICTOR"] = predictor
    app.config["CLASS_NAMES"] = class_names
    app.config["IMAGE_SIZE"] = image_size
    app.config.setdefault("MODEL_STATUS", "Model is ready.")

    @app.errorhandler(413)
    def upload_too_large(_error: Exception):
        return (
            render_template(
                "index.html",
                model_status=app.config["MODEL_STATUS"],
                error="The image is too large. Maximum upload size is 8 MB.",
            ),
            413,
        )

    @app.route("/", methods=["GET", "POST"])
    def index():
        if request.method == "GET":
            return render_template("index.html", model_status=app.config["MODEL_STATUS"])

        uploaded_file = request.files.get("image")
        if uploaded_file is None or not uploaded_file.filename:
            return render_template(
                "index.html",
                model_status=app.config["MODEL_STATUS"],
                error="Choose an image to classify.",
            ), 400
        if Path(uploaded_file.filename).suffix.lower() not in ALLOWED_EXTENSIONS:
            return render_template(
                "index.html",
                model_status=app.config["MODEL_STATUS"],
                error="Unsupported file type. Upload a JPG, JPEG, PNG, BMP, or GIF image.",
            ), 400

        predictor = app.config["PREDICTOR"]
        if predictor is None:
            return render_template(
                "index.html",
                model_status=app.config["MODEL_STATUS"],
                error="Train the model before uploading an image.",
            ), 503

        try:
            with Image.open(BytesIO(uploaded_file.read())) as source_image:
                if source_image.width * source_image.height > 30_000_000:
                    raise ValueError("Image dimensions are too large.")
                image = ImageOps.exif_transpose(source_image).convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError):
            return render_template(
                "index.html",
                model_status=app.config["MODEL_STATUS"],
                error="The uploaded file is not a valid, supported image.",
            ), 400

        image = image.resize((app.config["IMAGE_SIZE"], app.config["IMAGE_SIZE"]))
        image_array = np.asarray(image, dtype=np.float32)[np.newaxis, ...]
        probabilities = predictor.predict(image_array, verbose=0)[0]
        names = app.config["CLASS_NAMES"]
        if len(probabilities) != len(names):
            raise ValueError("Model output does not match the saved class names.")
        results = sorted(
            (
                {
                    "name": names[index].replace("_", " ").title(),
                    "confidence": float(probability),
                }
                for index, probability in enumerate(probabilities)
            ),
            key=lambda result: result["confidence"],
            reverse=True,
        )[:3]
        return render_template(
            "index.html",
            model_status=app.config["MODEL_STATUS"],
            prediction=results[0],
            alternatives=results[1:],
        )

    return app


app = create_app()


if __name__ == "__main__":
    app.run(debug=False)
