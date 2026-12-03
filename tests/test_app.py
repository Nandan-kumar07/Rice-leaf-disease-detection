import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from app import create_app


class FixedPredictor:
    def predict(self, _images, verbose=0):
        return np.array([[0.1, 0.9]])


class RiceLeafAppTests(unittest.TestCase):
    def setUp(self):
        self.app = create_app(
            predictor=FixedPredictor(),
            class_names=["brown_spot", "Healthy"],
        )
        self.app.testing = True
        self.client = self.app.test_client()

    def test_valid_image_returns_predicted_class(self):
        image_buffer = io.BytesIO()
        Image.new("RGB", (20, 20), color="green").save(image_buffer, format="JPEG")
        image_buffer.seek(0)

        response = self.client.post(
            "/",
            data={"image": (image_buffer, "leaf.jpg")},
            content_type="multipart/form-data",
        )

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Healthy", response.data)
        self.assertIn(b"90.0% confidence", response.data)

    def test_rejects_unsupported_file_extension(self):
        response = self.client.post(
            "/",
            data={"image": (io.BytesIO(b"not an image"), "leaf.txt")},
            content_type="multipart/form-data",
        )

        self.assertEqual(response.status_code, 400)
        self.assertIn(b"Unsupported file type", response.data)

    def test_missing_model_returns_actionable_error(self):
        with tempfile.TemporaryDirectory() as directory:
            missing_app = create_app(
                model_path=Path(directory) / "missing.keras",
                class_names_path=Path(directory) / "missing.json",
            )
            image_buffer = io.BytesIO()
            Image.new("RGB", (20, 20), color="green").save(
                image_buffer, format="JPEG"
            )
            image_buffer.seek(0)

            response = missing_app.test_client().post(
                "/",
                data={"image": (image_buffer, "leaf.jpg")},
                content_type="multipart/form-data",
            )

        self.assertEqual(response.status_code, 503)
        self.assertIn(b"Run `python train.py` first", response.data)


if __name__ == "__main__":
    unittest.main()
