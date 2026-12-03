# Rice Leaf Disease Detection and Classification

An individual deep-learning project that trains a TensorFlow/Keras CNN to classify rice leaf images into the ten classes in the supplied dataset, then serves predictions through a Flask web interface.

## Dataset

The supplied folder is expected to contain one subfolder per class:

```text
A Rice Leaf Disease Image Dataset for Multi-Class/
  bacterial_leaf_blight/
  brown_spot/
  Healthy/
  leaf_blast/
  leaf_scald/
  narrow_brown_spot/
  neck_blast/
  rice_hispa/
  sheath_blight/
  tungro/
```

The training script reads class names from the subfolder names. It uses an 80/20 training/validation split, seeded for repeatability. The supplied dataset contains 6,712 images across these ten folders.

## Run locally on Windows

Open PowerShell in this project folder and create the environment if needed:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The project already includes a `venv` in the supplied workspace; activate it with `.\venv\Scripts\Activate.ps1` instead if you want to use that environment.

Train the CNN:

```powershell
python train.py
```

To select another dataset location or adjust training:

```powershell
python train.py --data-dir "D:\path\to\dataset" --epochs 20 --batch-size 32 --image-size 128
```

The best validation-accuracy model and supporting files are saved in `models/`:

```text
models/rice_leaf_model.keras
models/class_names.json
models/training_history.csv
```

Start the web application after training:

```powershell
python app.py
```

Open http://127.0.0.1:5000 and upload a JPG, JPEG, PNG, BMP, or GIF image.

## Train in Google Colab

1. Upload this project and the dataset folder to Google Drive, preserving the folder structure above.
2. In a Colab notebook, mount Drive and install requirements:

   ```python
   from google.colab import drive
   drive.mount("/content/drive")
   %cd /content/drive/MyDrive/DL
   !pip install -r requirements.txt
   ```

3. Train using the dataset's Drive path:

   ```python
   !python train.py --data-dir "/content/drive/MyDrive/DL/A Rice Leaf Disease Image Dataset for Multi-Class" --epochs 20
   ```

4. Download/copy the resulting `models/` folder beside `app.py` on the computer where you will run Flask. The Flask application itself runs locally; don't expose its development server publicly.

For best training speed, select a GPU runtime in **Runtime → Change runtime type → T4 GPU** before training. The script can also run on CPU, but training will take longer.

## Model and prediction notes

- The CNN uses image augmentation during training, batch normalization, dropout, early stopping, and learning-rate reduction.
- Inputs are resized to 128×128 RGB; scaling is part of the saved model, so the web application sends pixel values without separate normalization.
- `class_names.json` is written with the model to ensure prediction indices use the correct folder-name mapping.
- This is an educational image classifier and should not be used as the sole basis for agricultural treatment decisions.
