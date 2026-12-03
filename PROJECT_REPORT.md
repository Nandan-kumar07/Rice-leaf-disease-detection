# Rice Leaf Disease Detection and Classification Using Deep Learning

## Project report

**Project type:** Individual  
**Programming language:** Python  
**Deep-learning framework:** TensorFlow / Keras  
**Model:** Convolutional Neural Network (CNN)  
**Web interface:** Flask, HTML, and CSS  
**Dataset:** A Rice Leaf Disease Image Dataset for Multi-Class  

> Replace the student, institution, course, and submission-date placeholders on the cover page before submitting. Results below are from the model trained in this project, not from an independent test set.

## Cover page details

**Submitted by:** [Student name]  
**Roll number:** [Roll number]  
**Department / institution:** [Department and institution]  
**Course / supervisor:** [Course or supervisor]  
**Academic year:** [Academic year]  
**Submission date:** [Date]  

## Abstract

Rice crop diseases can damage plant health and reduce agricultural yield. This project implements an image-classification system that uses a convolutional neural network (CNN) to classify rice leaf images into ten dataset categories: Healthy and nine disease classes. Images are organized in class-named folders, resized and normalized, and augmented during training. A TensorFlow/Keras model is trained using a seeded 80/20 training and validation split. The best checkpoint achieved **80.55% validation accuracy** on the validation portion of the supplied dataset. A Flask web application loads the trained model, accepts a leaf image upload, and displays the three most likely classes with their model confidence scores. The result is intended for educational demonstration; it is not an expert agricultural diagnosis.

**Keywords:** Rice leaf, plant disease classification, CNN, deep learning, TensorFlow, Keras, Flask, image classification.

## 1. Introduction

Rice is an important food crop, and leaf diseases may affect plant growth and crop productivity. Examining leaf images with a computer-vision model is one way to explore automated plant-disease recognition. This project applies supervised image classification to a supplied dataset of rice leaf images.

The solution includes two parts:

1. A CNN training pipeline that learns to associate leaf-image patterns with dataset class labels.
2. A Flask web application that uses the saved model to classify an uploaded image.

The model predicts dataset categories from image appearance. It does not establish a confirmed diagnosis or recommend treatment.

## 2. Problem statement

Manually identifying a rice leaf condition from an image may require experience and can be time-consuming. The project explores whether a CNN can learn useful visual patterns from labelled examples and provide a quick predicted class through a simple web interface.

## 3. Objectives

- Organize and load labelled rice leaf images from class-specific folders.
- Build and train a multi-class CNN using TensorFlow/Keras.
- Apply image scaling and data augmentation during model training.
- Measure model performance on a held-out validation split.
- Save the best model and its class-name mapping.
- Build a Flask interface for uploading an image and viewing the top predictions.

## 4. Scope

The project covers image classification for the ten classes present in the supplied dataset. The web interface accepts supported image uploads and displays the model's three highest-scoring classes. The work does not include field deployment, disease-treatment advice, expert diagnosis, an independent external test set, or evaluation across different cameras and growing conditions.

## 5. Dataset

The supplied dataset contains **6,712 images** in ten class folders. Folder names are used as labels; the script sorts the class names alphabetically to define the output-index mapping.

| Class folder | Images |
|---|---:|
| bacterial_leaf_blight | 785 |
| brown_spot | 761 |
| Healthy | 753 |
| leaf_blast | 521 |
| leaf_scald | 514 |
| narrow_brown_spot | 767 |
| neck_blast | 677 |
| rice_hispa | 770 |
| sheath_blight | 608 |
| tungro | 556 |
| **Total** | **6,712** |

The dataset is not perfectly balanced: the largest folder has 785 images and the smallest has 514. The training script uses a seeded, shuffled 80/20 split. This produced **5,370 training images** and **1,342 validation images** in the recorded run. The split is not a separate external test set and is not guaranteed to be stratified.

## 6. Tools and technologies

| Component | Technology |
|---|---|
| Language | Python |
| Neural-network framework | TensorFlow 2.16.1 / Keras |
| Web server and routing | Flask |
| Image loading and processing | Pillow |
| Numerical arrays | NumPy |
| User interface | HTML and CSS |
| Development / training target | Local Python environment or Google Colab |

The recorded full-dataset training run used the local CPU; no GPU device was available.

## 7. Methodology

### 7.1 Image loading and preprocessing

1. The loader discovers supported image files inside each class folder and infers integer labels from folder names.
2. It creates a seeded shuffled split containing 80% training and 20% validation data.
3. Images are resized to **96 × 96 pixels** for the recorded trained model and loaded as RGB.
4. The model's rescaling layer maps pixel values from the 0–255 range to 0–1.
5. Random horizontal flips, rotations, and zooms are applied by the model during training to augment the training examples.

The training script's defaults are 128 × 128 pixels and batch size 32. The model reported in this document was trained with explicit settings of 96 × 96 pixels, batch size 64, and 20 epochs; the web application reads the saved model's input dimensions.

### 7.2 CNN architecture

The implemented model has three convolutional blocks:

| Block | Convolution layers | Filters | Other layers |
|---|---|---:|---|
| 1 | Two 3 × 3 convolutions | 32 | Batch normalization and ReLU after each convolution; 2 × 2 max pooling; dropout 0.15 |
| 2 | Two 3 × 3 convolutions | 64 | Batch normalization and ReLU after each convolution; 2 × 2 max pooling; dropout 0.15 |
| 3 | Two 3 × 3 convolutions | 128 | Batch normalization and ReLU after each convolution; 2 × 2 max pooling; dropout 0.15 |

After the convolutional blocks, global average pooling reduces the spatial feature maps, a 128-unit ReLU dense layer learns a compact representation, and dropout 0.35 is applied before the final 10-unit softmax layer.

The softmax outputs one score per class. These scores are used to rank the classes displayed by the web app.

### 7.3 Training configuration

| Setting | Recorded value |
|---|---|
| Training images | 5,370 |
| Validation images | 1,342 |
| Image size | 96 × 96 RGB |
| Batch size | 64 |
| Maximum epochs | 20 |
| Random seed | 42 |
| Optimizer | Adam |
| Initial learning rate | 0.001 |
| Loss | Sparse categorical cross-entropy |
| Main metric | Accuracy |
| Checkpoint selection | Highest validation accuracy |
| Early stopping | Validation loss, patience 5, restore best weights |
| Learning-rate reduction | Validation loss, factor 0.5, patience 2, minimum 0.000001 |

### 7.4 Web application workflow

1. The user opens the Flask application and selects a leaf image.
2. The application checks the file extension and image validity, applies EXIF orientation, converts it to RGB, and resizes it to the saved model's input size.
3. The saved CNN generates class scores.
4. The application shows the top prediction and up to two alternative classes with their scores.

Uploads are limited to 8 MB. Supported extensions are JPG, JPEG, PNG, BMP, and GIF. Images above the configured pixel-dimension limit are rejected. The application expects the trained model and matching class-name file in the `models` directory.

## 8. Results

The full training script completed all 20 epochs on the supplied data. The best checkpoint was selected at **epoch 16** (epoch numbering in the CSV is zero-based).

| Measure | Result |
|---|---:|
| Training accuracy at the final epoch | 89.20% |
| Best validation accuracy | **80.55%** |
| Validation loss at the best checkpoint | 0.6261 |
| Validation accuracy at the final epoch | 79.81% |

The saved model was also exercised through the Flask interface using an example image from the `Healthy` folder. It returned **Healthy (95.2%)**, followed by Leaf Blast (2.8%) and Brown Spot (1.8%). This is a demonstration of the prediction flow only; it is not an independent accuracy measurement because the example was drawn from the supplied dataset.

The training history is saved in `models/training_history.csv`. The best model is saved as `models/rice_leaf_model.keras`, and the label order is stored in `models/class_names.json`.

### Interpretation

The best validation accuracy is a useful initial result for this project, but it should not be presented as a general real-world accuracy guarantee. Validation results can depend on the dataset, split, image conditions, and class distribution. No independent test set, per-class precision/recall, F1-score, or confusion matrix was produced in this run.

## 9. Running the project

Run these commands from a **Bash** terminal such as Git Bash:

```bash
cd /d/DL
./venv/Scripts/python.exe app.py
```

In PowerShell, use:

```powershell
cd D:\DL
.\venv\Scripts\python.exe app.py
```

Open `http://127.0.0.1:5000` in a browser. Keep the terminal open while using the app; press Ctrl+C to stop the server.

To retrain the model from the project directory:

```bash
./venv/Scripts/python.exe train.py --epochs 20 --batch-size 64 --image-size 96
```

The dataset must remain in the configured default folder or be provided with `--data-dir`.

## 10. Project files

| File or folder | Purpose |
|---|---|
| `train.py` | Dataset validation, CNN definition, training, evaluation, and model saving |
| `app.py` | Flask routes, image validation and preprocessing, and model prediction |
| `templates/index.html` | Upload form and prediction results |
| `static/style.css` | Web page styling |
| `models/rice_leaf_model.keras` | Saved best-performing Keras model |
| `models/class_names.json` | Mapping from model output indices to class names |
| `models/training_history.csv` | Per-epoch training and validation metrics |
| `tests/test_app.py` | Tests for image prediction, unsupported file types, and missing model handling |
| `requirements.txt` | Python dependency list |

## 11. Limitations

- Evaluation used a validation split from the same supplied dataset; there was no independent test dataset.
- A random 80/20 split is not necessarily stratified, and images from the same source or capture conditions may appear in both subsets.
- Folder counts are uneven, which can affect learning and class-specific performance.
- Overall accuracy does not show whether performance is good for every class. A confusion matrix and per-class precision, recall, and F1-score are needed for a fuller evaluation.
- The model only knows the ten labels it was trained on. An unrelated image or an unseen disease may still receive one of those labels.
- Image quality, lighting, background, camera, crop stage, and disease severity can affect predictions.
- A high softmax score is not a calibrated probability or proof of a correct diagnosis.
- The project is educational and is not a substitute for advice from a qualified agricultural expert.

## 12. Future improvements

- Collect a separate, representative test set and evaluate it only after model selection.
- Report a confusion matrix and per-class precision, recall, F1-score, and support.
- Use stratified splitting and inspect possible duplicate or near-duplicate images across splits.
- Explore class weighting or targeted data collection for underrepresented categories.
- Compare the baseline CNN with transfer-learning models and tune image size and augmentation.
- Test on images collected under varied field conditions and have labels reviewed by domain experts.
- Add an uncertainty or out-of-distribution warning for low-confidence or unfamiliar images.
- Deploy behind a production-ready web server with appropriate security and monitoring if the project moves beyond local demonstration.

## 13. Conclusion

This project demonstrates an end-to-end deep-learning image-classification workflow for ten rice-leaf dataset categories. A TensorFlow/Keras CNN was trained, its best checkpoint and label mapping were saved, and a Flask application was connected to the model for interactive predictions. The recorded best validation accuracy was 80.55%. The result is suitable as a project baseline and demonstration; more rigorous independent evaluation and expert review are needed before relying on predictions in agricultural decisions.
