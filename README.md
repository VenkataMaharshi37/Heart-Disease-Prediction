# Face-Recognition-Prediction

# Face Recognition Prediction using Machine Learning

readme_content = """
# Facial Emotion Recognition using EfficientNetB4 on RAF-DB Dataset

## Project Overview

This project implements a Facial Emotion Recognition (FER) system using Deep Learning and Transfer Learning techniques. The model is trained on the RAF-DB dataset and classifies facial expressions into seven emotion categories.

---

## Dataset

Dataset: RAF-DB (Real-world Affective Faces Database)

Emotion Classes:
- Angry
- Disgust
- Fear
- Happy
- Sad
- Surprise
- Neutral

---

## Step 1: Dataset Download

The dataset is downloaded from Kaggle and extracted into the working directory.

Commands Used:

- Download RAF-DB dataset
- Extract ZIP file
- Verify folder structure

Purpose:
To prepare the dataset for training and testing.

---

## Step 2: Import Required Libraries

The project uses the following libraries:

- TensorFlow and Keras for Deep Learning
- NumPy for numerical operations
- OpenCV for image processing and face detection
- Matplotlib for visualization
- Scikit-learn for class weight calculation

Purpose:
These libraries provide all tools required for preprocessing, training, evaluation, and prediction.

---

## Step 3: Data Preprocessing and Augmentation

ImageDataGenerator is used for image preprocessing.

Techniques Applied:

- Rotation
- Zoom
- Width Shift
- Height Shift
- Shear Transformation
- Brightness Adjustment
- Horizontal Flip
- Validation Split

Purpose:
To increase dataset diversity and reduce overfitting.

Image Size:
380 x 380

Batch Size:
32

---

## Step 4: Loading Dataset

The dataset is loaded using flow_from_directory().

Three datasets are created:

1. Training Dataset
2. Validation Dataset
3. Testing Dataset

Purpose:
To feed images into the neural network in batches.

---

## Step 5: Building the Model

Base Model:
EfficientNetB4 (Pretrained on ImageNet)

Configuration:

- include_top=False
- input_shape=(380,380,3)

Purpose:
EfficientNetB4 extracts high-level facial features from images.

---

## Step 6: Custom Classification Layers

The following layers are added:

- GlobalAveragePooling2D
- BatchNormalization
- Dense(1024)
- Dropout(0.5)
- Dense(512)
- Dropout(0.4)
- Dense(256)
- Dropout(0.3)
- Softmax Output Layer

Purpose:
To classify extracted features into emotion categories.

---

## Step 7: Model Compilation

Optimizer:
Adam

Learning Rate:
0.00005

Loss Function:
Categorical Crossentropy

Metric:
Accuracy

Purpose:
Configure the training process.

---

## Step 8: Callbacks

EarlyStopping:
Stops training when validation accuracy stops improving.

ReduceLROnPlateau:
Reduces learning rate automatically when validation loss stops improving.

ModelCheckpoint:
Saves the best model during training.

Purpose:
Improve training efficiency and prevent overfitting.

---

## Step 9: Class Weight Calculation

Class weights are calculated using compute_class_weight().

Purpose:
Handle class imbalance and improve performance on minority classes.

---

## Step 10: Initial Training

The EfficientNetB4 base model is frozen.

Training Epochs:
35

Purpose:
Train only the newly added classification layers.

---

## Step 11: Fine-Tuning

The last layers of EfficientNetB4 are unfrozen.

Training Epochs:
20

Learning Rate:
0.00001

Purpose:
Improve model performance by adapting EfficientNet features to RAF-DB data.

---

## Step 12: Model Evaluation

The trained model is evaluated on the test dataset.

Metrics:

- Test Loss
- Test Accuracy

Purpose:
Measure final model performance.

---

## Step 13: Accuracy Visualization

Training and validation accuracy are plotted using Matplotlib.

Purpose:
Visualize model learning and detect overfitting.

---

## Step 14: Saving the Model

Model File:
final_rafdb_model.keras

Purpose:
Save the trained model for future use.

---

## Step 15: Emotion Prediction on New Images

Prediction Process:

1. Load image using OpenCV.
2. Detect face using Haar Cascade.
3. Crop detected face.
4. Resize image.
5. Normalize pixel values.
6. Predict emotion using trained model.
7. Display emotion label on image.

Output:
Predicted emotion along with face bounding box.

---

## Technologies Used

- Python
- TensorFlow
- Keras
- EfficientNetB4
- OpenCV
- NumPy
- Matplotlib
- Scikit-learn

---

## Future Enhancements

- Real-Time Webcam Emotion Recognition
- EfficientNetV2 Implementation
- Mobile Deployment
- Web Application Deployment
- Model Optimization

---

## Author

Mettela Venkata Maharshi

B.Tech - Computer Science and Engineering

Facial Emotion Recognition using Deep Learning and EfficientNetB4
"""
