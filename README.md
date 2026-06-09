# Facial Emotion Recognition Using EfficientNetB4

## Project Overview

This project is a Facial Emotion Recognition System developed using the RAF-DB dataset and EfficientNetB4. The model classifies facial expressions into seven emotion categories.

## Project Structure

Facial-Emotion-Recognition/
│
├── README.md
├── requirements.txt
├── notebooks/
│   └── Facial_Emotion_Recognition.ipynb
├── models/
│   └── final_rafdb_model.keras
├── dataset/
│   ├── train/
│   └── test/
├── images/
└── results/
## Dataset

The RAF-DB dataset contains facial images labeled with seven emotions:

- Angry
- Disgust
- Fear
- Happy
- Sad
- Surprise
- Neutral

## Technologies Used

- Python
- TensorFlow
- Keras
- EfficientNetB4
- OpenCV
- NumPy
- Matplotlib

## Model Architecture

The project uses EfficientNetB4 as the base model with transfer learning.

## Step 1: Download and Extract Dataset

### Code

!kaggle datasets download -d shuvoalok/raf-db-dataset
!unzip raf-db-dataset.zip

### Explanation

This step downloads the RAF-DB facial emotion dataset from Kaggle and extracts all files into the Google Colab environment.

---

## Step 2: Verify Dataset Location

### Code

!ls /content
!find /content -type d

### Explanation

These commands display available files and folders to verify that the dataset has been downloaded and extracted successfully.

---

## Step 3: Import Required Libraries

### Code

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

### Explanation

TensorFlow is used for building and training the deep learning model, NumPy handles numerical operations, and Matplotlib is used for plotting graphs.

---

## Step 4: Import Deep Learning Components

### Code

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import EfficientNetB4
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.optimizers import Adam

### Explanation

These modules are used to create the EfficientNetB4 model, perform data augmentation, add custom layers, and manage the training process.

---

## Step 5: Define Dataset Paths

### Code

train_dir="/content/DATASET/train"
test_dir="/content/DATASET/test"

### Explanation

The training and testing dataset locations are stored in variables for easy access throughout the project.

---

## Step 6: Create Data Augmentation Pipeline

### Code

train_datagen=ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range=30,
    zoom_range=0.3,
    width_shift_range=0.3,
    height_shift_range=0.3,
    shear_range=0.3,
    brightness_range=[0.8,1.2],
    horizontal_flip=True,
    validation_split=0.2
)

### Explanation

Data augmentation increases dataset diversity by creating modified versions of images. This helps reduce overfitting and improves model performance.

---

## Step 7: Load Training, Validation and Test Data

### Code

train_data=train_datagen.flow_from_directory(...)
val_data=train_datagen.flow_from_directory(...)
test_data=test_datagen.flow_from_directory(...)

### Explanation

Images are loaded in batches from the dataset folders. Training data is used for learning, validation data monitors performance during training, and test data evaluates the final model.

---

## Step 8: Load EfficientNetB4

### Code

base_model=EfficientNetB4(
    weights='imagenet',
    include_top=False,
    input_shape=(380,380,3)
)

### Explanation

EfficientNetB4 is a pre-trained Convolutional Neural Network. Using ImageNet weights allows the model to leverage previously learned image features.

---

## Step 9: Freeze Pre-trained Layers

### Code

base_model.trainable=False

### Explanation

All EfficientNetB4 layers are frozen initially so that only the newly added classification layers are trained.

---

## Step 10: Build Classification Model

### Code

model=Sequential([
    base_model,
    GlobalAveragePooling2D(),
    BatchNormalization(),
    Dense(1024,activation='relu'),
    Dropout(0.5),
    Dense(512,activation='relu'),
    Dropout(0.4),
    Dense(256,activation='relu'),
    Dropout(0.3),
    Dense(train_data.num_classes,activation='softmax')
])

### Explanation

Custom layers are added on top of EfficientNetB4 to classify facial expressions into seven emotion categories.

---

## Step 11: Compile Model

### Code

model.compile(
    optimizer=Adam(learning_rate=0.00005),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

### Explanation

The model uses the Adam optimizer and categorical cross-entropy loss because emotion recognition is a multi-class classification problem.

---

## Step 12: Configure Training Callbacks

### Code

EarlyStopping()
ReduceLROnPlateau()
ModelCheckpoint()

### Explanation

These callbacks help stop unnecessary training, reduce learning rate when improvement slows, and save the best-performing model automatically.

---

## Step 13: Handle Class Imbalance

### Code

class_weights=compute_class_weight(...)

### Explanation

Class weights ensure that minority emotion classes receive equal importance during training.

---

## Step 14: Initial Model Training

### Code

history=model.fit(
    train_data,
    validation_data=val_data,
    epochs=35
)

### Explanation

The model learns facial features from the RAF-DB dataset over multiple training epochs.

---

## Step 15: Fine Tuning

### Code

base_model.trainable=True

for layer in base_model.layers[:-20]:
    layer.trainable=False

### Explanation

The final layers of EfficientNetB4 are unfrozen, allowing the model to learn more dataset-specific features.

---

## Step 16: Fine-Tuning Training

### Code

history_fine=model.fit(
    train_data,
    validation_data=val_data,
    epochs=20
)

### Explanation

Additional training improves model accuracy and overall performance.

---

## Step 17: Evaluate Model

### Code

loss,accuracy=model.evaluate(test_data)

### Explanation

The trained model is evaluated on unseen test images to measure generalization performance.

---

## Step 18: Plot Accuracy Graph

### Code

plt.plot(train_acc)
plt.plot(val_acc)

### Explanation

Training and validation accuracy curves help analyze learning behavior and detect overfitting.

---

## Step 19: Save Trained Model

### Code

model.save("final_rafdb_model.keras")

### Explanation

The trained EfficientNetB4 model is saved for future emotion prediction.

---

Emotion Prediction

## Step 20: Load Saved Model

### Code

model=tf.keras.models.load_model(
    "final_rafdb_model.keras"
)

### Explanation

Loads the saved emotion recognition model.

---

## Step 21: Define Emotion Labels

### Code

emotion_labels=[
'Angry',
'Disgust',
'Fear',
'Happy',
'Sad',
'Surprise',
'Neutral'
]

### Explanation

Maps model output indices to actual emotion names.

---

## Step 22: Load Test Image

### Code

img=cv2.imread("/content/surprise.jpg")

### Explanation

Loads a new image for emotion prediction.

---

## Step 23: Detect Faces

### Code

faces=face_cascade.detectMultiScale(...)

### Explanation

OpenCV Haar Cascade detects faces within the image.

---

## Step 24: Preprocess Face Region

### Code

roi=cv2.resize(roi,(48,48))
roi=roi/255.0

### Explanation

The detected face is resized and normalized before being passed to the model.

---

## Step 25: Predict Emotion

### Code

prediction=model.predict(roi)
emotion=emotion_labels[np.argmax(prediction)]

### Explanation

The model predicts the most probable emotion class.

---

## Step 26: Display Result

### Code

cv2.putText(...)
cv2.rectangle(...)

### Explanation

The predicted emotion label is displayed above the detected face, and a bounding box is drawn around it.

## Conclusion

This project uses EfficientNetB4 and transfer learning to classify facial emotions from images. The trained model can detect faces and predict emotions such as Happy, Sad, Angry, Fear, Surprise, Disgust, and Neutral.
