# Face-Recognition-Prediction
Face Recognition Prediction using Machine Learining
# Face Recognition Prediction using Machine Learning
😀 Face Recognition System Using Deep Learning

📌 Project Overview

The Face Recognition System is a computer vision project that identifies and recognizes human faces from images or live video streams. The system uses Deep Learning and OpenCV techniques to detect faces and compare them with known face images.

This project can be used in:

- Attendance Management Systems
- Security and Surveillance
- Access Control Systems
- Smart Authentication Systems
- Employee Identification

---

🎯 Objectives

- Detect human faces from images or videos.
- Extract facial features using Deep Learning.
- Compare unknown faces with known faces.
- Display the identified person's name.
- Improve security and automation.

---

🧠 Theory

Face Recognition is a biometric technology that identifies individuals based on their facial features.

The process consists of:

1. Face Detection

The system first detects the location of faces in an image.

Example Tools:

- OpenCV Haar Cascade
- DNN Face Detector
- MTCNN

2. Feature Extraction

Unique facial features are extracted from detected faces.

Common Models:

- FaceNet
- VGGFace
- MobileNetV2
- DeepFace

3. Face Matching

The extracted features are compared with stored face encodings.

4. Recognition

The system predicts the identity of the detected person.

---

📊 Dataset

The dataset contains face images of different individuals.

Dataset Structure:

dataset/
│
├── Person1/
│   ├── img1.jpg
│   ├── img2.jpg
│
├── Person2/
│   ├── img1.jpg
│   ├── img2.jpg
│
└── Person3/
    ├── img1.jpg

---

🛠 Technologies Used

- Python
- OpenCV
- NumPy
- Face Recognition Library
- Deep Learning
- Jupyter Notebook
- Google Colab

---

📥 Installation

pip install opencv-python
pip install face_recognition
pip install numpy

---

📂 Project Structure

Face-Recognition-System/
│
├── dataset/
├── images/
├── models/
├── face_recognition.ipynb
├── requirements.txt
└── README.md

---

📥 Import Libraries

import cv2
import face_recognition
import numpy as np

---

📁 Load Known Face

known_image = face_recognition.load_image_file(
    "known_person.jpg"
)

known_encoding = face_recognition.face_encodings(
    known_image
)[0]

---

🤖 Face Recognition Model

known_face_encodings = [known_encoding]
known_face_names = ["Maharshi"]

---

🎥 Real-Time Face Recognition

video_capture = cv2.VideoCapture(0)

while True:

    ret, frame = video_capture.read()

    rgb_frame = frame[:, :, ::-1]

    face_locations = face_recognition.face_locations(
        rgb_frame
    )

    face_encodings = face_recognition.face_encodings(
        rgb_frame,
        face_locations
    )

    for (top, right, bottom, left), face_encoding in zip(
        face_locations,
        face_encodings
    ):

        matches = face_recognition.compare_faces(
            known_face_encodings,
            face_encoding
        )

        name = "Unknown"

        if True in matches:
            name = "Maharshi"

        cv2.rectangle(
            frame,
            (left, top),
            (right, bottom),
            (0,255,0),
            2
        )

        cv2.putText(
            frame,
            name,
            (left, top-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0,255,0),
            2
        )

    cv2.imshow("Face Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

video_capture.release()
cv2.destroyAllWindows()

---

📈 Results

- Face Detection Successful
- Face Recognition Successful
- Real-Time Webcam Prediction
- Person Name Displayed on Screen

---

🚀 Future Enhancements

- Face Mask Detection
- Emotion Recognition
- Attendance Management System
- Face Anti-Spoofing
- Cloud Deployment
- Mobile Application Integration

---

✅ Conclusion

This project demonstrates a complete Face Recognition System using Deep Learning and OpenCV. The system can accurately detect and recognize faces in real-time and has applications in security, authentication, and attendance systems.

---

👨‍💻 Author

Maharshi Venkata

GitHub Username: VenkataMaharshi37
