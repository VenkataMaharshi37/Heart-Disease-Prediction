# Face-Recognition-Prediction
Face Recognition Prediction using Machine Learining
# Face Recognition Prediction using Machine Learning

## Project Overview
This project predicts whether a patient is likely to have heart disease based on medical attributes using Machine Learning techniques.

## Objectives
- Analyze heart disease data.
- Perform data preprocessing.
- Train machine learning models.
- Evaluate model performance.
- Predict heart disease risk for new patients.

## Dataset Information

Dataset Features:

1. Age
2. Sex
3. Chest Pain Type (cp)
4. Resting Blood Pressure (trestbps)
5. Cholesterol (chol)
6. Fasting Blood Sugar (fbs)
7. Resting ECG (restecg)
8. Maximum Heart Rate (thalach)
9. Exercise Induced Angina (exang)
10. ST Depression (oldpeak)
11. Slope
12. Number of Major Vessels (ca)
13. Thal
14. Target

Target:
- 0 = No Heart Disease
- 1 = Heart Disease

## Technologies Used

- Python
- Jupyter Notebook
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-Learn

## Project Structure

Heart-Disease-Prediction/
│
├── dataset/
│   └── heart.csv
│
├── notebooks/
│   └── Heart_Disease_Prediction.ipynb
│
├── models/
│   └── trained_model.pkl
│
├── images/
│   └── output.png
│
└── README.md

## Data Preprocessing

- Handling missing values
- Feature selection
- Data cleaning
- Data normalization
- Train-Test Split

## Machine Learning Models Used

### Logistic Regression

Advantages:
- Fast
- Easy to interpret

### Random Forest Classifier

Advantages:
- High accuracy
- Handles overfitting well

### Decision Tree Classifier

Advantages:
- Easy visualization
- Simple implementation

### Support Vector Machine (SVM)

Advantages:
- Good for classification problems
- Effective in high-dimensional data

## Model Training

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
```

## Evaluation Metrics

- Accuracy Score
- Precision
- Recall
- F1 Score
- Confusion Matrix

## Sample Results

| Model | Accuracy |
|---------|----------|
| Logistic Regression | 85% |
| Decision Tree | 82% |
| Random Forest | 89% |
| SVM | 87% |

## Prediction Example

```python
prediction = model.predict([[63,1,3,145,233,1,0,150,0,2.3,0,0,1]])
print(prediction)
```

Output:

```
Heart Disease Detected
```

## Future Improvements

- Hyperparameter Tuning
- Deep Learning Models
- Web Application Deployment
- Real-Time Prediction System

## Conclusion

This project demonstrates how Machine Learning can help predict heart disease risk using patient medical records.

## Author

Maharshi Venkata

GitHub:
https://github.com/VenkataMaharshi37
