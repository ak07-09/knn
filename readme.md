# KNN Wine Quality Prediction

This project uses K-Nearest Neighbors (KNN) for:

- Classification
- Regression

using the WineQT dataset.

---

# Dataset

Dataset used:

WineQT.csv

---

# Features

## Classification

Predicts whether a wine is:

- Good Quality Wine
- Bad Quality Wine

based on wine attributes.

---

## Regression

Predicts the exact wine quality score.

---

# Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Joblib

---

# Project Structure

```text
knn/
│
├── data/
│   └── WineQT.csv
│
├── models/
│
├── src/
│   ├── data_preprocessing.py
│   ├── eda.py
│   ├── train_classifier.py
│   ├── train_regressor.py
│   └── app.py
│
├── requirements.txt
└── README.md
```

---

# Install Requirements

```bash
pip install -r requirements.txt
```

---

# Run EDA

```bash
python src/eda.py
```

---

# Train Classification Model

```bash
python src/train_classifier.py
```

---

# Train Regression Model

```bash
python src/train_regressor.py
```

---

# Run Streamlit App

```bash
streamlit run src/app.py
```

---

# Outputs

- Wine Quality Prediction
- Good/Bad Wine Classification
- Interactive Visualizations
- Correlation Heatmap
- Quality Distribution Graphs

---

# Models Used

- KNeighborsClassifier
- KNeighborsRegressor

---

# Author

Aravind