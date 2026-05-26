import os
import joblib

from sklearn.neighbors import KNeighborsClassifier

from data_preprocessing import (
    load_data,
    clean_data,
    prepare_classifier_data
)

df=load_data(
    "data/WineQT.csv"
)

df=clean_data(df)

(
    X_train,
    X_test,
    y_train,
    y_test,
    scaler
)=prepare_classifier_data(df)

model=KNeighborsClassifier(
    n_neighbors=5
)

model.fit(X_train,y_train)

os.makedirs(
    "models",
    exist_ok=True
)

joblib.dump(
    model,
    "models/knn_classifier.pkl"
)

joblib.dump(
    scaler,
    "models/classifier_scaler.pkl"
)

print(
    "Train Accuracy:",
    model.score(X_train,y_train)
)

print(
    "Test Accuracy:",
    model.score(X_test,y_test)
)