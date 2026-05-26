import pandas as pd
import numpy as np
import streamlit as st
import joblib

import matplotlib.pyplot as plt
import seaborn as sns

classifier=joblib.load(
    "models/knn_classifier.pkl"
)

classifier_scaler=joblib.load(
    "models/classifier_scaler.pkl"
)

regressor=joblib.load(
    "models/knn_regressor.pkl"
)

regressor_scaler=joblib.load(
    "models/regressor_scaler.pkl"
)

df=pd.read_csv(
    "data/WineQT.csv"
)

if "Id" in df.columns:
    df=df.drop("Id",axis=1)

df["good_wine"]=(
    df["quality"]>=7
).astype(int)

st.set_page_config(
    page_title="KNN Wine Project",
    layout="wide"
)

st.title(
    "KNN Wine Quality Prediction"
)

option=st.sidebar.selectbox(
    "Choose Model",
    [
        "Classification",
        "Regression"
    ]
)

# ==================================
# CLASSIFICATION
# ==================================

if option=="Classification":

    st.header(
        "Good Wine Prediction"
    )

    alcohol=st.slider(
        "Alcohol",
        0.0,
        20.0,
        10.0
    )

    sulphates=st.slider(
        "Sulphates",
        0.0,
        2.0,
        0.5
    )

    volatile_acidity=st.slider(
        "Volatile Acidity",
        0.0,
        2.0,
        0.5
    )

    sample=pd.DataFrame({
        "fixed acidity":[7.0],
        "volatile acidity":[volatile_acidity],
        "citric acid":[0.3],
        "residual sugar":[2.0],
        "chlorides":[0.05],
        "free sulfur dioxide":[30.0],
        "total sulfur dioxide":[100.0],
        "density":[0.99],
        "pH":[3.2],
        "sulphates":[sulphates],
        "alcohol":[alcohol]
    })

    sample=classifier_scaler.transform(sample)

    if st.button(
        "Predict Wine Category"
    ):

        prediction=classifier.predict(sample)[0]

        if prediction==1:
            st.success(
                "Good Quality Wine"
            )
        else:
            st.error(
                "Bad Quality Wine"
            )

    st.subheader(
        "Good Wine Distribution"
    )

    fig,ax=plt.subplots()

    sns.countplot(
        x="good_wine",
        data=df,
        ax=ax
    )

    st.pyplot(fig)

    st.subheader(
        "Alcohol vs Quality"
    )

    fig,ax=plt.subplots()

    sns.scatterplot(
        x="alcohol",
        y="quality",
        data=df,
        ax=ax
    )

    st.pyplot(fig)

# ==================================
# REGRESSION
# ==================================

else:

    st.header(
        "Wine Quality Prediction"
    )

    alcohol=st.slider(
        "Alcohol ",
        0.0,
        20.0,
        10.0
    )

    sulphates=st.slider(
        "Sulphates ",
        0.0,
        2.0,
        0.5
    )

    volatile_acidity=st.slider(
        "Volatile Acidity ",
        0.0,
        2.0,
        0.5
    )

    sample=pd.DataFrame({
        "fixed acidity":[7.0],
        "volatile acidity":[volatile_acidity],
        "citric acid":[0.3],
        "residual sugar":[2.0],
        "chlorides":[0.05],
        "free sulfur dioxide":[30.0],
        "total sulfur dioxide":[100.0],
        "density":[0.99],
        "pH":[3.2],
        "sulphates":[sulphates],
        "alcohol":[alcohol]
    })

    sample=regressor_scaler.transform(sample)

    if st.button(
        "Predict Quality"
    ):

        prediction=regressor.predict(sample)[0]

        st.success(
            f"Predicted Quality: {prediction:.2f}"
        )

    st.subheader(
        "Quality Distribution"
    )

    fig,ax=plt.subplots()

    sns.histplot(
        df["quality"],
        kde=True,
        ax=ax
    )

    st.pyplot(fig)

    st.subheader(
        "Correlation Heatmap"
    )

    fig,ax=plt.subplots(
        figsize=(10,6)
    )

    sns.heatmap(
        df.corr(),
        annot=True,
        cmap="coolwarm",
        ax=ax
    )

    st.pyplot(fig)