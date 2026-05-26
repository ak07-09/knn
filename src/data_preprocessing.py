import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_data(path):

    df=pd.read_csv(path)

    return df


def clean_data(df):

    if "Id" in df.columns:
        df=df.drop("Id",axis=1)

    df=df.drop_duplicates()

    return df


def prepare_classifier_data(df):

    df["good_wine"]=(
        df["quality"]>=7
    ).astype(int)

    X=df.drop(
        ["quality","good_wine"],
        axis=1
    )

    y=df["good_wine"]

    scaler=StandardScaler()

    X=scaler.fit_transform(X)

    X_train,X_test,y_train,y_test=train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        scaler
    )


def prepare_regressor_data(df):

    X=df.drop("quality",axis=1)

    y=df["quality"]

    scaler=StandardScaler()

    X=scaler.fit_transform(X)

    X_train,X_test,y_train,y_test=train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        scaler
    )