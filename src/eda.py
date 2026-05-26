import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

df=pd.read_csv(
    "data/WineQT.csv"
)

if "Id" in df.columns:
    df=df.drop("Id",axis=1)

df["good_wine"]=(
    df["quality"]>=7
).astype(int)

print(df.head())

plt.figure(figsize=(6,4))

sns.countplot(
    x="good_wine",
    data=df
)

plt.title(
    "Good Wine Distribution"
)

plt.show()

plt.figure(figsize=(6,4))

sns.histplot(
    df["quality"],
    kde=True
)

plt.title(
    "Wine Quality Distribution"
)

plt.show()

plt.figure(figsize=(6,4))

sns.scatterplot(
    x="alcohol",
    y="quality",
    data=df
)

plt.title(
    "Alcohol vs Quality"
)

plt.show()

plt.figure(figsize=(10,6))

sns.heatmap(
    df.corr(),
    annot=True,
    cmap="coolwarm"
)

plt.title(
    "Correlation Heatmap"
)

plt.show()