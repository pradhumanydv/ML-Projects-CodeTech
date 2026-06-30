import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

BASE_DIR = Path(__file__).parent

images = BASE_DIR / "images"
images.mkdir(exist_ok=True)

data = load_breast_cancer()

df = pd.DataFrame(
    data.data,
    columns=data.feature_names
)

df["target"] = data.target

print(df.head())

print(df.shape)

print(df.info())

print(df.describe())

plt.figure(figsize=(6,4))

df["target"].value_counts().plot(kind="bar")

plt.title("Breast Cancer Diagnosis")

plt.savefig(images / "diagnosis_distribution.png")

plt.show()

X = df.drop("target", axis=1)

y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = LogisticRegression(max_iter=10000)

model.fit(X_train, y_train)

prediction = model.predict(X_test)

accuracy = accuracy_score(y_test, prediction)

print("\nAccuracy :", accuracy)

plt.figure(figsize=(6,4))

plt.plot(prediction[:30], label="Prediction")

plt.plot(y_test.values[:30], label="Actual")

plt.legend()

plt.title("Prediction vs Actual")

plt.savefig(images / "prediction_graph.png")

plt.show()

print("\nProject Completed Successfully!")