import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from pathlib import Path

# -----------------------------
# Load Dataset
# -----------------------------
BASE_DIR = Path(__file__).parent
df = pd.read_csv(BASE_DIR / "data" / "student_marks.csv")

# -----------------------------
# Dataset Information
# -----------------------------
print("=" * 50)
print("Student Performance Tracker")
print("=" * 50)

print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nDataset Info:")
print(df.info())

print("\nDataset Description:")
print(df.describe())

# -----------------------------
# Data Visualization
# -----------------------------
plt.figure(figsize=(6,4))
plt.scatter(df["number_courses"], df["Marks"], color="blue")
plt.xlabel("Number of Courses")
plt.ylabel("Marks")
plt.title("Student Performance")

images_folder = BASE_DIR / "images"
images_folder.mkdir(exist_ok=True)

plt.savefig(images_folder / "student_performance.png")
plt.show()

# -----------------------------
# Prepare Data
# -----------------------------
X = df[["number_courses"]]
y = df["Marks"]

# -----------------------------
# Train Model
# -----------------------------
model = LinearRegression()
model.fit(X, y)

# -----------------------------
# Prediction
# -----------------------------
prediction = model.predict(
    pd.DataFrame({"number_courses": [8]})
)

print("\nPredicted Marks for 8 Courses:", prediction[0])

# -----------------------------
# Prediction Graph
# -----------------------------
pred = model.predict(X)

plt.figure(figsize=(6,4))
plt.scatter(df["number_courses"], y, label="Actual Marks")
plt.plot(df["number_courses"], pred, color="red", label="Prediction Line")

plt.xlabel("Number of Courses")
plt.ylabel("Marks")
plt.title("Student Performance Prediction")
plt.legend()

plt.savefig(images_folder / "prediction_graph.png")
plt.show()

print("\nProject Completed Successfully!")