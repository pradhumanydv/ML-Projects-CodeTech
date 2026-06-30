import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from pathlib import Path

# -----------------------------
# Load Dataset
# -----------------------------
BASE_DIR = Path(__file__).parent
df = pd.read_csv(BASE_DIR / "data" / "BostonHousing.csv")

print("="*50)
print("Boston Housing Price Study")
print("="*50)

print(df.head())
print(df.shape)
print(df.describe())

# -----------------------------
# Visualization
# -----------------------------
images_folder = BASE_DIR / "images"
images_folder.mkdir(exist_ok=True)

plt.figure(figsize=(6,4))
plt.scatter(df["rm"], df["medv"])
plt.xlabel("Average Rooms (RM)")
plt.ylabel("House Price (MEDV)")
plt.title("Rooms vs House Price")
plt.savefig(images_folder / "rooms_vs_price.png")
plt.show()

# -----------------------------
# Model
# -----------------------------
X = df[["rm"]]
y = df["medv"]

model = LinearRegression()
model.fit(X, y)

prediction = model.predict(pd.DataFrame({"rm":[6.5]}))

print("\nPredicted House Price:", prediction[0])

# -----------------------------
# Prediction Graph
# -----------------------------
pred = model.predict(X)

plt.figure(figsize=(6,4))
plt.scatter(df["rm"], y)
plt.plot(df["rm"], pred, color="red")
plt.xlabel("Average Rooms")
plt.ylabel("House Price")
plt.title("Boston Housing Prediction")
plt.savefig(images_folder / "prediction_graph.png")
plt.show()

print("\nProject Completed Successfully!")