import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression

# Load Dataset
from pathlib import Path

BASE_DIR = Path(__file__).parent
df = pd.read_csv(BASE_DIR / "data" / "sales_data.csv")

# Dataset Information
print("Dataset Shape:", df.shape)
print(df.head())

# Visualization
plt.figure(figsize=(10,5))
plt.plot(df["date"], df["value"])
plt.title("Sales Trend")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.xticks(rotation=90)
plt.tight_layout()
plt.show()

# Prepare Data
df["Month"] = np.arange(len(df))

X = df[["Month"]]
y = df["value"]

# Train Model
model = LinearRegression()
model.fit(X, y)

# Prediction
next_month = pd.DataFrame({"Month": [len(df)]})
prediction = model.predict(next_month)

print("Predicted Sales for Next Month:", prediction[0])

# Prediction Graph
predictions = model.predict(X)

plt.figure(figsize=(10,5))
plt.plot(df["Month"], y, label="Actual Sales")
plt.plot(df["Month"], predictions, label="Predicted Trend")
plt.legend()
plt.title("Sales Forecast")
plt.show()