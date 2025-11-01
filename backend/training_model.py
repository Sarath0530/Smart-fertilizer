import os
import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, mean_squared_error

# -------------------------------------------------------------
# Auto-detect CSV name and path
# -------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
csv_candidates = [
    os.path.join(BASE_DIR, "Fertilizer Prediction.csv"),
    os.path.join(BASE_DIR, "Fertilizer_Prediction.csv")
]

csv_path = None
for path in csv_candidates:
    if os.path.exists(path):
        csv_path = path
        break

if csv_path is None:
    raise FileNotFoundError(
        f"CSV file not found in {BASE_DIR}\n"
        "Please ensure 'Fertilizer Prediction.csv' or 'Fertilizer_Prediction.csv' is placed in backend folder."
    )

print(f"✅ Found dataset: {csv_path}")

# -------------------------------------------------------------
# Load Dataset
# -------------------------------------------------------------
try:
    df = pd.read_csv(csv_path)
    print("✅ Dataset loaded successfully!")
except Exception as e:
    raise RuntimeError(f"Error reading CSV file: {e}")

# -------------------------------------------------------------
# Simple Feature Preparation (adjust based on dataset)
# -------------------------------------------------------------
features = ['Temperature', 'Humidity', 'Moisture', 'Nitrogen', 'Phosphorus', 'Potassium']
target_class = 'Fertilizer'         # classification target
target_reg = 'Fertilizer_Amount'    # regression target

df = df.dropna(subset=features + [target_class, target_reg])

X = df[features]
y_class = df[target_class]
y_reg = df[target_reg]

# -------------------------------------------------------------
# Feature Scaling
# -------------------------------------------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# -------------------------------------------------------------
# Train/Test Split
# -------------------------------------------------------------
X_train_c, X_test_c, y_train_class, y_test_class = train_test_split(X_scaled, y_class, test_size=0.2, random_state=42)
X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(X_scaled, y_reg, test_size=0.2, random_state=42)

# -------------------------------------------------------------
# Train Classification Model
# -------------------------------------------------------------
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train_c, y_train_class)
y_pred_class = clf.predict(X_test_c)
acc = accuracy_score(y_test_class, y_pred_class)
print(f"✅ Classification Model Accuracy: {acc*100:.2f}%")

# -------------------------------------------------------------
# Train Regression Model
# -------------------------------------------------------------
reg = RandomForestRegressor(n_estimators=100, random_state=42)
reg.fit(X_train_r, y_train_r)
y_pred_r = reg.predict(X_test_r)
mse = mean_squared_error(y_test_r, y_pred_r)
print(f"✅ Regression Model MSE: {mse:.4f}")

# -------------------------------------------------------------
# Save Models and Scaler
# -------------------------------------------------------------
models_dir = os.path.join(BASE_DIR, "models")
os.makedirs(models_dir, exist_ok=True)

with open(os.path.join(models_dir, "classifier.pkl"), "wb") as f:
    pickle.dump(clf, f)

with open(os.path.join(models_dir, "regressor.pkl"), "wb") as f:
    pickle.dump(reg, f)

with open(os.path.join(models_dir, "scaler.pkl"), "wb") as f:
    pickle.dump(scaler, f)

print("🎯 Models and scaler saved successfully in 'backend/models/' folder!")
