import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score, recall_score, f1_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# ====== FILE PATH ======
file_path = "data/creditCard.csv"

if not os.path.exists(file_path):
    raise FileNotFoundError(f"❌ File not found: {file_path}")

# ====== LOAD DATA ======
df = pd.read_csv(file_path, sep=None, engine='python')
df.columns = [c.strip().lower() for c in df.columns]

# ====== TARGET ======
target_col = "class" if "class" in df.columns else df.columns[-1]
X = df.drop(target_col, axis=1).select_dtypes(include=[np.number])
y = df[target_col]

# ====== SCALING ======
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ====== TRAIN ON NORMAL ======
X_normal = X_scaled[y == 0]

# ====== AUTOENCODER ======
input_dim = X_scaled.shape[1]
model = Sequential([
    Dense(32, activation="relu", input_shape=(input_dim,)),
    Dense(16, activation="relu"),
    Dense(8, activation="relu"),
    Dense(16, activation="relu"),
    Dense(32, activation="relu"),
    Dense(input_dim, activation="linear")
])
model.compile(optimizer="adam", loss="mse")

print("🚀 Training Autoencoder...")
model.fit(X_normal, X_normal, epochs=30, batch_size=256, verbose=1)

# ====== PREDICT MSE ======
print("📊 Predicting...")
X_pred = model.predict(X_scaled)
mse = np.mean(np.power(X_scaled - X_pred, 2), axis=1)

# ====== THRESHOLD OPTIMIZATION ======
best_f1 = 0
best_threshold = 0
mse_normal = mse[y == 0]

for p in np.arange(95, 99.9, 0.5):
    th = np.percentile(mse_normal, p)
    y_pred_temp = (mse > th).astype(int)
    f1_temp = f1_score(y, y_pred_temp)
    if f1_temp > best_f1:
        best_f1 = f1_temp
        best_threshold = th

threshold = best_threshold
y_pred = (mse > threshold).astype(int)

from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score

# ====== METRICS ======
precision = precision_score(y, y_pred)
recall = recall_score(y, y_pred)
f1 = f1_score(y, y_pred)
accuracy = accuracy_score(y, y_pred)

print("\n===== RESULTS =====")
print(f"🔥 Best threshold : {threshold:.6f}")
print(f"🎯 Precision    : {precision:.4f}")
print(f"📢 Recall       : {recall:.4f}")
print(f"⚖️ F1-score     : {f1:.4f}")
print(f"✅ Accuracy     : {accuracy:.4f}")
# ====== SAVE RESULTS ======
df['mse'] = mse
df['fraud_predicted'] = y_pred
df.to_csv("results_final.csv", index=False)
print("✅ Results saved: results_final.csv")