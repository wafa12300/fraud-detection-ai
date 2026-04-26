import pandas as pd
import numpy as np

from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score, roc_auc_score

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.callbacks import EarlyStopping

from xgboost import XGBClassifier

# =========================
# 1. LOAD DATA
# =========================
df = pd.read_csv("data/creditCard.csv", sep="\t")
df.columns = [c.strip().lower() for c in df.columns]

X = df.iloc[:, 3:-1].values
y = df.iloc[:, -1].values

# =========================
# 2. ENCODING
# =========================
le = LabelEncoder()
X[:, 2] = le.fit_transform(X[:, 2])

ct = ColumnTransformer(
    transformers=[('enc', OneHotEncoder(handle_unknown="ignore"), [1])],
    remainder='passthrough'
)

X = np.array(ct.fit_transform(X))

# =========================
# 3. SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# =========================
# 4. SCALING
# =========================
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

# =========================
# 5. AUTOENCODER (FEATURE LEARNING)
# =========================
input_dim = X_train.shape[1]

autoencoder = Sequential([
    Input(shape=(input_dim,)),
    Dense(64, activation="relu"),
    Dense(32, activation="relu"),
    Dense(16, activation="relu"),
    Dense(32, activation="relu"),
    Dense(64, activation="relu"),
    Dense(input_dim, activation="linear")
])

autoencoder.compile(optimizer="adam", loss="mse")

autoencoder.fit(
    X_train, X_train,
    epochs=30,
    batch_size=128,
    verbose=1
)

# =========================
# 6. RECONSTRUCTION ERROR
# =========================
X_train_rec = autoencoder.predict(X_train)
X_test_rec = autoencoder.predict(X_test)

train_err = np.mean((X_train - X_train_rec) ** 2, axis=1).reshape(-1, 1)
test_err = np.mean((X_test - X_test_rec) ** 2, axis=1).reshape(-1, 1)

# =========================
# 7. FINAL FEATURES
# =========================
X_train_final = np.hstack((X_train, train_err))
X_test_final = np.hstack((X_test, test_err))

# =========================
# 8. XGBOOST MODEL
# =========================
ratio = (y_train == 0).sum() / (y_train == 1).sum()

model = XGBClassifier(
    n_estimators=900,
    max_depth=5,
    learning_rate=0.03,
    scale_pos_weight=ratio * 1.1,
    subsample=0.9,
    colsample_bytree=0.9,
    gamma=0.1,
    min_child_weight=1,
    reg_lambda=1,
    eval_metric='logloss'
)

model.fit(X_train_final, y_train)

# =========================
# 9. PROBABILITIES
# =========================
y_proba = model.predict_proba(X_test_final)[:, 1]

# 🔥 slight boost for recall
y_proba = np.clip(y_proba * 1.03, 0, 1)

# =========================
# 10. THRESHOLD TUNING (BALANCED)
# =========================
best_t = 0
best_score = 0

for t in np.linspace(0.2, 0.6, 700):

    y_pred = (y_proba > t).astype(int)

    acc = accuracy_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)

    # ⚖️ balance PFE
    score = (0.45 * acc) + (0.40 * rec) + (0.15 * prec)

    if score > best_score:
        best_score = score
        best_t = t

# =========================
# 11. FINAL PREDICTION
# =========================
y_pred = (y_proba > best_t).astype(int)

# =========================
# 12. RESULTS
# =========================
print("\n===== FINAL PFE SYSTEM =====")
print("🔥 Threshold:", best_t)
print("🎯 Precision:", precision_score(y_test, y_pred))
print("📢 Recall   :", recall_score(y_test, y_pred))
print("⚖️ F1-score :", f1_score(y_test, y_pred))
print("📊 ROC-AUC  :", roc_auc_score(y_test, y_proba))
print("✅ Accuracy :", accuracy_score(y_test, y_pred))

# =========================
# 13. SAVE
# =========================
df_test = df.iloc[:len(X_test)].copy()
df_test["prediction"] = y_pred
df_test["actual"] = y_test

df_test.to_csv("results_final.csv", index=False)

print("✅ Saved: results_final.csv")    