import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import precision_score, recall_score, f1_score
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# ====== إعداد مسار ملف البيانات ======
file_path = "creditCard.csv"  # غيّر الاسم إذا مختلف

# التحقق من وجود الملف
if not os.path.exists(file_path):
    print(f"❌ الملف '{file_path}' غير موجود في المجلد الحالي!")
    print("📂 الملفات المتوفرة:", os.listdir("."))
    exit(1)

# ====== تحميل البيانات ======
df = pd.read_csv(file_path)
df.columns = [c.strip() for c in df.columns]  # إزالة أي مسافات في أسماء الأعمدة

# افتراض أن العمود 'Class' هو التصنيف (0 = عادي، 1 = احتيال)
X = df.drop("Class", axis=1)
y = df["Class"]

# ====== مقياس البيانات ======
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ====== بناء نموذج Autoencoder ======
input_dim = X_scaled.shape[1]

model = Sequential([
    Dense(16, activation="relu", input_shape=(input_dim,)),
    Dense(8, activation="relu"),
    Dense(16, activation="relu"),
    Dense(input_dim, activation="linear")
])

model.compile(optimizer="adam", loss="mse")

# ====== تدريب النموذج على المعاملات العادية فقط ======
X_normal = X_scaled[y == 0]  # معاملات عادية
print("🚀 Training sur NORMAL transactions...")
history = model.fit(X_normal, X_normal, epochs=30, batch_size=32, verbose=1)

# ====== التنبؤ ======
print("📊 Predicting...")
X_pred = model.predict(X_scaled)
mse = np.mean(np.power(X_scaled - X_pred, 2), axis=1)

# ====== تحديد Threshold ======
threshold = np.percentile(mse, 95)  # نستخدم 95% كحد
y_pred = (mse > threshold).astype(int)

# ====== حساب Precision, Recall, F1-score ======
precision = precision_score(y, y_pred)
recall = recall_score(y, y_pred)
f1 = f1_score(y, y_pred)

print("\n===== RESULTS =====")
print(f"🔥 Threshold used: {threshold:.6f}")
print(f"Precision: {precision:.3f}")
print(f"Recall   : {recall:.3f}")
print(f"F1-score : {f1:.3f}")
print("✅ DONE 💯")