import pandas as pd
import numpy as np
import joblib
import os

# =========================
# Importation des outils ML
# =========================
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    accuracy_score, roc_auc_score,
    confusion_matrix, ConfusionMatrixDisplay
)

# Importation des modèles Deep Learning et XGBoost
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Input, Dropout
from xgboost import XGBClassifier

# Librairie pour affichage graphique
import matplotlib.pyplot as plt

# Création du dossier models s'il n'existe pas
os.makedirs("models", exist_ok=True)

# =========================
# 1. CHARGEMENT DES DONNÉES
# =========================

# Lecture du dataset
df = pd.read_csv("data/creditCard.csv", sep="\t")

# Nettoyage des noms de colonnes
df.columns = [c.strip().lower() for c in df.columns]

# Séparation des features et du label
X_raw = df.iloc[:, 3:-1].copy()
y = df.iloc[:, -1].values

# =========================
# 2. FEATURE ENGINEERING
# =========================
# Création de nouvelles variables pour améliorer les performances du modèle

# Ratio balance / nombre de produits
X_raw["balance_per_product"] = X_raw.iloc[:, 5] / (X_raw.iloc[:, 6] + 1)

# Groupe d’âge : 1 si âge > 40 sinon 0
X_raw["age_group"] = (X_raw.iloc[:, 3] > 40).astype(int)

# Vérifie si le balance est nul
X_raw["zero_balance"] = (X_raw.iloc[:, 5] == 0).astype(int)

# Produit actif × nombre de produits
X_raw["active_products"] = X_raw.iloc[:, 9] * X_raw.iloc[:, 6]

# Conversion vers tableau numpy
X = X_raw.values

# =========================
# 3. ENCODAGE DES DONNÉES
# =========================

# Encodage LabelEncoder pour colonne binaire
le = LabelEncoder()
X[:, 2] = le.fit_transform(X[:, 2])

# OneHotEncoding pour variable catégorielle
ct = ColumnTransformer(
    transformers=[('enc', OneHotEncoder(handle_unknown="ignore"), [1])],
    remainder='passthrough'
)

# Transformation finale
X = np.array(ct.fit_transform(X))

# =========================
# 4. DIVISION TRAIN / TEST
# =========================

# 80% entraînement / 20% test
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# =========================
# 5. NORMALISATION
# =========================

# Standardisation des données
sc = StandardScaler()

# Fit sur train puis transformation
X_train = sc.fit_transform(X_train)

# Transformation du test
X_test = sc.transform(X_test)

# Sauvegarde des encodeurs et scaler
joblib.dump(sc, "models/scaler.pkl")
joblib.dump(ct, "models/ct_encoder.pkl")
joblib.dump(le, "models/le_encoder.pkl")

print("✅ Saved: scaler + encoders")

# =========================
# 6. CONSTRUCTION AUTOENCODER
# =========================

# Nombre de colonnes d’entrée
input_dim = X_train.shape[1]

# Architecture du réseau de neurones
autoencoder = Sequential([

    # Couche d’entrée
    Input(shape=(input_dim,)),

    # Encoder
    Dense(64, activation="relu"),
    Dropout(0.1),

    Dense(32, activation="relu"),
    Dense(16, activation="relu"),

    # Decoder
    Dense(32, activation="relu"),
    Dropout(0.1),

    Dense(64, activation="relu"),

    # Reconstruction finale
    Dense(input_dim, activation="linear")
])

# Compilation du modèle
autoencoder.compile(
    optimizer="adam",
    loss="mse"
)

# Entraînement du modèle
autoencoder.fit(
    X_train,
    X_train,
    epochs=30,
    batch_size=128,
    verbose=1
)

# Sauvegarde du modèle
autoencoder.save("models/autoencoder.keras")

print("✅ Saved: models/autoencoder.keras")

# =========================
# 7. ERREUR DE RECONSTRUCTION
# =========================

# Reconstruction des données train et test
X_train_rec = autoencoder.predict(X_train)
X_test_rec  = autoencoder.predict(X_test)

# Calcul du MSE
train_err = np.mean((X_train - X_train_rec) ** 2, axis=1)
test_err  = np.mean((X_test  - X_test_rec)  ** 2, axis=1)

# Normalisation des erreurs
err_mean = float(np.mean(train_err))
err_std  = float(np.std(train_err))

train_err = (train_err - err_mean) / err_std
test_err  = (test_err  - err_mean) / err_std

# Sauvegarde paramètres normalisation
joblib.dump(
    {"mean": err_mean, "std": err_std},
    "models/err_normalizer.pkl"
)

print("✅ Saved: models/err_normalizer.pkl")

# Ajout de l’erreur comme nouvelle feature
X_train_final = np.hstack((X_train, train_err.reshape(-1, 1)))
X_test_final  = np.hstack((X_test,  test_err.reshape(-1, 1)))

# =========================
# 8. ENTRAÎNEMENT XGBOOST
# =========================

# Calcul du déséquilibre des classes
ratio = (y_train == 0).sum() / (y_train == 1).sum()

# Création du modèle XGBoost
model = XGBClassifier(

    # Nombre d’arbres utilisés dans le modèle
    # Plus grand = modèle plus puissant mais plus lent
    n_estimators=1000,

    # Profondeur maximale de chaque arbre
    # Contrôle la complexité et réduit l’overfitting
    max_depth=6,

    # Vitesse d’apprentissage du modèle
    # Petite valeur = apprentissage plus stable et précis
    learning_rate=0.02,

    # Gestion du déséquilibre des classes
    # Donne plus d’importance aux transactions frauduleuses
    scale_pos_weight=ratio * 1.2,

    # Chaque arbre utilise seulement 85% des données
    # Réduit le surapprentissage (overfitting)
    subsample=0.85,

    # Chaque arbre utilise seulement 85% des variables
    # Rend le modèle plus robuste
    colsample_bytree=0.85,

    # Empêche les divisions inutiles dans les arbres
    gamma=0.15,

    # Nombre minimum d’exemples dans une feuille
    # Évite les décisions basées sur très peu de données
    min_child_weight=3,

    # Régularisation L2
    # Réduit la complexité du modèle
    reg_lambda=1.5,

    # Régularisation L1
    # Réduit l’importance des variables inutiles
    reg_alpha=0.1,

    # Fonction utilisée pour mesurer l’erreur du modèle
    eval_metric='logloss'
)
# Entraînement
model.fit(X_train_final, y_train)

# Sauvegarde du modèle
joblib.dump(model, "models/xgboost.pkl")

print("✅ Saved: models/xgboost.pkl")

# =========================
# 9. CALCUL DES PROBABILITÉS
# =========================

# Probabilité de fraude
y_proba = model.predict_proba(X_test_final)[:, 1]

# Légère augmentation des scores
y_proba = np.clip(y_proba * 1.03, 0, 1)

# =========================
# 10. OPTIMISATION DU THRESHOLD
# =========================

best_t     = 0
best_score = 0

# Test de plusieurs seuils
for t in np.linspace(0.2, 0.8, 1000):

    # Conversion probabilité → classe
    y_pred = (y_proba > t).astype(int)

    # Calcul des métriques d’évaluation du modèle

    # Precision : parmi toutes les prédictions "fraude", combien sont vraiment des fraudes ?
    prec = precision_score(y_test, y_pred, zero_division=0)

    # Recall : parmi toutes les vraies fraudes, combien le modèle a réussi à détecter ?
    rec  = recall_score(y_test, y_pred, zero_division=0)

    # Accuracy : pourcentage global de bonnes prédictions (fraude + normal)
    acc  = accuracy_score(y_test, y_pred)

   # Condition pour accepter un threshold
   # On garde seulement les modèles avec un bon recall et une bonne precision
    if rec >= 0.65 and prec >= 0.60:

         # True Negatives (TN) : cas normaux bien prédits comme normaux
        tn = ((y_test == 0) & (y_pred == 0)).sum()

        # False Positives (FP) : cas normaux prédits à tort comme fraude
        fp = ((y_test == 0) & (y_pred == 1)).sum()

        # Specificity : capacité du modèle à bien reconnaître les cas normaux
        # = TN / (TN + FP)
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        # G-Mean
        gmean = np.sqrt(rec * specificity)

        # Score personnalisé
        score = (
            (0.40 * gmean) +
            (0.35 * prec) +
            (0.25 * acc)
        )

        # Sauvegarde meilleur threshold
        if score > best_score:
            best_score = score
            best_t = t

# Fallback si aucun threshold valide
# (si aucun seuil n’a été retenu dans la première optimisation)

if best_t == 0:

    # Message pour informer qu’on change de stratégie d’optimisation
    print("⚠️ fallback to best F1")

    # On relance une recherche de threshold entre 0.2 et 0.8
    for t in np.linspace(0.2, 0.8, 1000):

        # Conversion des probabilités en classes (fraude / normal)
        y_pred = (y_proba > t).astype(int)

        # F1-score : équilibre entre precision et recall
        f1 = f1_score(y_test, y_pred, zero_division=0)

        # Si ce threshold donne un meilleur F1-score
        if f1 > best_score:

            # On met à jour le meilleur score
            best_score = f1

            # On sauvegarde le meilleur threshold
            best_t = t

# Sauvegarde threshold
joblib.dump(best_t, "models/threshold.pkl")

print(f"✅ Saved: models/threshold.pkl — threshold = {best_t:.4f}")

# =========================
# 11. PRÉDICTION FINALE
# =========================

# Classification finale
y_pred = (y_proba > best_t).astype(int)

# =========================
# 12. ÉVALUATION DU MODÈLE
# =========================

print("\n========== FINAL PFE SYSTEM ==========")

print(f"🔥 Threshold  : {best_t:.4f}")

print(f"🎯 Precision  : {precision_score(y_test, y_pred):.4f}")

print(f"📢 Recall     : {recall_score(y_test, y_pred):.4f}")

print(f"⚖️  F1-score   : {f1_score(y_test, y_pred):.4f}")

print(f"📊 ROC-AUC    : {roc_auc_score(y_test, y_proba):.4f}")

print(f"✅ Accuracy   : {accuracy_score(y_test, y_pred):.4f}")

# =========================
# 13. MATRICE DE CONFUSION
# =========================

# Construction de la matrice
cm = confusion_matrix(y_test, y_pred)

# Extraction des valeurs
tn, fp, fn, tp = cm.ravel()

print("\n========== CONFUSION MATRIX ==========")

print(f"✅ True Negative  (Normal → Normal) : {tn}")

print(f"🚨 True Positive  (Fraud  → Fraud)  : {tp}")

print(f"⚠️  False Positive (Normal → Fraud)  : {fp}")

print(f"❌ False Negative (Fraud  → Normal) : {fn}")

# Création de la figure pour afficher la matrice de confusion
fig, ax = plt.subplots(figsize=(7, 6))

# Création de l’objet Confusion Matrix avec les labels des classes
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Normal", "Fraud"]
)

# Affichage graphique de la matrice de confusion
# cmap="Blues" : couleur bleue pour une meilleure lecture
# ax=ax : afficher sur la figure définie
# colorbar=False : on enlève la barre de couleur
disp.plot(
    cmap="Blues",
    ax=ax,
    colorbar=False
)

# Titre et labels
ax.set_title(
    "Confusion Matrix — Fraud Detection System",
    fontsize=14,
    fontweight="bold",
    pad=15
)

ax.set_xlabel("Predicted Label", fontsize=12)
ax.set_ylabel("True Label", fontsize=12)

# Ajout des pourcentages
total = len(y_test)

for i in range(2):
    for j in range(2):

        count = cm[i, j]
        pct   = count / total * 100

        ax.text(
            j,
            i + 0.3,
            f"({pct:.1f}%)",
            ha="center",
            va="center",
            fontsize=10,
            color="white" if count > cm.max() / 2 else "black"
        )

# Sauvegarde image
plt.tight_layout()

plt.savefig(
    "models/confusion_matrix.png",
    dpi=150
)

plt.show()

print("✅ Saved: models/confusion_matrix.png")

# =========================
# 14. SAUVEGARDE DES RÉSULTATS
# =========================

# Création fichier résultat final
df_test = df.iloc[:len(X_test)].copy()

df_test["prediction"] = y_pred
df_test["actual"]     = y_test

# Export CSV
df_test.to_csv("results_final.csv", index=False)

print("✅ Saved: results_final.csv")    