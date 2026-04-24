

Aller au contenu
Utiliser Gmail avec un lecteur d'écran
Conversations
                 
7 % sur 15 Go utilisés
Conditions d'utilisation · Confidentialité · Règlement du programme
Dernière activité sur le compte : il y a 0 minute
Détails

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer

# 1. Chargement du dataset
dataset = pd.read_csv('Churn_Modelling.csv')

# 2. Nettoyage : Suppression des colonnes inutiles (ID, Nom, etc.)
# Ces colonnes n'ont aucun impact statistique sur le départ d'un client
X = dataset.iloc[:, 3:-1].values  # On prend de 'CreditScore' à 'EstimatedSalary'
y = dataset.iloc[:, -1].values   # La cible 'Exited'

# 3. Encodage des données catégorielles
# --- Genre (Binary Encoding) ---
le = LabelEncoder()
X[:, 2] = le.fit_transform(X[:, 2]) # Transforme 'Male'/'Female' en 0/1

# --- Pays (OneHot Encoding) ---
# Comme il y a plus de 2 pays, on utilise OneHot pour éviter une hiérarchie fictive
ct = ColumnTransformer(transformers=[('encoder', OneHotEncoder(), [1])], remainder='passthrough')
X = np.array(ct.fit_transform(X))

# 4. Division du dataset (Entraînement 80% / Test 20%)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

# 5. Mise à l'échelle (Feature Scaling)
# Crucial pour les réseaux de neurones afin que le salaire n'écrase pas l'âge
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

print("Preprocessing terminé avec succès !")
print(f"Forme de X_train : {X_train.shape}")

preprocess.py
Affichage de preprocess.py en cours...