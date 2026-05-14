# Importation de pandas pour manipuler les données sous forme de DataFrame
import pandas as pd

# Importation de numpy pour les calculs mathématiques (MSE, arrays...)
import numpy as np

# Chargement du modèle Autoencoder déjà entraîné
from tensorflow.keras.models import load_model

# Importation du rapport de classification pour évaluer les performances du modèle
from sklearn.metrics import classification_report

# Importation de la classe Preprocessor pour charger et préparer les données
from src.preprocess import Preprocessor


# Classe Predict : responsable de la prédiction et détection de fraude
class Predict:

    # Constructeur de la classe
    def __init__(self, data_path, model_path="models/autoencoder.keras"):

        # Initialisation du préprocessing (chargement + nettoyage des données)
        self.preprocessor = Preprocessor(data_path)

        # Chargement des données (X = features, y = labels réels)
        self.X, self.y = self.preprocessor.load_data()

        # Normalisation des données pour les rendre compatibles avec le modèle
        self.X = self.preprocessor.scale_data(self.X)

        # Chargement du modèle Autoencoder entraîné
        self.model = load_model(model_path)


    # Fonction de prédiction
    def predict(self, save_path="results.csv"):

        # Reconstruction des données par le modèle Autoencoder
        X_pred = self.model.predict(self.X)

        # Calcul de l’erreur de reconstruction (MSE) pour chaque transaction
        mse = np.mean(np.power(self.X - X_pred, 2), axis=1)

        # Détermination d’un threshold dynamique basé sur les transactions normales
        # mean + 3 * std permet de détecter les anomalies (règle statistique)
        mse_normal = mse[self.y == 0]
        threshold = np.mean(mse_normal) + 3 * np.std(mse_normal)

        # Conversion des erreurs en classes :
        # si erreur > threshold → fraude (1)
        # sinon → normal (0)
        y_pred = (mse > threshold).astype(int)

        # Chargement du dataset original pour ajouter les résultats
        df = pd.read_csv(self.preprocessor.filepath)

        # Ajout de l’erreur de reconstruction dans le dataset
        df['MSE'] = mse

        # Ajout de la prédiction finale (fraude ou non)
        df['Fraud'] = y_pred

        # Sauvegarde des résultats dans un fichier CSV
        df.to_csv(save_path, index=False)

        # Message de confirmation
        print(f"✅ Results saved to {save_path}")

        # Affichage du rapport de classification (precision, recall, f1-score)
        print("\n=== Classification Report ===")
        print(classification_report(self.y, y_pred, digits=4))

        # Retour du dataset avec les résultats
        return df