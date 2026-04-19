import pandas as pd
import numpy as np
from tensorflow.keras.models import load_model
from sklearn.metrics import classification_report
from src.preprocess import Preprocessor

class Predict:
    def __init__(self, data_path, model_path="models/autoencoder.keras"):
        self.preprocessor = Preprocessor(data_path)
        self.X, self.y = self.preprocessor.load_data()
        self.X = self.preprocessor.scale_data(self.X)
        self.model = load_model(model_path)

    def predict(self, save_path="results.csv"):
        X_pred = self.model.predict(self.X)
        mse = np.mean(np.power(self.X - X_pred, 2), axis=1)

        # Threshold ذكي
        mse_normal = mse[self.y == 0]
        threshold = np.mean(mse_normal) + 3 * np.std(mse_normal)

        y_pred = (mse > threshold).astype(int)

        # Save
        df = pd.read_csv(self.preprocessor.filepath)
        df['MSE'] = mse
        df['Fraud'] = y_pred
        df.to_csv(save_path, index=False)

        print(f"✅ Results saved to {save_path}")

        print("\n=== Classification Report ===")
        print(classification_report(self.y, y_pred, digits=4))

        return df
