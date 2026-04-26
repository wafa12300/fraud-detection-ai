import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from src.preprocess import Preprocessor

class Trainer:
    def __init__(self, data_path, model_path="models/autoencoder.keras"):
        self.preprocessor = Preprocessor(data_path)
        self.model_path = model_path

    def build_model(self, input_dim):
        model = Sequential([
            Dense(32, activation="relu", input_shape=(input_dim,)),
            Dense(16, activation="relu"),
            Dense(8, activation="relu"),
            Dense(16, activation="relu"),
            Dense(32, activation="relu"),
            Dense(input_dim, activation="linear")
        ])
        model.compile(optimizer="adam", loss="mse")
        return model

    def train(self, epochs=20, batch_size=256):
        X, y = self.preprocessor.load_data()
        X_scaled = self.preprocessor.scale_data(X)

        # تدريب على normal فقط
        X_normal = X_scaled[y == 0]

        model = self.build_model(X_scaled.shape[1])

        print("🚀 Training model...")
        model.fit(X_normal, X_normal,
                  epochs=epochs,
                  batch_size=batch_size,
                  verbose=1)

        model.save(self.model_path)
        print(f"✅ Model saved to {self.model_path}")

        return model
    