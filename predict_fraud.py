from src.predict import FraudPredictor

data_path = "data/CreditCard.csv"
predictor = FraudPredictor(data_path)
df_results = predictor.predict(threshold=0.5, save_path="results_with_mse.csv")


df_fraud = df_results[df_results['Fraud']]
df_fraud.to_csv("fraud_transactions.csv", index=False)
print("File fraud_transactions.csv created with detected frauds.")