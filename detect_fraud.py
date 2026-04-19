import pandas as pd

df = pd.read_csv("results_with_mse.csv")


threshold = df['MSE'].mean() + 2 * df['MSE'].std()
print("Threshold للـ Fraud:", threshold)

# 3️⃣ا
df['Fraud_Predicted'] = df['MSE'] > threshold


print(df.head(10))


df.to_csv("results_with_fraud_flag.csv", index=False)
print("Done! : results_with_fraud_flag.csv")