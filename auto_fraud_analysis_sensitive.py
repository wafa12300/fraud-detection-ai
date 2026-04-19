import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load results file after Autoencoder
df = pd.read_csv("results_with_mse.csv")  # or "results_with_fraud_flag.csv"

# Compute a slightly lower threshold (mean + 2*std) to be more sensitive
threshold = df['MSE'].mean() + 2 * df['MSE'].std()
print(f"Automatic Fraud Threshold (more sensitive): {threshold:.2f}")

# Add predicted fraud column based on threshold
df['Fraud_Predicted'] = df['MSE'] > threshold

# Basic stats
fraud_ratio = df['Fraud_Predicted'].mean() * 100
print(f"Fraud ratio according to automatic threshold: {fraud_ratio:.2f}%")
print("\nMSE statistics:")
print(df['MSE'].describe())

# Top 10 suspicious transactions
top_suspicious = df[df['Fraud_Predicted']].sort_values(by='MSE', ascending=False).head(10)
print("\nTop 10 suspicious transactions by MSE:")
print(top_suspicious[['Time', 'Amount', 'MSE', 'Fraud_Predicted']])

# Save results to a new file
output_file = "results_with_sensitive_fraud_flag.csv"
df.to_csv(output_file, index=False)
print(f"\nDone! New file saved: {output_file}")

# Plot MSE distribution
plt.figure(figsize=(10,6))
sns.histplot(df, x='MSE', hue='Fraud_Predicted', bins=50, kde=True, palette={False:'green', True:'red'})
plt.title("MSE Distribution for Normal vs Fraudulent Transactions (More Sensitive Threshold)")
plt.xlabel("MSE")
plt.ylabel("Number of Transactions")
plt.legend(title="Fraud", labels=["Normal", "Fraudulent"])
plt.show()

# Additional analytics
# 1. Amount vs MSE scatter plot
plt.figure(figsize=(10,6))
sns.scatterplot(data=df, x='Amount', y='MSE', hue='Fraud_Predicted', palette={False:'green', True:'red'})
plt.title("Transaction Amount vs MSE")
plt.xlabel("Amount")
plt.ylabel("MSE")
plt.show()

# 2. Boxplot of Amount for Fraud vs Normal
plt.figure(figsize=(8,6))
sns.boxplot(x='Fraud_Predicted', y='Amount', data=df, palette={False:'green', True:'red'})
plt.title("Transaction Amount Distribution by Fraud Prediction")
plt.xlabel("Fraud")
plt.ylabel("Amount")
plt.xticks([0,1], ["Normal", "Fraudulent"])
plt.show()

# 3. Correlation heatmap for top features (V1-V28 + Amount)
corr_cols = ['Amount'] + [f'V{i}' for i in range(1,29)]
plt.figure(figsize=(12,10))
sns.heatmap(df[corr_cols].corr(), cmap='coolwarm', annot=False)
plt.title("Correlation Heatmap for Transaction Features")
plt.show()