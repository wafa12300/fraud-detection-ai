import pandas as pd

# 
df = pd.read_csv("data/CreditCard.csv", sep='\t')  

# 
print(df.columns.tolist())