import pandas as pd
from sklearn.preprocessing import StandardScaler

class Preprocessor:
    def __init__(self, filepath, label_name="Class"):
        self.filepath = filepath
        self.label_name = label_name

    def load_data(self):
        # تأكد من separator صحيح (CSV أو TSV)
        df = pd.read_csv(self.filepath, sep=',')  # إذا CSV العادي، ',' 
        df.columns = [c.strip() for c in df.columns]
        X = df.drop(columns=[self.label_name]).values
        y = df[self.label_name].values
        return X, y

    def scale_data(self, X_train, X_test=None):
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        if X_test is not None:
            X_test_scaled = scaler.transform(X_test)
            return X_train_scaled, X_test_scaled
        return X_train_scaled

