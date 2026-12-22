# Berat Doğangönül - Gaussian Naive Bayes
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
df = pd.read_csv(Path(__file__).resolve().with_name("heart_disease.csv"), keep_default_na=False, na_values=[""])
X = df.drop("Heart Disease Status", axis=1)
y = df["Heart Disease Status"].map({"No": 0, "Yes": 1})
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
X_train = pd.get_dummies(X_train, dummy_na=True, dtype=int)
X_test = pd.get_dummies(X_test, dummy_na=True, dtype=int).reindex(columns=X_train.columns, fill_value=0)
medyan = X_train.median()
X_train, X_test = X_train.fillna(medyan), X_test.fillna(medyan)
model_params = {"priors": [0.5, 0.5], "var_smoothing": 1e-9}
model = GaussianNB(**model_params).fit(X_train, y_train)
y_pred = model.predict(X_test)
model_metrics = {"Accuracy": accuracy_score(y_test, y_pred), "Precision": precision_score(y_test, y_pred, zero_division=0),
                 "Recall": recall_score(y_test, y_pred, zero_division=0), "F1 Score": f1_score(y_test, y_pred, zero_division=0)}
print(model_params, model_metrics, sep="\n")
