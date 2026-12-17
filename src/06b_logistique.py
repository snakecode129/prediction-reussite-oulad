import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix)

d = "data/processed/"
X_train = pd.read_parquet(d + "X_train.parquet")
X_test = pd.read_parquet(d + "X_test.parquet")
y_train = pd.read_parquet(d + "y_train.parquet")["reussite"]
y_test = pd.read_parquet(d + "y_test.parquet")["reussite"]

# Modèle : mise à l'échelle + régression logistique
modele = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
modele.fit(X_train, y_train)

pred = modele.predict(X_test)

print("Accuracy :", round(accuracy_score(y_test, pred), 3))
print("Précision :", round(precision_score(y_test, pred), 3))
print("Rappel :", round(recall_score(y_test, pred), 3))
print("F1-score :", round(f1_score(y_test, pred), 3))
print("Matrice de confusion (lignes = réel, colonnes = prédit) :")
print(confusion_matrix(y_test, pred))

# Variables les plus influentes
coef = pd.Series(modele[-1].coef_[0], index=X_train.columns).sort_values()
print("--- 8 coefficients les plus négatifs ---")
print(coef.head(8).round(2))
print("--- 8 coefficients les plus positifs ---")
print(coef.tail(8).round(2))

import os
os.makedirs("models", exist_ok=True)
joblib.dump(modele, "models/logistique.joblib")
print("Modèle sauvegardé dans models/logistique.joblib")