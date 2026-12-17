import os
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix)

d = "data/processed/"
X_train = pd.read_parquet(d + "X_train.parquet")
X_test = pd.read_parquet(d + "X_test.parquet")
y_train = pd.read_parquet(d + "y_train.parquet")["reussite"]
y_test = pd.read_parquet(d + "y_test.parquet")["reussite"]

modeles = {
    "random_forest": RandomForestClassifier(
        n_estimators=200, max_depth=12, min_samples_leaf=5,
        random_state=42, n_jobs=-1),
    "gradient_boosting": HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.1, random_state=42),
}

os.makedirs("models", exist_ok=True)
for nom, modele in modeles.items():
    modele.fit(X_train, y_train)
    pred = modele.predict(X_test)
    cm = confusion_matrix(y_test, pred)
    print("=" * 40)
    print(nom)
    print("Accuracy :", round(accuracy_score(y_test, pred), 3))
    print("Précision :", round(precision_score(y_test, pred), 3))
    print("Rappel :", round(recall_score(y_test, pred), 3))
    print("F1-score :", round(f1_score(y_test, pred), 3))
    print("Rappel échec :", round(recall_score(y_test, pred, pos_label=0), 3))
    print(cm)
    joblib.dump(modele, f"models/{nom}.joblib")

# Importance des variables (Random Forest)
rf = modeles["random_forest"]
imp = pd.Series(rf.feature_importances_, index=X_train.columns).sort_values(ascending=False)
print("=" * 40)
print("--- 10 variables les plus importantes (Random Forest) ---")
print(imp.head(10).round(3))