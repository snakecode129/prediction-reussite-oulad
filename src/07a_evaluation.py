import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, ConfusionMatrixDisplay)
from sklearn.model_selection import StratifiedKFold, cross_validate

d = "data/processed/"
X_train = pd.read_parquet(d + "X_train.parquet")
X_test = pd.read_parquet(d + "X_test.parquet")
y_train = pd.read_parquet(d + "y_train.parquet")["reussite"]
y_test = pd.read_parquet(d + "y_test.parquet")["reussite"]

noms = {
    "Régression logistique": "logistique",
    "Random Forest": "random_forest",
    "Gradient Boosting": "gradient_boosting",
}
modeles = {n: joblib.load(f"models/{f}.joblib") for n, f in noms.items()}

# 1. Tableau comparatif sur le test
lignes = []
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, (nom, m) in zip(axes, modeles.items()):
    pred = m.predict(X_test)
    proba = m.predict_proba(X_test)[:, 1]
    lignes.append({
        "Modèle": nom,
        "Accuracy": accuracy_score(y_test, pred),
        "Précision": precision_score(y_test, pred),
        "Rappel": recall_score(y_test, pred),
        "F1": f1_score(y_test, pred),
        "Rappel échec": recall_score(y_test, pred, pos_label=0),
        "AUC": roc_auc_score(y_test, proba),
    })
    ConfusionMatrixDisplay.from_predictions(
        y_test, pred, display_labels=["Échec", "Réussite"],
        cmap="Blues", ax=ax, colorbar=False)
    ax.set_title(nom)
    ax.set_xlabel("Prédit")
    ax.set_ylabel("Réel")
plt.tight_layout()
plt.savefig("reports/05_matrices_confusion.png")
plt.close()

tableau = pd.DataFrame(lignes).set_index("Modèle").round(3)
print("=== Comparaison sur le test ===")
print(tableau)
tableau.to_csv("reports/comparaison_modeles.csv")

# 2. Validation croisée (5 découpages) sur l'entraînement
print("\n=== Validation croisée (5 découpages, entraînement) ===")
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
resultats = []
for nom, m in modeles.items():
    scores = cross_validate(clone(m), X_train, y_train, cv=cv,
                            scoring=["accuracy", "f1"], n_jobs=1)
    resultats.append({
        "Modèle": nom,
        "Accuracy moy.": scores["test_accuracy"].mean(),
        "Accuracy écart-type": scores["test_accuracy"].std(),
        "F1 moy.": scores["test_f1"].mean(),
        "F1 écart-type": scores["test_f1"].std(),
    })
cv_tab = pd.DataFrame(resultats).set_index("Modèle").round(3)
print(cv_tab)
cv_tab.to_csv("reports/validation_croisee.csv")
print("Fichiers sauvegardés dans reports/")