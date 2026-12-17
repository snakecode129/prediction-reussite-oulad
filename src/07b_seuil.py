import joblib
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import precision_score, recall_score, f1_score

d = "data/processed/"
X_test = pd.read_parquet(d + "X_test.parquet")
y_test = pd.read_parquet(d + "y_test.parquet")["reussite"]

modele = joblib.load("models/gradient_boosting.joblib")
proba = modele.predict_proba(X_test)[:, 1]

lignes = []
for seuil in [0.5, 0.55, 0.6, 0.65, 0.7, 0.75]:
    pred = (proba >= seuil).astype(int)
    lignes.append({
        "Seuil": seuil,
        "Rappel échec": recall_score(y_test, pred, pos_label=0),
        "Précision échec": precision_score(y_test, pred, pos_label=0),
        "F1 échec": f1_score(y_test, pred, pos_label=0),
        "Étudiants alertés": int((pred == 0).sum()),
    })

tab = pd.DataFrame(lignes).set_index("Seuil").round(3)
print(tab)
tab.to_csv("reports/seuils.csv")

plt.figure(figsize=(7, 4))
plt.plot(tab.index, tab["Rappel échec"], marker="o", label="Rappel échec")
plt.plot(tab.index, tab["Précision échec"], marker="o", label="Précision échec")
plt.xlabel("Seuil de probabilité de réussite")
plt.ylabel("Valeur")
plt.title("Compromis rappel / précision pour la classe échec")
plt.legend()
plt.tight_layout()
plt.savefig("reports/06_seuils.png")
plt.close()
print("Fichiers sauvegardés dans reports/")