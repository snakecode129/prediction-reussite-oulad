import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance

SEUIL = 0.65

df = pd.read_parquet("data/processed/table_finale.parquet")
df["reussite"] = df["final_result"].isin(["Pass", "Distinction"]).astype(int)

# 1. Même préparation que 06a
categorielles = ["gender", "region", "highest_education", "imd_band",
                 "age_band", "disability", "code_module"]
numeriques = ["num_of_prev_attempts", "studied_credits", "date_registration",
              "clics_30j", "jours_actifs_30j", "clics_avant_cours",
              "nb_eval_60j", "note_moyenne_60j"]
X = df[categorielles + numeriques].copy()
X["sans_note_60j"] = X["note_moyenne_60j"].isnull().astype(int)
X = pd.get_dummies(X, columns=categorielles, drop_first=True, dtype=int)
y = df["reussite"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
mediane = X_train["note_moyenne_60j"].median()
X["note_moyenne_60j"] = X["note_moyenne_60j"].fillna(mediane)
X_test = X_test.copy()
X_test["note_moyenne_60j"] = X_test["note_moyenne_60j"].fillna(mediane)

# 2. Contrôle : on retrouve exactement le test de 06a
test_06a = pd.read_parquet("data/processed/X_test.parquet")
print("Même test que 06a :", np.allclose(test_06a.values, X_test.values))

# 3. Modèle final
modele = joblib.load("models/gradient_boosting.joblib")
joblib.dump({"modele": modele, "seuil": SEUIL}, "models/modele_final.joblib")

# 4. Prédictions pour tous les étudiants
proba = modele.predict_proba(X[X_test.columns])[:, 1]
sortie = df[["code_module", "code_presentation", "id_student", "gender",
             "region", "age_band", "highest_education", "imd_band",
             "disability", "final_result", "clics_30j", "jours_actifs_30j",
             "nb_eval_60j", "note_moyenne_60j"]].copy()
sortie["jeu"] = "entrainement"
sortie.loc[X_test.index, "jeu"] = "test"
sortie["proba_reussite"] = proba.round(3)
sortie["alerte"] = (proba < SEUIL).astype(int)
sortie["niveau_risque"] = pd.cut(
    proba, bins=[-0.01, 0.35, SEUIL, 1.01],
    labels=["Élevé", "Moyen", "Faible"]).astype(str)
sortie["prediction_correcte"] = (
    (sortie["alerte"] == 1) == (df["reussite"] == 0)).astype(int)

sortie.to_csv("data/processed/predictions_etudiants.csv",
              index=False, encoding="utf-8-sig")

# 5. Contrôle sur le test : on doit retrouver les chiffres de 7.2 à 0,65
t = sortie[sortie["jeu"] == "test"]
echec_reel = df.loc[t.index, "reussite"] == 0
print("Test - étudiants alertés :", int(t["alerte"].sum()))
print("Test - rappel échec :", round(t.loc[echec_reel, "alerte"].mean(), 3))
print("Test - taux de prédictions correctes :",
      round(t["prediction_correcte"].mean(), 3))
print(t["niveau_risque"].value_counts())
print("Fichier : data/processed/predictions_etudiants.csv", sortie.shape)

# 6. Importance par permutation (sur le test)
res = permutation_importance(modele, X_test, y_test, scoring="accuracy",
                             n_repeats=5, random_state=42, n_jobs=1)
imp = pd.Series(res.importances_mean, index=X_test.columns).sort_values(ascending=False)
print("--- 10 variables les plus importantes (baisse d'accuracy) ---")
print(imp.head(10).round(3))

top = imp.head(10).iloc[::-1]
plt.figure(figsize=(8, 5))
plt.barh(top.index, top.values)
plt.xlabel("Baisse d'accuracy quand la variable est mélangée")
plt.title("Importance des variables (Gradient Boosting)")
plt.tight_layout()
plt.savefig("reports/07_importance_gb.png")
plt.close()
print("Graphique : reports/07_importance_gb.png")