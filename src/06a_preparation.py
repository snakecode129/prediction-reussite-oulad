import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_parquet("data/processed/table_finale.parquet")

# 1. Cible
df["reussite"] = df["final_result"].isin(["Pass", "Distinction"]).astype(int)

# 2. Variables retenues (aucune variable de fuite)
categorielles = ["gender", "region", "highest_education", "imd_band",
                 "age_band", "disability", "code_module"]
numeriques = ["num_of_prev_attempts", "studied_credits", "date_registration",
              "clics_30j", "jours_actifs_30j", "clics_avant_cours",
              "nb_eval_60j", "note_moyenne_60j"]

X = df[categorielles + numeriques].copy()
y = df["reussite"]

# 3. Indicateur "pas de note" (avant de remplir les vides)
X["sans_note_60j"] = X["note_moyenne_60j"].isnull().astype(int)

# 4. Texte -> nombres
X = pd.get_dummies(X, columns=categorielles, drop_first=True, dtype=int)

# 5. Découpage 80 % / 20 %, stratifié sur la cible
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 6. Remplir les notes vides avec la médiane de l'ENTRAÎNEMENT uniquement
mediane = X_train["note_moyenne_60j"].median()
X_train["note_moyenne_60j"] = X_train["note_moyenne_60j"].fillna(mediane)
X_test["note_moyenne_60j"] = X_test["note_moyenne_60j"].fillna(mediane)
print("Médiane utilisée pour les notes vides :", round(mediane, 1))

# 7. Contrôles
print("Entraînement :", X_train.shape, "- Test :", X_test.shape)
print("Taux de réussite entraînement :", round(y_train.mean() * 100, 1), "%")
print("Taux de réussite test :", round(y_test.mean() * 100, 1), "%")
print("Valeurs manquantes :", int(X_train.isnull().sum().sum()), "et", int(X_test.isnull().sum().sum()))

# 8. Sauvegarde
X_train.to_parquet("data/processed/X_train.parquet", index=False)
X_test.to_parquet("data/processed/X_test.parquet", index=False)
y_train.to_frame().to_parquet("data/processed/y_train.parquet", index=False)
y_test.to_frame().to_parquet("data/processed/y_test.parquet", index=False)
print("Fichiers sauvegardés dans data/processed/")