import os
import pandas as pd

clean = "data/clean/"
cle = ["code_module", "code_presentation", "id_student"]

si = pd.read_csv(clean + "studentInfo_clean.csv")
reg = pd.read_csv(clean + "studentRegistration_clean.csv")
sa = pd.read_csv(clean + "studentAssessment_clean.csv")
ass = pd.read_csv(clean + "assessments_clean.csv")
vle = pd.read_parquet("data/processed/vle_agrege.parquet")

# 1. Notes : ajouter le cours et le type d'évaluation
notes = sa.merge(ass, on="id_assessment", how="left")

# Notes sur toute la durée
tout = notes.groupby(cle).agg(
    nb_evaluations=("id_assessment", "count"),
    note_moyenne=("score", "mean"),
).reset_index()

# Notes précoces : évaluations dont la date limite est dans les 60 premiers jours
precoce = notes[notes["date"] <= 60].groupby(cle).agg(
    nb_eval_60j=("id_assessment", "count"),
    note_moyenne_60j=("score", "mean"),
).reset_index()

# 2. Jointures successives (left : on garde les 32 593 inscriptions)
df = si.merge(reg, on=cle, how="left")
df = df.merge(tout, on=cle, how="left")
df = df.merge(precoce, on=cle, how="left")
df = df.merge(vle, on=cle, how="left")

# 3. Étudiants sans clic ou sans note : 0 clic, 0 évaluation
colonnes_zero = ["total_clics", "jours_actifs", "ressources_distinctes",
                 "clics_avant_cours", "clics_30j", "jours_actifs_30j",
                 "nb_evaluations", "nb_eval_60j"]
df[colonnes_zero] = df[colonnes_zero].fillna(0)

# 4. Contrôles
print("Taille :", df.shape)
print("Doublons de clé :", df.duplicated(subset=cle).sum())
print("Valeurs manquantes par colonne :")
print(df.isnull().sum()[df.isnull().sum() > 0])

# 5. Sauvegarde
os.makedirs("data/processed", exist_ok=True)
df.to_parquet("data/processed/table_finale.parquet", index=False)
df.to_csv("data/processed/table_finale.csv", index=False)
print("Table finale sauvegardée")