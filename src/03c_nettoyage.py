import os
import pandas as pd

dossier_raw = "data/raw/"
dossier_clean = "data/clean/"
os.makedirs(dossier_clean, exist_ok=True)

tables = {
    "courses": pd.read_csv(dossier_raw + "courses.csv"),
    "assessments": pd.read_csv(dossier_raw + "assessments.csv"),
    "vle": pd.read_csv(dossier_raw + "vle.csv"),
    "student_info": pd.read_csv(dossier_raw + "studentInfo.csv"),
    "student_registration": pd.read_csv(dossier_raw + "studentRegistration.csv"),
    "student_assessment": pd.read_csv(dossier_raw + "studentAssessment.csv"),
}

# 1. Doublons
for nom in tables:
    avant = len(tables[nom])
    tables[nom] = tables[nom].drop_duplicates()
    print(nom, ":", avant - len(tables[nom]), "doublons supprimés")

# 2. student_info : imd_band
si = tables["student_info"]
si["imd_band"] = si["imd_band"].replace("10-20", "10-20%")
si["imd_band"] = si["imd_band"].fillna("Unknown")

# 3. student_registration : date_registration
reg = tables["student_registration"]
mediane = reg["date_registration"].median()
reg["date_registration"] = reg["date_registration"].fillna(mediane)
print("Médiane de date_registration :", mediane, "jours")

# 4. student_assessment : score
sa = tables["student_assessment"]
avant = len(sa)
sa = sa.dropna(subset=["score"])
sa = sa[(sa["score"] >= 0) & (sa["score"] <= 100)]
print("student_assessment : lignes supprimées :", avant - len(sa))

# 5. assessments : date
ass = tables["assessments"]
sans_date = ass[ass["date"].isnull()]
print("Types d'évaluation sans date :", sans_date["assessment_type"].value_counts().to_dict())
ass = ass.merge(tables["courses"], on=["code_module", "code_presentation"], how="left")
ass["date"] = ass["date"].fillna(ass["module_presentation_length"])
ass = ass.drop(columns=["module_presentation_length"])

# 6. vle : colonnes quasi vides
vle = tables["vle"].drop(columns=["week_from", "week_to"])

# 7. Sauvegarde
resultats = {
    "courses": tables["courses"],
    "assessments": ass,
    "vle": vle,
    "studentInfo": si,
    "studentRegistration": reg,
    "studentAssessment": sa,
}

for nom, df in resultats.items():
    df.to_csv(dossier_clean + nom + "_clean.csv", index=False)
    manquantes = int(df.isnull().sum().sum())
    print(nom, "- lignes, colonnes :", df.shape, "- valeurs manquantes :", manquantes)