import pandas as pd

dossier = "data/raw/"

tables = {
    "courses": pd.read_csv(dossier + "courses.csv"),
    "assessments": pd.read_csv(dossier + "assessments.csv"),
    "vle": pd.read_csv(dossier + "vle.csv"),
    "student_info": pd.read_csv(dossier + "studentInfo.csv"),
    "student_registration": pd.read_csv(dossier + "studentRegistration.csv"),
    "student_assessment": pd.read_csv(dossier + "studentAssessment.csv"),
}

print("=== DOUBLONS (lignes entièrement identiques) ===")
for nom, df in tables.items():
    print(nom, ":", df.duplicated().sum(), "doublons")

print()
print("=== VALEURS INCOHÉRENTES ===")

sa = tables["student_assessment"]
hors = sa[(sa["score"] < 0) | (sa["score"] > 100)]
print("Notes hors de 0-100 :", len(hors))
print("Valeurs de is_banked :")
print(sa["is_banked"].value_counts())

reg = tables["student_registration"]
incoherent = reg[reg["date_unregistration"] < reg["date_registration"]]
print("Désinscription avant inscription :", len(incoherent))

si = tables["student_info"]
for col in ["gender", "age_band", "disability", "highest_education", "imd_band"]:
    print("---", col)
    print(si[col].value_counts(dropna=False))