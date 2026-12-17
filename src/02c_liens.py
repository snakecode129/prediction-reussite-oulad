import pandas as pd

dossier = "data/raw/"

student_info = pd.read_csv(dossier + "studentInfo.csv")
student_vle_extrait = pd.read_csv(dossier + "studentVle.csv", nrows=5)
vle = pd.read_csv(dossier + "vle.csv")
courses = pd.read_csv(dossier + "courses.csv")
assessments = pd.read_csv(dossier + "assessments.csv")

print("--- 5 premières lignes de studentVle ---")
print(student_vle_extrait)

print("--- Étudiants uniques (id_student) ---")
print(student_info["id_student"].nunique())

cle = ["code_module", "code_presentation", "id_student"]
print("--- Doublons sur la clé complète ---")
print(student_info.duplicated(subset=cle).sum())

print("--- Types d'évaluations ---")
print(assessments["assessment_type"].value_counts())

print("--- Types d'activités (5 premiers) ---")
print(vle["activity_type"].value_counts().head(5))

print("--- Cours ---")
print(courses)