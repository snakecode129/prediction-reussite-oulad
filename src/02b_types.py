import pandas as pd

dossier = "data/raw/"

student_info = pd.read_csv(dossier + "studentInfo.csv")

print("--- Types de données ---")
print(student_info.dtypes)

print("--- Informations générales ---")
student_info.info()

print("--- Valeurs de final_result ---")
print(student_info["final_result"].value_counts())

print("--- Statistiques des colonnes numériques ---")
print(student_info.describe())