import pandas as pd

d = "data/clean/"

courses = pd.read_csv(d + "courses_clean.csv")
assessments = pd.read_csv(d + "assessments_clean.csv")
vle = pd.read_csv(d + "vle_clean.csv")
si = pd.read_csv(d + "studentInfo_clean.csv")
reg = pd.read_csv(d + "studentRegistration_clean.csv")
sa = pd.read_csv(d + "studentAssessment_clean.csv")

cle = ["code_module", "code_presentation", "id_student"]

print("=== imd_band après correction ===")
print(si["imd_band"].value_counts())

print("=== Notes ===")
print("Note minimale :", sa["score"].min(), "- note maximale :", sa["score"].max())

print("=== Doublons de clé ===")
print("studentInfo :", si.duplicated(subset=cle).sum())
print("studentRegistration :", reg.duplicated(subset=cle).sum())

print("=== Intégrité des liens entre tables ===")
inconnues = ~sa["id_assessment"].isin(assessments["id_assessment"])
print("Notes liées à une évaluation inconnue :", inconnues.sum())

jointure = reg.merge(si[cle], on=cle, how="left", indicator=True)
absentes = (jointure["_merge"] == "left_only").sum()
print("Inscriptions absentes de studentInfo :", absentes)

print("=== Valeurs manquantes restantes ===")
for nom, df in {"assessments": assessments, "vle": vle, "studentInfo": si,
                "studentRegistration": reg, "studentAssessment": sa}.items():
    print(nom, ":", df.isnull().sum()[df.isnull().sum() > 0].to_dict())