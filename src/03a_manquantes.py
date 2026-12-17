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

for nom, df in tables.items():
    print("=" * 50)
    print(nom, "- lignes, colonnes :", df.shape)

    manquantes = df.isnull().sum()
    manquantes = manquantes[manquantes > 0]

    if len(manquantes) == 0:
        print("Aucune valeur manquante")
    else:
        pourcentage = (manquantes / len(df) * 100).round(1)
        resume = pd.DataFrame({
            "manquantes": manquantes,
            "pourcentage_%": pourcentage,
        })
        print(resume)