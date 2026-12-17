import pandas as pd

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

dossier = "data/raw/"

courses = pd.read_csv(dossier + "courses.csv")
assessments = pd.read_csv(dossier + "assessments.csv")
vle = pd.read_csv(dossier + "vle.csv")
student_info = pd.read_csv(dossier + "studentInfo.csv")
student_registration = pd.read_csv(dossier + "studentRegistration.csv")
student_assessment = pd.read_csv(dossier + "studentAssessment.csv")

tables = {
    "courses": courses,
    "assessments": assessments,
    "vle": vle,
    "student_info": student_info,
    "student_registration": student_registration,
    "student_assessment": student_assessment,
}

for nom, df in tables.items():
    print("=" * 60)
    print(nom)
    print("Lignes, colonnes :", df.shape)
    print("--- 5 premières lignes ---")
    print(df.head())
    print("--- 5 dernières lignes ---")
    print(df.tail())