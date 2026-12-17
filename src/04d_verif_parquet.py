import pandas as pd

df = pd.read_parquet("data/processed/vle_agrege.parquet")

print("Taille :", df.shape)
print(df.head())
print(df.describe().round(1))
print("Valeurs manquantes :", int(df.isnull().sum().sum()))
print("Doublons de clé :", df.duplicated(subset=["code_module", "code_presentation", "id_student"]).sum())