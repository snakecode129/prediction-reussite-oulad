import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

os.makedirs("reports", exist_ok=True)
df = pd.read_parquet("data/processed/table_finale.parquet")
ordre = ["Distinction", "Pass", "Fail", "Withdrawn"]

# 1. Répartition de la cible
plt.figure(figsize=(7, 4))
sns.countplot(data=df, x="final_result", order=ordre)
plt.title("Répartition des résultats finaux")
plt.tight_layout()
plt.savefig("reports/01_cible.png")
plt.close()

# 2. Clics des 30 premiers jours selon le résultat
plt.figure(figsize=(7, 4))
sns.boxplot(data=df, x="final_result", y="clics_30j", order=ordre, showfliers=False)
plt.title("Clics des 30 premiers jours selon le résultat")
plt.tight_layout()
plt.savefig("reports/02_clics_30j.png")
plt.close()

# 3. Taux de réussite selon la tranche d'âge
df["reussite"] = df["final_result"].isin(["Pass", "Distinction"])
taux = df.groupby("age_band")["reussite"].mean().mul(100).round(1)
print("Taux de réussite (%) par tranche d'âge :")
print(taux)

# 4. Moyennes d'engagement par résultat
print(df.groupby("final_result")[["clics_30j", "jours_actifs_30j", "note_moyenne_60j"]].mean().round(1))
print("Graphiques sauvegardés dans reports/")