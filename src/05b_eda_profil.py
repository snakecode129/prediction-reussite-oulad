import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_parquet("data/processed/table_finale.parquet")
df["reussite"] = df["final_result"].isin(["Pass", "Distinction"])
df["abandon"] = df["final_result"] == "Withdrawn"

for col in ["highest_education", "imd_band", "disability",
            "num_of_prev_attempts", "code_module", "gender"]:
    t = df.groupby(col).agg(
        effectif=("reussite", "size"),
        reussite_pct=("reussite", lambda s: round(s.mean() * 100, 1)),
        abandon_pct=("abandon", lambda s: round(s.mean() * 100, 1)),
    )
    print("---", col)
    print(t)

# Graphique : réussite selon le niveau de défavorisation
ordre_imd = ["0-10%", "10-20%", "20-30%", "30-40%", "40-50%",
             "50-60%", "60-70%", "70-80%", "80-90%", "90-100%", "Unknown"]
taux = df.groupby("imd_band")["reussite"].mean().mul(100).reindex(ordre_imd)
plt.figure(figsize=(9, 4))
sns.barplot(x=taux.index, y=taux.values)
plt.xticks(rotation=45)
plt.ylabel("Taux de réussite (%)")
plt.title("Réussite selon le niveau de défavorisation (imd_band)")
plt.tight_layout()
plt.savefig("reports/03_imd.png")
plt.close()

# Corrélations des variables numériques
num = df[["clics_30j", "jours_actifs_30j", "note_moyenne_60j",
          "nb_eval_60j", "studied_credits", "num_of_prev_attempts",
          "reussite"]].astype(float)
plt.figure(figsize=(8, 6))
sns.heatmap(num.corr().round(2), annot=True, cmap="coolwarm", center=0)
plt.title("Corrélations")
plt.tight_layout()
plt.savefig("reports/04_correlations.png")
plt.close()
print("Graphiques sauvegardés dans reports/")