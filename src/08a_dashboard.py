import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Palette rose / bleu
ROSE_FONCE = "#D6336C"
ROSE = "#F06595"
ROSE_BEBE = "#F8A5C2"
BLEU_BEBE = "#A5D8FF"
BLEU = "#4DABF7"
BLEU_FONCE = "#1C7ED6"
FOND = "#FFF5F9"
TEXTE = "#3B3B58"

plt.rcParams.update({
    "figure.facecolor": FOND,
    "axes.facecolor": "white",
    "axes.edgecolor": ROSE_BEBE,
    "axes.labelcolor": TEXTE,
    "axes.titlecolor": TEXTE,
    "xtick.color": TEXTE,
    "ytick.color": TEXTE,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
})

df = pd.read_csv("data/processed/predictions_etudiants.csv", encoding="utf-8-sig")
t = df[df["jeu"] == "test"].copy()

ordre_risque = ["Faible", "Moyen", "Élevé"]
couleurs_risque = {"Faible": BLEU_BEBE, "Moyen": ROSE_BEBE, "Élevé": ROSE_FONCE}

fig, axes = plt.subplots(2, 2, figsize=(14, 9))
fig.suptitle("Système d'alerte précoce : étudiants du jeu test (6 519)",
             fontsize=16, fontweight="bold", color=ROSE_FONCE)

# 1. Répartition des niveaux de risque
sns.countplot(data=t, x="niveau_risque", order=ordre_risque,
              palette=couleurs_risque, hue="niveau_risque",
              legend=False, ax=axes[0, 0])
axes[0, 0].set_title("Étudiants par niveau de risque")
axes[0, 0].set_xlabel("Niveau de risque")
axes[0, 0].set_ylabel("Nombre d'étudiants")

# 2. Taux d'alerte par module
alerte_module = t.groupby("code_module")["alerte"].mean().mul(100).round(1)
axes[0, 1].bar(alerte_module.index, alerte_module.values, color=BLEU)
axes[0, 1].set_title("Taux d'alerte par module (%)")
axes[0, 1].set_xlabel("Module")
axes[0, 1].set_ylabel("% d'étudiants alertés")

# 3. Résultat réel selon le niveau de risque
croise = pd.crosstab(t["niveau_risque"], t["final_result"], normalize="index").mul(100)
croise = croise.reindex(ordre_risque)[["Distinction", "Pass", "Fail", "Withdrawn"]]
croise.plot(kind="bar", stacked=True, ax=axes[1, 0], rot=0,
            color=[BLEU_FONCE, BLEU_BEBE, ROSE_BEBE, ROSE_FONCE],
            edgecolor="white")
axes[1, 0].set_title("Résultat réel selon le niveau de risque (%)")
axes[1, 0].set_xlabel("Niveau de risque")
axes[1, 0].set_ylabel("% d'étudiants")
axes[1, 0].legend(title="Résultat final", fontsize=8, frameon=False,
                  loc="upper left", bbox_to_anchor=(1.0, 1.0))

# 4. Taux d'alerte par tranche d'âge
alerte_age = t.groupby("age_band")["alerte"].mean().mul(100).round(1)
axes[1, 1].bar(alerte_age.index, alerte_age.values, color=ROSE)
axes[1, 1].set_title("Taux d'alerte par tranche d'âge (%)")
axes[1, 1].set_xlabel("Tranche d'âge")
axes[1, 1].set_ylabel("% d'étudiants alertés")

plt.tight_layout()
plt.savefig("reports/08_dashboard_rose.png", dpi=120, facecolor=FOND)
plt.close()

# Liste des 20 étudiants au risque le plus élevé (test)
top = t.sort_values("proba_reussite").head(20)[
    ["code_module", "code_presentation", "id_student", "proba_reussite",
     "niveau_risque", "nb_eval_60j", "note_moyenne_60j", "final_result"]]
top.to_csv("reports/etudiants_a_risque.csv", index=False, encoding="utf-8-sig")

print(t["niveau_risque"].value_counts())
print(alerte_module)
print(croise.round(1))
print("Dashboard : reports/08_dashboard_rose.png")