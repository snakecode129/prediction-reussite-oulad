# Prédiction de la réussite des étudiants (OULAD) : Big Data et Machine Learning

Système d'alerte précoce qui prédit si un étudiant va réussir (Pass ou Distinction) ou échouer (Fail ou Withdrawn), à partir de son profil et de son activité des 30 à 60 premiers jours.

Réalisé par Nesrine Gammoudi et Hechem Boujneh (ESEN, 3e année BI).

## Données

[Open University Learning Analytics Dataset (OULAD)](https://analyse.kmi.open.ac.uk/open_dataset) : 32 593 inscriptions, 22 sessions de cours, 10 655 280 lignes de clics (`studentVle.csv`).
Les données ne sont pas incluses dans ce dépôt (taille). Téléchargez les 7 CSV et placez-les dans `data/raw/`.

Référence : Kuzilek, Hlosta, Zdrahal (2017), *Open University Learning Analytics dataset*, Scientific Data 4, 170171. Licence CC BY 4.0.

## Méthode

1. **Compréhension et nettoyage (Pandas)** : valeurs manquantes, doublons, harmonisation de `imd_band`.
2. **Big Data (PySpark)** : lecture et agrégation de `studentVle.csv` en une ligne par inscription, puis jointure de toutes les tables (table finale de 32 593 lignes).
3. **Analyse exploratoire** : engagement, profil, modules, corrélations.
4. **Machine Learning** : régression logistique (référence), Random Forest, Gradient Boosting. Découpage 80 % / 20 % stratifié.
5. **Évaluation** : exactitude, précision, rappel, F1, AUC, validation croisée à 5 découpages, choix du seuil de décision.
6. **Tableau de bord** : prédictions par étudiant et visualisation.

**Prévention du data leakage** : `date_unregistration` et les variables calculées sur toute la durée du cours sont exclues. Seules des variables précoces sont utilisées (clics des 30 premiers jours, évaluations des 60 premiers jours).

## Résultats (jeu test : 6 519 étudiants)

| Modèle | Exactitude | F1 | Rappel échec | AUC |
|---|---|---|---|---|
| Régression logistique | 0,779 | 0,781 | 0,726 | 0,865 |
| Random Forest | 0,796 | 0,801 | 0,732 | 0,877 |
| Gradient Boosting | 0,798 | 0,801 | 0,741 | 0,881 |

Avec le seuil de 0,65 (Gradient Boosting) : rappel échec 0,847 et précision échec 0,758.
Random Forest et Gradient Boosting sont équivalents (écart inférieur à l'écart-type de la validation croisée).

## Limites

- Le système n'est utilisable qu'à partir du 60e jour du cours (variables d'évaluation).
- Le seuil a été choisi en observant le jeu test : les chiffres sont un peu optimistes.
- L'importance des variables indique ce qui aide à prédire, pas ce qui cause la réussite.
- Certains petits groupes (55 ans et plus, module AAA) ont des effectifs faibles.
- L'écriture Parquet de Spark échouant sous Windows (winutils absent), le résultat agrégé (29 228 lignes) est écrit via Pandas.

## Installation

```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

Java 17 ou plus est nécessaire pour PySpark (testé avec Java 25 et PySpark 4.3.0).

## Ordre d'exécution

```bash
python src/03c_nettoyage.py
python src/04c_agregation_vle.py
python src/04e_jointure.py
python src/05a_eda.py
python src/05b_eda_profil.py
python src/06a_preparation.py
python src/06b_logistique.py
python src/06c_modeles_avances.py
python src/07a_evaluation.py
python src/07b_seuil.py
python src/07c_export.py
python src/08a_dashboard.py
```

## Structure

```
src/        scripts Python et PySpark
reports/    graphiques et tableaux de résultats
data/       (non publié) raw, clean, processed
models/     (non publié) modèles entraînés

## Structure
