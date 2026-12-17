from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = SparkSession.builder \
    .appName("agregation_vle") \
    .master("local[*]") \
    .config("spark.driver.memory", "4g") \
    .config("spark.sql.shuffle.partitions", "16") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

vle = spark.read.csv("data/raw/studentVle.csv", header=True, inferSchema=True)

# 1. Doublons
avant = vle.count()
vle = vle.dropDuplicates()
print("Lignes avant :", avant, "- après dropDuplicates :", vle.count())

# 2. Contrôle de cohérence
print("Clics <= 0 :", vle.filter(F.col("sum_click") <= 0).count())

# 3. Agrégation : une ligne par inscription
cle = ["code_module", "code_presentation", "id_student"]

agg = vle.groupBy(cle).agg(
    F.sum("sum_click").alias("total_clics"),
    F.countDistinct("date").alias("jours_actifs"),
    F.countDistinct("id_site").alias("ressources_distinctes"),
    F.sum(F.when(F.col("date") < 0, F.col("sum_click")).otherwise(0)).alias("clics_avant_cours"),
    F.sum(F.when((F.col("date") >= 0) & (F.col("date") < 30), F.col("sum_click")).otherwise(0)).alias("clics_30j"),
    F.countDistinct(F.when((F.col("date") >= 0) & (F.col("date") < 30), F.col("date"))).alias("jours_actifs_30j"),
)

print("Inscriptions avec activité :", agg.count())
agg.show(5)

# 4. Sauvegarde en Parquet (via Pandas, sans winutils)
import os
os.makedirs("data/processed", exist_ok=True)
agg_pd = agg.toPandas()
print("Taille du résultat :", agg_pd.shape)
agg_pd.to_parquet("data/processed/vle_agrege.parquet", index=False)
print("Parquet sauvegardé dans data/processed/vle_agrege.parquet")

spark.stop()