from pyspark.sql import SparkSession

spark = SparkSession.builder \
    .appName("chargement_vle") \
    .master("local[*]") \
    .config("spark.driver.memory", "4g") \
    .getOrCreate()

spark.sparkContext.setLogLevel("ERROR")

vle = spark.read.csv("data/raw/studentVle.csv", header=True, inferSchema=True)

print("--- Schéma ---")
vle.printSchema()

print("--- 5 premières lignes ---")
vle.show(5)

print("Nombre de lignes :", vle.count())

print("--- Valeurs manquantes par colonne ---")
from pyspark.sql import functions as F
vle.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in vle.columns]).show()

spark.stop()