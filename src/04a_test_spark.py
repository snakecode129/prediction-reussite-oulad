from pyspark.sql import SparkSession

spark = SparkSession.builder \
    .appName("test_spark") \
    .master("local[*]") \
    .getOrCreate()

print("Version de Spark :", spark.version)

df = spark.read.csv("data/clean/courses_clean.csv", header=True, inferSchema=True)
df.show(5)
print("Nombre de lignes :", df.count())

spark.stop()