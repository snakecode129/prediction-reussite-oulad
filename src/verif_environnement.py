import os
import pandas
import numpy
import sklearn
import matplotlib
import seaborn
import pyarrow

fichiers = [
    "assessments.csv", "courses.csv", "studentAssessment.csv",
    "studentInfo.csv", "studentRegistration.csv", "studentVle.csv", "vle.csv"
]

for f in fichiers:
    chemin = os.path.join("data", "raw", f)
    print(f, "-> OK" if os.path.exists(chemin) else "-> MANQUANT")

print("pandas", pandas.__version__)
print("numpy", numpy.__version__)
print("scikit-learn", sklearn.__version__)
print("matplotlib", matplotlib.__version__)
print("seaborn", seaborn.__version__)
print("pyarrow", pyarrow.__version__)