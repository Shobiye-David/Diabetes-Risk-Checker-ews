"""Run: python -m ml.train   (Nigerian cohort, Osun State University)"""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from ml.common import ROOT, run
from ml.transformers import Winsorizer

NUM = ["Age", "BMI", "Blood_Pressure_Systolic", "Glucose_Level", "HbA1c"]
CAT = ["Gender", "Family_History", "Hypertension_Status"]
pipe = lambda clf: Pipeline([("prep", ColumnTransformer([  # near-balanced classes (54.7/45.3), so no SMOTE
    ("num", Pipeline([("i", SimpleImputer(strategy="median")), ("w", Winsorizer()), ("s", MinMaxScaler())]), NUM),
    ("cat", Pipeline([("i", SimpleImputer(strategy="most_frequent")), ("o", OneHotEncoder(drop="if_binary", handle_unknown="ignore"))]), CAT)])), ("clf", clf)])

def main():
    df = pd.read_csv(ROOT / "data/osun.csv"); y, X = (df.Diabetes_Status == "Diabetic").astype(int), df[NUM + CAT]
    run(pipe, X, y, "osun", {c: {"median": float(X[c].median())} for c in NUM}, {"modes": {c: X[c].mode()[0] for c in CAT}})

if __name__ == "__main__":
    main()
