"""Run: flask --app app run   (needs models/ from `python -m ml.train`)"""
import json, joblib, numpy as np, pandas as pd
from pathlib import Path
from flask import Flask, render_template, request

ROOT = Path(__file__).resolve().parent
try:
    MODEL, STATS = joblib.load(ROOT / "models/osun.joblib"), json.loads((ROOT / "models/osun_metrics.json").read_text())
except Exception as e:  # saved models are tied to the library versions that trained them
    raise SystemExit(f"Could not load the saved model ({e}).\nRetrain it on this machine:  python -m ml.train")
app = Flask(__name__)

GROUPS = [("About the patient", [
    dict(k="age", l="Age", u="years", lo=18, hi=90, st=1),
    dict(k="sex", l="Sex", opts=["Female", "Male"]),
    dict(k="family", l="Close relative with diabetes?", opts=["No", "Yes"]),
    dict(k="htn", l="Ever told of high blood pressure?", opts=["No", "Yes"])]),
  ("Measurements", [
    dict(k="height", l="Height", u="cm", lo=120, hi=220, st=1),
    dict(k="weight", l="Weight", u="kg", lo=30, hi=250, st=.1),
    dict(k="glucose", l="Blood glucose", u="mg/dL", lo=40, hi=400, st=1, h="Fasting or 2-hour test result."),
    dict(k="sys", l="Blood pressure, top number", u="mmHg", lo=70, hi=230, st=1),
    dict(k="hba1c", l="HbA1c (optional)", u="%", lo=3, hi=15, st=.1, opt=1, h="Adds a lot of accuracy if you have it.")])]
PLAIN = {"Age": "age", "BMI": "body mass index", "Blood_Pressure_Systolic": "blood pressure", "Glucose_Level": "blood glucose",
         "HbA1c": "HbA1c", "Gender": "sex", "Family_History": "family history", "Hypertension_Status": "high blood pressure history"}
THR = STATS["models"][STATS["best"]]["threshold"]

def band(p, t):
    """High = score >= the CV-chosen threshold t (model says diabetic). Moderate = within .15 below t (a design choice)."""
    return "High" if p >= t else "Moderate" if p >= t - .15 else "Low"

def parse(form):
    v, errs = {}, []
    for _, fs in GROUPS:
        for f in fs:
            raw = (form.get(f["k"]) or "").strip()
            if "opts" in f:
                if raw in f["opts"]: v[f["k"]] = raw
                else: errs.append(f"{f['l']}: choose an option.")
            elif not raw and f.get("opt"): v[f["k"]] = np.nan
            else:
                try:
                    x = float(raw)
                    if not f["lo"] <= x <= f["hi"]: raise ValueError
                    v[f["k"]] = x
                except ValueError: errs.append(f"{f['l'].replace(' (optional)', '')}: enter a number between {f['lo']} and {f['hi']} {f['u']}.")
    return v, errs

def assess(v):
    bmi = v["weight"] / (v["height"] / 100) ** 2
    row = dict(Age=v["age"], BMI=bmi, Blood_Pressure_Systolic=v["sys"], Glucose_Level=v["glucose"], HbA1c=v["hba1c"],
               Gender=v["sex"], Family_History=v["family"], Hypertension_Status=v["htn"])
    x = pd.DataFrame([row])[STATS["features"]]
    p = float(MODEL.predict_proba(x)[0, 1]); d = []
    for k in STATS["features"]:
        if pd.isna(row[k]): continue  # only explain values the user actually gave
        x2 = x.copy(); x2[k] = STATS["cohort"][k]["median"] if k in STATS["cohort"] else STATS["modes"][k]
        d.append((PLAIN[k], p - float(MODEL.predict_proba(x2)[0, 1])))  # occlusion: score change vs a typical value
    d.sort(key=lambda t: -abs(t[1])); b = band(p, THR)
    verdict = {"High": f"The model classifies this patient as diabetic: the score is at or above the {THR*100:.0f} cut-off.",
               "Moderate": "A borderline case: the score is just under the cut-off at which the model would classify a patient as diabetic.",
               "Low": "The score is well under the cut-off at which the model would classify a patient as diabetic."}[b]
    nxt = {"Low": "Nothing here calls for urgent action. Keep up routine check-ups and test again if symptoms such as constant thirst or frequent urination appear.",
        "Moderate": "A laboratory test (fasting plasma glucose or HbA1c) is worth arranging to confirm or rule out diabetes.",
        "High": "Arrange a laboratory test (fasting plasma glucose or HbA1c) soon and discuss the result with a doctor."}[b]
    warn = "HbA1c was not entered. It is the strongest signal this model uses, so the result is less reliable without it." if np.isnan(v["hba1c"]) else None
    return dict(pct=round(p * 100), band=b, drivers=d[:3], lead=verdict, warn=warn, next=nxt, bmi=round(bmi, 1),
                zones=(round((THR - .15) * 100), 15, round((1 - THR) * 100 + 0.0)))

@app.route("/", methods=["GET", "POST"])
def check():
    v, errs, res = {}, [], None
    if request.method == "POST":
        v, errs = parse(request.form)
        if not errs: res = assess(v)
    return render_template("check.html", groups=GROUPS, v=v, errs=errs, res=res)

@app.route("/about")
def about(): return render_template("about.html")

@app.route("/evaluation")
def evaluation(): return render_template("evaluation.html", s=STATS, best=STATS["models"][STATS["best"]])
