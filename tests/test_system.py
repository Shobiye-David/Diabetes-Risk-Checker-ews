"""Test plan IDs (see docs/TEST_PLAN.md). Unit U*, integration I*, system S*."""
import json, numpy as np, pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from ml.transformers import Winsorizer
from app import app, band, MODEL, STATS

OK = dict(age=50, sex="Female", family="Yes", htn="No", height=165, weight=80, glucose=148, sys=130, hba1c="")
def post(**kw): return app.test_client().post("/", data={**OK, **kw}).get_data(as_text=True)

def test_U1_imputer_uses_training_median():
    imp = SimpleImputer(strategy="median").fit(np.array([[1.], [2.], [np.nan], [100.]]))
    assert imp.transform([[np.nan]])[0, 0] == 2.0

def test_U2_winsorizer_caps_extremes():
    w = Winsorizer().fit(np.arange(1000.).reshape(-1, 1))
    assert w.transform([[9e3]])[0, 0] == w.hi_[0] and w.transform([[-9e3]])[0, 0] == w.lo_[0]

def test_U3_saved_pipeline_contains_the_preprocessing_flask_uses():
    assert "prep" in MODEL.named_steps and "clf" in MODEL.named_steps  # one fitted object: training and Flask share it

def test_I1_blank_hba1c_still_gives_a_valid_score():
    assert "Summary note" in post() and "HbA1c was not entered" in post()

def test_I2_probability_in_range_with_all_values_missing():
    x = pd.DataFrame([[np.nan] * 8], columns=STATS["features"]); p = MODEL.predict_proba(x)
    assert p.shape == (1, 2) and 0 <= p[0, 1] <= 1

def test_I3_stored_auc_comes_from_continuous_scores_and_cm_matches_test_size():
    m = STATS["models"][STATS["best"]]
    assert abs(roc_auc_score(m["y"], m["scores"]) - m["auc"]) < 1e-3 and sum(map(sum, m["cm"])) == STATS["split"]["test"] and 0 < m["threshold"] < 1

def test_I4_bands_follow_the_threshold():
    assert band(.5, .5) == "High" and band(.4, .5) == "Moderate" and band(.2, .5) == "Low"

def test_S1_pages_load():
    c = app.test_client(); assert all(c.get(u).status_code == 200 for u in ["/", "/about", "/evaluation"])

def test_S2_valid_record_shows_result_and_note():
    t = post(); assert "Summary note" in t and "What moved the score" in t and "Pima" not in t and "Not a substitute for professional medical diagnosis" in t

def test_S3_out_of_range_value_is_rejected():
    t = post(glucose=9999); assert "Blood glucose: enter a number" in t and "Summary note" not in t

def test_S4_missing_required_value_and_bad_option_are_rejected():
    assert "Age: enter a number" in post(age="") and "Sex: choose an option" in post(sex="Other")

def test_S5_evaluation_page_states_positive_class_and_threshold():
    t = app.test_client().get("/evaluation").get_data(as_text=True)
    assert "Positive class:" in t and "diabetic (1)" in t and "Threshold:" in t and "Research targets" in t
