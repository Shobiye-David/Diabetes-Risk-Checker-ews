"""Protocol shared by both datasets: split first, tune on CV AUC, pick threshold on CV only, evaluate once on the test set."""
import json, joblib, numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve, confusion_matrix)
from sklearn.inspection import permutation_importance

ROOT, SEED = Path(__file__).resolve().parents[1], 42
MODELS = {  # grids follow Appendix B (RF n_estimators trimmed to 100/300 for run time)
    "Logistic Regression": (LogisticRegression(max_iter=1000), {"C": [.001, .01, .1, 1, 10, 100]}),
    "Decision Tree": (DecisionTreeClassifier(random_state=SEED), {"max_depth": [3, 5, 7, 10, None], "min_samples_split": [2, 5, 10], "min_samples_leaf": [1, 2, 4]}),
    "Random Forest": (RandomForestClassifier(random_state=SEED, n_jobs=1), {"n_estimators": [100, 300], "max_depth": [5, 10, 15, None], "min_samples_split": [2, 5, 10], "max_features": ["sqrt", "log2"]}),
    "Support Vector Machine": (SVC(kernel="rbf", probability=True, random_state=SEED), {"C": [.1, 1, 10, 100], "gamma": [.001, .01, .1, 1, "scale"]}),
}

def evaluate(m, Xtr, ytr, Xte, yte, cv):
    # threshold: maximise Youden's J (sensitivity + specificity - 1) on out-of-fold TRAINING scores only
    oof = cross_val_predict(m, Xtr, ytr, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
    f, t, th = roc_curve(ytr, oof); thr = float(th[np.argmax(t - f)])
    p = m.predict_proba(Xte)[:, 1]; pred = (p >= thr).astype(int)  # ROC-AUC uses the continuous scores p, not labels
    fpr, tpr, _ = roc_curve(yte, p); rng, A, R = np.random.default_rng(SEED), [], []
    for _ in range(2000):
        i = rng.integers(0, len(yte), len(yte)); yb = yte.values[i]
        if yb.min() != yb.max(): A.append(roc_auc_score(yb, p[i])); R.append(recall_score(yb, pred[i]))
    return {"threshold": thr, "accuracy": accuracy_score(yte, pred), "precision": precision_score(yte, pred), "recall": recall_score(yte, pred),
        "f1": f1_score(yte, pred), "auc": roc_auc_score(yte, p), "cm": confusion_matrix(yte, pred).tolist(),  # [[TN, FP], [FN, TP]]
        "ci": {"auc": np.percentile(A, [2.5, 97.5]).tolist(), "recall": np.percentile(R, [2.5, 97.5]).tolist()},
        "roc": [[round(a, 4), round(b, 4)] for a, b in zip(fpr, tpr)], "scores": [round(float(x), 4) for x in p], "y": yte.tolist()}

def run(pipe, X, y, tag, cohort, extra=None):
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, stratify=y, random_state=SEED)
    cv, out, fitted = StratifiedKFold(10, shuffle=True, random_state=SEED), {}, {}
    for name, (clf, grid) in MODELS.items():
        gs = GridSearchCV(pipe(clf), {f"clf__{k}": v for k, v in grid.items()}, scoring="roc_auc", cv=cv, n_jobs=-1).fit(Xtr, ytr)
        i = gs.best_index_; fitted[name] = gs.best_estimator_
        out[name] = {**evaluate(fitted[name], Xtr, ytr, Xte, yte, cv), "cv_auc": gs.cv_results_["mean_test_score"][i],
                     "cv_sd": gs.cv_results_["std_test_score"][i], "params": {k[5:]: v for k, v in gs.best_params_.items()}}
        print(tag, name, round(out[name]["cv_auc"], 3), round(out[name]["auc"], 3), round(out[name]["recall"], 3), flush=True)
    best = max(out, key=lambda n: out[n]["cv_auc"])  # chosen on CV, never on the test set
    imp = permutation_importance(fitted[best], Xte, yte, scoring="roc_auc", n_repeats=30, random_state=SEED)
    joblib.dump(fitted[best], ROOT / f"models/{tag}.joblib")
    (ROOT / f"models/{tag}_metrics.json").write_text(json.dumps({"features": list(X.columns), "best": best, "models": out, "cohort": cohort,
        "importance": [[a, round(float(b), 4)] for a, b in sorted(zip(X.columns, imp.importances_mean), key=lambda t: -t[1])],
        "split": {"train": len(Xtr), "test": len(Xte)}, **(extra or {})}, default=float))
