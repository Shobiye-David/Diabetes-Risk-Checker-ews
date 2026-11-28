"""Run: python -m ml.make_docs  -> docs/MODEL_CARD.md, generated from the same JSON the web app reads."""
import json
from ml.common import ROOT

s = json.loads((ROOT / "models/osun_metrics.json").read_text()); b = s["models"][s["best"]]; (tn, fp), (fn, tp) = b["cm"]
rows = "\n".join(f"| {n} | {m['accuracy']:.3f} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | {m['auc']:.3f} | {m['cv_auc']:.3f} ± {m['cv_sd']:.3f} | {m['threshold']:.2f} |" for n, m in s["models"].items())
imp = "\n".join(f"{i}. {f} ({v:.3f})" for i, (f, v) in enumerate(s["importance"], 1))
(ROOT / "docs/MODEL_CARD.md").write_text(f"""# Model card
Research prototype. Not a substitute for professional medical diagnosis.

**Data:** Osun State University, Nigeria (1,500 records; features: age, sex, BMI, systolic pressure, glucose, HbA1c, family history, hypertension history). Single institution. Includes glucose and HbA1c, so it supports diagnostic classification, not an early-detection claim.
**Split:** {s['split']['train']} train / {s['split']['test']} test (stratified, random_state=42). Positive class = diabetic (1). No SMOTE: classes are near-balanced (54.7% / 45.3%).

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | CV AUC ± SD | Threshold |
|---|---|---|---|---|---|---|---|
{rows}

Best model by CV AUC: **{s['best']}**. Test confusion matrix: TP {tp}, FN {fn}, FP {fp}, TN {tn}.
ROC-AUC 95% bootstrap interval {b['ci']['auc'][0]:.2f} to {b['ci']['auc'][1]:.2f}; recall {b['ci']['recall'][0]:.2f} to {b['ci']['recall'][1]:.2f}.
Research targets (AUC 0.85, recall 75%): AUC {'met' if b['auc'] >= .85 else 'not met'}, recall {'met' if b['recall'] >= .75 else 'not met'}.

Permutation importance (drop in test ROC-AUC when a feature is shuffled):
{imp}

## Limits
- One institution; may not generalise.
- Scores are not calibrated probabilities.
- Moderate band (0.15 below the threshold) is a design choice; High means score >= the CV-chosen threshold.
""")
