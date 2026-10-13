#!/usr/bin/env python3
"""
Per-feature SHAP importances of the trained tree models (RF, XGBoost, CatBoost)
for both energy targets.

Run it after the 'train' stage, from the repository root:

    python tools/shap_importance.py outputs/ml_analysis

It reads <ml_analysis>/features_data.pkl and <ml_analysis>/models/trained_ml_models.pkl
and writes:

    <ml_analysis>/shap_importances.csv     target, model, feature_name, importance
    <ml_analysis>/shap_concentration.csv   share of the total importance carried by
                                           the top 1, 5, 20 and 100 features

The importance of a feature is its mean absolute SHAP value over the test set
(at most 500 structures), computed with the same 80:20 split and seed as training.
Requires the 'shap' package (see environment_ml-sapie-env.yml).
"""
import pickle
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

ML_DIR = sys.argv[1] if len(sys.argv) > 1 else "outputs/ml_analysis"
TEST_SIZE, SEED, MAX_SAMPLES = 0.2, 42, 500   # same split and seed as training

with open(f"{ML_DIR}/features_data.pkl", "rb") as f:
    features = pickle.load(f)
with open(f"{ML_DIR}/models/trained_ml_models.pkl", "rb") as f:
    models = pickle.load(f)

# The 'train' stage stores the feature vectors already standardized (and reduced,
# when feature reduction is enabled), exactly as the models saw them. They must
# not be transformed again here.
X_all = np.asarray(features["feature_vectors"])
names = list(features["feature_names"])
results = features.get("results", [])

valid = [i for i, r in enumerate(results)
         if r.get("total_energies") and r.get("adsorption_energies")]
X = X_all[valid]
y_tot = np.array([results[i]["total_energies"][0][0] for i in valid])
y_ads = np.array([results[i]["adsorption_energies"][0][0] for i in valid])

if len(names) != X.shape[1]:
    sys.exit(f"Feature names ({len(names)}) do not match the feature matrix "
             f"({X.shape[1]} columns). Retrain without feature reduction to use this tool.")

import shap  # noqa: E402


def tree_shap(model, X):
    """TreeSHAP values, falling back on the native XGBoost implementation."""
    X = np.asarray(X)
    last = None
    candidates = [model]
    if hasattr(model, "get_booster"):
        candidates.append(model.get_booster())
    for obj in candidates:
        try:
            explainer = shap.TreeExplainer(obj, feature_perturbation="tree_path_dependent")
            return np.asarray(explainer.shap_values(X, check_additivity=False))
        except Exception as e:  # noqa: BLE001
            last = e
    if hasattr(model, "get_booster"):
        import xgboost as xgb
        booster = model.get_booster()
        contribs = booster.predict(xgb.DMatrix(X, feature_names=booster.feature_names),
                                   pred_contribs=True)
        return np.asarray(contribs)[:, :-1]   # last column is the bias term
    raise last


rows, conc = [], []
for target, y, key in [("total_energy", y_tot, "predictor_total"),
                       ("adsorption_energy", y_ads, "predictor_ads")]:
    _, X_test, _, _ = train_test_split(X, y, test_size=TEST_SIZE, random_state=SEED)
    X_sample = X_test[:MAX_SAMPLES]
    predictor = models.get(key)
    for mname, model in (getattr(predictor, "models", None) or {}).items():
        if mname.lower() not in ("rf", "xgb", "cb"):
            continue
        imp = np.abs(tree_shap(model, X_sample)).mean(axis=0).ravel()
        rows += [(target, mname.lower(), fn, float(v)) for fn, v in zip(names, imp)]
        share = np.sort(imp)[::-1].cumsum() / imp.sum()
        conc.append((target, mname.lower(), *(float(share[k - 1]) for k in (1, 5, 20, 100))))
        print(f"{target:18s} {mname:4s} done ({X_sample.shape[0]} structures)")

pd.DataFrame(rows, columns=["target", "model", "feature_name", "importance"]).to_csv(
    f"{ML_DIR}/shap_importances.csv", index=False)
pd.DataFrame(conc, columns=["target", "model", "top1", "top5", "top20", "top100"]).to_csv(
    f"{ML_DIR}/shap_concentration.csv", index=False)
print(f"Wrote {ML_DIR}/shap_importances.csv and {ML_DIR}/shap_concentration.csv")
