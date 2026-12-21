"""
Train the model behind the app's risk meter and set its cutoffs for each age group.

It uses only the details the form collects. Reusing the 44-column model with the other
columns left blank would make its cutoffs wrong. The method is the same as in
age_cutoffs_train.py: separate patients for training, calibration and test.

Usage: python src/train_triage_model.py
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.age_cutoffs_analyse import AGES, age_groups
from src.age_cutoffs_train import SEEDS, load_cohort, model_settings, split_patients
from src.config import CATEGORICAL_FEATURES, NUMERICAL_FEATURES, RESULTS_DIR
from src.conformal import fit_group_cutoffs, triage
from src.models import get_model
from src.preprocessing import build_preprocessor

OUT = RESULTS_DIR / "triage"
ALPHA = 0.1
FIELDS = [
    "time_in_hospital", "number_inpatient", "number_emergency", "number_outpatient", "num_lab_procedures",
    "num_medications", "number_diagnoses", "diag_1", "A1Cresult", "insulin", "change", "diabetesMed",
    "age", "gender", "discharge_disposition_id",
]


def fit_model(X, y, rows):
    return Pipeline([
        ("preprocessor", build_preprocessor([c for c in NUMERICAL_FEATURES if c in FIELDS],
                                            [c for c in CATEGORICAL_FEATURES if c in FIELDS])),
        ("classifier", get_model("lightgbm", **model_settings()["lightgbm"])),
    ]).fit(X.iloc[rows][FIELDS], y[rows])


def score(model, X, rows):
    return model.predict_proba(X.iloc[rows][FIELDS])[:, 1]


def evaluate(X, y, age, patients):
    """Reliability of the method on unseen patients: average over the ten splits of the main experiment."""
    aucs, rows = [], []
    for seed in SEEDS:
        train, cal, test = split_patients(patients, seed)
        model = fit_model(X, y, train)
        cutoffs = fit_group_cutoffs(score(model, X, cal), y[cal], age[cal], ALPHA)
        p = score(model, X, test)
        aucs.append(roc_auc_score(y[test], p))
        for name in AGES:
            m = age[test] == name
            result, back = triage(p[m], *cutoffs[name]), y[test][m] == 1
            rows.append({"age_group": name, "missed": (result[back] == "low").mean(),
                         **{f"rate_{k}": back[result == k].mean() for k in ("low", "uncertain", "high")}})
    return float(np.mean(aucs)), pd.DataFrame(rows).groupby("age_group").mean()


def main():
    X, y, raw = load_cohort()
    age, patients = age_groups(raw["age"]), raw["patient_nbr"].values
    auc, tested = evaluate(X, y, age, patients)

    # The app's model: train on 60% of patients, set the cutoffs on the other 40%.
    train, cal, test = split_patients(patients, SEEDS[0])
    held_out = np.r_[cal, test]
    model = fit_model(X, y, train)
    cutoffs = fit_group_cutoffs(score(model, X, held_out), y[held_out], age[held_out], ALPHA)

    config = {
        "fields": FIELDS,
        "target": 1 - ALPHA,
        "average_readmission_rate": round(float(y.mean()), 4),
        "mean_test_auc": round(auc, 4),
        "age_groups": [
            {"age_group": g, "lower": cutoffs[g][0], "upper": cutoffs[g][1],
             "mean_test": {k: round(float(v), 4) for k, v in tested.loc[g].items()}}
            for g in AGES
        ],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, OUT / "model.joblib")
    with open(OUT / "config.json", "w") as f:
        json.dump(config, f, indent=2)
    print(json.dumps(config, indent=1))


if __name__ == "__main__":
    main()
