"""
Age-cutoff experiment, step 1: train six models on repeated patient-separated splits.

For each seed, patients are split 60/20/20 into training, calibration and test, so no
patient is in two parts. Patients who died or went to hospice are removed first.
Scores are cached in results/age_cutoffs/scores/ for age_cutoffs_analyse.py.

Usage: python src/age_cutoffs_train.py [--seeds 100 101 ...] [--models xgboost ...] [--threads 4]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupShuffleSplit

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.config import RESULTS_DIR
from src.models import get_model
from src.preprocessing import build_preprocessor, load_and_prepare_data

SCORES_DIR = RESULTS_DIR / "age_cutoffs" / "scores"
SEEDS = list(range(100, 110))  # not the seeds used in the pilot (0-9)
MODELS = ["logistic_regression", "random_forest", "xgboost", "dnn", "lightgbm", "catboost"]
# UCI codes: 11, 19, 20, 21 = expired; 13, 14 = hospice.
DIED_OR_HOSPICE = ["11", "13", "14", "19", "20", "21"]


def model_settings():
    """Unweighted settings already chosen for this project; nothing is tuned here."""
    with open(RESULTS_DIR / "best_parameters.json") as f:
        settings = json.load(f)
    settings["lightgbm"] = {"n_estimators": 120, "learning_rate": 0.08, "num_leaves": 31}
    settings["catboost"] = {"iterations": 150, "learning_rate": 0.08, "depth": 5}
    return settings


def load_cohort():
    X, y, raw = load_and_prepare_data()
    keep = ~raw["discharge_disposition_id"].astype(str).isin(DIED_OR_HOSPICE).values
    raw = raw[keep].reset_index(drop=True)
    return X[keep].reset_index(drop=True), y[keep], raw


def split_patients(patients, seed):
    index = np.arange(len(patients))
    train, rest = next(GroupShuffleSplit(1, test_size=0.4, random_state=seed).split(index, groups=patients))
    a, b = next(GroupShuffleSplit(1, test_size=0.5, random_state=seed).split(rest, groups=patients[rest]))
    return train, rest[a], rest[b]


def limit_threads(model, threads):
    for name in ("n_jobs", "thread_count"):
        if name in model.get_params():
            model.set_params(**{name: threads})
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    import torch
    torch.set_num_threads(args.threads)

    SCORES_DIR.mkdir(parents=True, exist_ok=True)
    settings = model_settings()
    X, y, raw = load_cohort()
    patients = raw["patient_nbr"].values
    for seed in args.seeds:
        todo = [m for m in args.models if not (SCORES_DIR / f"{m}_{seed}.npz").exists()]
        if not todo:
            continue
        train, cal, test = split_patients(patients, seed)
        assert not set(patients[train]) & set(patients[cal])
        assert not set(patients[np.r_[train, cal]]) & set(patients[test])
        preprocessor = build_preprocessor()
        Z_train = preprocessor.fit_transform(X.iloc[train])
        Z_cal, Z_test = preprocessor.transform(X.iloc[cal]), preprocessor.transform(X.iloc[test])
        for name in todo:
            start = time.time()
            model = limit_threads(get_model(name, **settings[name]), args.threads)
            model.fit(Z_train, y[train])
            np.savez_compressed(
                SCORES_DIR / f"{name}_{seed}.npz",
                cal=cal, test=test,
                p_cal=model.predict_proba(Z_cal)[:, 1], p_test=model.predict_proba(Z_test)[:, 1],
            )
            print(f"seed {seed} {name}: {time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
