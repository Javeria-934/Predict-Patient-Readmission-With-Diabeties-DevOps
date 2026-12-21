"""
Age-cutoff experiment, step 2: turn cached scores into result tables and a figure.

Compares, on patients the models never saw:
  one_cutoff_0.5   yes/no at 0.5
  standard         conformal, one cutoff rule for everyone, ignoring the outcome class
  shared           class-conditional conformal, same two cutoffs for every age
  own              class-conditional conformal, separate cutoffs per age group
  shuffled         as "own", but with ages shuffled (control: grouping alone should not help)

Usage: python src/age_cutoffs_analyse.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.age_cutoffs_train import MODELS, SCORES_DIR, SEEDS, load_cohort
from src.conformal import fit_cutoffs, fit_group_cutoffs, keep_answers, triage

OUT = SCORES_DIR.parent
AGES = ["<50", "50-69", "70-79", "80+"]
ALPHAS = [0.1, 0.2]
BUDGETS = [0.05, 0.10, 0.20]
NAMES = {
    "logistic_regression": "Logistic regression", "random_forest": "Random forest", "xgboost": "XGBoost",
    "dnn": "Neural network", "lightgbm": "LightGBM", "catboost": "CatBoost",
}


def age_groups(age):
    decade = pd.Series(age).str.extract(r"\[(\d+)-")[0].astype(int)
    return np.select([decade < 50, decade < 70, decade < 80], AGES[:3], AGES[3])


def share(mask, of):
    return mask[of].mean() if of.any() else np.nan


def triage_rows(p, y, age, group, yes, no):
    """One row for all ages together and one per age group."""
    for name in ["all"] + AGES:
        m = np.ones(len(y), bool) if name == "all" else age == name
        pos, neg = m & (y == 1), m & (y == 0)
        high, low, unsure = group == "high", group == "low", group == "uncertain"
        yield {
            "age": name, "patients": m.sum(), "readmitted": pos.sum(), "readmission_rate": y[m].mean(),
            "coverage_all": share(np.where(y == 1, yes, no), m),
            "coverage_readmitted": share(yes, pos), "coverage_not_readmitted": share(no, neg),
            "missed": share(low, pos), "found": share(high, pos), "referred": share(unsure, pos),
            "share_high": share(high, m), "share_uncertain": share(unsure, m), "share_low": share(low, m),
            "rate_in_high": share(y == 1, m & high), "rate_in_low": share(y == 1, m & low),
        }


def analyse_split(name, seed, y_all, age_all, inpatient_all):
    d = np.load(SCORES_DIR / f"{name}_{seed}.npz")
    y_cal, y, age_cal, age = y_all[d["cal"]], y_all[d["test"]], age_all[d["cal"]], age_all[d["test"]]
    p_cal, p = d["p_cal"].astype(float), d["p_test"].astype(float)
    rng = np.random.default_rng(seed)
    base = {"model": name, "seed": seed}

    triage_out, cutoffs = [], []

    def add(alpha, method, yes, no, group):
        triage_out.extend({**base, "alpha": alpha, "method": method, **r} for r in triage_rows(p, y, age, group, yes, no))

    yes = p >= 0.5
    add(np.nan, "one_cutoff_0.5", yes, ~yes, np.where(yes, "high", "low"))
    fake_cal, fake = rng.permutation(age_cal), rng.permutation(age)
    for alpha in ALPHAS:
        for method, cc in (("standard", False), ("shared", True)):
            lo, hi = fit_cutoffs(p_cal, y_cal, alpha, cc)
            add(alpha, method, *keep_answers(p, lo, hi), triage(p, lo, hi))
            cutoffs.append({**base, "alpha": alpha, "method": method, "age": "all", "lower": lo, "upper": hi})
        for method, g_cal, g in (("own", age_cal, age), ("shuffled", fake_cal, fake)):
            pairs = fit_group_cutoffs(p_cal, y_cal, g_cal, alpha)
            lo, hi = (np.array([pairs[k][i] for k in g]) for i in (0, 1))
            add(alpha, method, *keep_answers(p, lo, hi), triage(p, lo, hi))
            if method == "own":
                cutoffs += [{**base, "alpha": alpha, "method": method, "age": k, "lower": v[0], "upper": v[1]}
                            for k, v in pairs.items()]

    tie = rng.random(len(y)) * 1e-9
    budget_out = []
    for method, score in (("model", p + tie), ("past_admissions", inpatient_all[d["test"]] + tie), ("random", tie)):
        order = np.argsort(-score)
        for b in BUDGETS:
            top = order[: int(b * len(y))]
            budget_out.append({**base, "method": method, "budget": b,
                               "readmissions_found": y[top].sum() / y.sum(), "precision": y[top].mean()})
    quality = {**base, "auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p)}
    return triage_out, cutoffs, budget_out, quality


def summarise(df, keys):
    """Mean and standard deviation over the random splits."""
    out = df.drop(columns="seed").groupby(keys, sort=False, dropna=False).agg(["mean", "std"])
    out.columns = [c if s == "mean" else f"{c}_sd" for c, s in out.columns]
    return out.round(4).reset_index()


def age_gap(triage_df):
    """Largest minus smallest age-group miss rate, per model, split and method."""
    d = triage_df[triage_df["age"].ne("all") & triage_df["alpha"].notna()]
    g = d.groupby(["model", "alpha", "method", "seed"], sort=False)["missed"].agg(["min", "max"])
    g["gap"] = g["max"] - g["min"]
    g = g["gap"].unstack("method")
    out = g.groupby(["model", "alpha"], sort=False).mean()[["shared", "own", "shuffled"]].add_prefix("gap_").round(4)
    out["splits_where_own_is_smaller"] = (g["own"] < g["shared"]).groupby(["model", "alpha"], sort=False).sum()
    out["splits"] = g.groupby(["model", "alpha"], sort=False).size()
    return out.reset_index()


def draw(summary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid = "#0b0b0b", "#52514e", "#e1e0d9"
    styles = {"shared": ("#2a78d6", "o", "Same cutoffs for every age"), "own": ("#eb6834", "D", "Own cutoffs per age group")}
    fig, axes = plt.subplots(2, 3, figsize=(10, 6), sharex=True, sharey=True, facecolor="#fcfcfb")
    d = summary[(summary["alpha"] == 0.1) & summary["age"].isin(AGES)]
    for ax, model in zip(axes.flat, MODELS):
        ax.set_facecolor("#fcfcfb")
        ax.axhline(10, color=muted, lw=1, ls="--", zorder=1)
        for offset, (method, (color, marker, label)) in zip((-0.12, 0.12), styles.items()):
            r = d[(d["model"] == model) & (d["method"] == method)].set_index("age").loc[AGES]
            x = np.arange(len(AGES)) + offset
            ax.errorbar(x, r["missed"] * 100, yerr=r["missed_sd"] * 100, fmt=marker, ms=8, color=color, lw=2,
                        mec="#fcfcfb", mew=1, label=label, zorder=3)
        ax.set_title(NAMES[model], loc="left", fontsize=11, color=ink)
        ax.set_xticks(range(len(AGES)), AGES)
        ax.set_ylim(0, None)
        ax.grid(axis="y", color=grid, lw=0.8)
        ax.tick_params(colors=muted, length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    fig.supylabel("Readmitted patients called low risk (%)", fontsize=10, color=muted)
    fig.supxlabel("Age group", fontsize=10, color=muted)
    fig.suptitle("Shared cutoffs miss some age groups more than others", x=0.01, ha="left", fontsize=13, color=ink)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.005, 0.955), ncol=2, frameon=False, labelcolor=ink)
    fig.text(0.99, 0.925, "Dashed line: 10% target. Bars: ±1 SD over random splits.", ha="right", fontsize=9, color=muted)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, dpi=200)


def main():
    _, y, raw = load_cohort()
    age, inpatient = age_groups(raw["age"]), raw["number_inpatient"].astype(float).values
    parts = [analyse_split(m, s, y, age, inpatient) for m in MODELS for s in SEEDS]
    triage_df = pd.DataFrame([r for p in parts for r in p[0]])
    cutoffs = pd.DataFrame([r for p in parts for r in p[1]])
    budget = pd.DataFrame([r for p in parts for r in p[2]])
    quality = pd.DataFrame([p[3] for p in parts])

    summary = summarise(triage_df, ["model", "alpha", "method", "age"])
    summary.to_csv(OUT / "triage_summary.csv", index=False)
    triage_df.round(5).to_csv(OUT / "triage_by_split.csv", index=False)
    summarise(cutoffs, ["model", "alpha", "method", "age"]).to_csv(OUT / "cutoffs.csv", index=False)
    summarise(budget, ["model", "method", "budget"]).to_csv(OUT / "limited_staff.csv", index=False)
    summarise(quality, ["model"]).to_csv(OUT / "model_quality.csv", index=False)
    age_gap(triage_df).to_csv(OUT / "age_gap.csv", index=False)
    draw(summary, OUT / "missed_by_age.png")
    print(f"Saved tables and figure to {OUT}")


if __name__ == "__main__":
    main()
