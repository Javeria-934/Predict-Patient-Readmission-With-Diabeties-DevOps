"""
Two-cutoff (conformal) triage of readmission scores.

Each patient gets the set of answers that cannot be ruled out:
  only "yes" -> high risk, only "no" -> low risk, both or neither -> uncertain.

Class-conditional cutoffs aim to keep the true answer in the set for a share of
at least 1 - alpha of readmitted patients and, separately, of other patients.
"""

import numpy as np


def conformal_quantile(scores, alpha):
    """Smallest score q such that at least ceil((n + 1)(1 - alpha)) of n scores are <= q."""
    scores = np.sort(np.asarray(scores, dtype=float))
    rank = int(np.ceil((len(scores) + 1) * (1 - alpha)))
    return np.inf if rank > len(scores) else float(scores[rank - 1])


def fit_cutoffs(prob, y, alpha, class_conditional=True):
    """Return (lower, upper): "yes" is kept if prob >= lower, "no" is kept if prob <= upper."""
    prob, y = np.asarray(prob, dtype=float), np.asarray(y)
    if class_conditional:
        q_yes = conformal_quantile(1 - prob[y == 1], alpha)
        q_no = conformal_quantile(prob[y == 0], alpha)
    else:
        q_yes = q_no = conformal_quantile(np.where(y == 1, 1 - prob, prob), alpha)
    return 1 - q_yes, q_no


def fit_group_cutoffs(prob, y, groups, alpha):
    """One pair of class-conditional cutoffs per group."""
    groups = np.asarray(groups)
    return {g: fit_cutoffs(prob[groups == g], y[groups == g], alpha) for g in np.unique(groups)}


def keep_answers(prob, lower, upper):
    """Return two boolean arrays: is "yes" kept, is "no" kept. Cutoffs may be per patient."""
    # The tolerance stops rounding in 1 - (1 - p) from dropping a score equal to the cutoff.
    return prob >= lower - 1e-12, prob <= upper + 1e-12


def triage(prob, lower, upper):
    """Return "high", "low" or "uncertain" for each patient."""
    yes, no = keep_answers(prob, lower, upper)
    return np.where(yes & ~no, "high", np.where(no & ~yes, "low", "uncertain"))
