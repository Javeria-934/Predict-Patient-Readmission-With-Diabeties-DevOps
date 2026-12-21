"""Age groups that get their own cutoffs. Kept separate so the API does not load the training code."""

import numpy as np
import pandas as pd

AGES = ["<50", "50-69", "70-79", "80+"]


def age_groups(age):
    """Turn age bands such as "[60-70)" into one of the four AGES."""
    decade = pd.Series(age).str.extract(r"\[(\d+)-")[0].astype(int)
    return np.select([decade < 50, decade < 70, decade < 80], AGES[:3], AGES[3])
