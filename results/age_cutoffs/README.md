# Age-specific cutoffs: results

**Question:** if the model may answer "uncertain", are its cutoffs equally reliable for every age group?

## Method

- 99,343 hospital stays, after removing patients who died or went to hospice.
- Ten random splits: 60% training, 20% calibration, 20% test. No patient is in more than one part.
- Six unweighted models, using the settings already chosen for this project.
- Two cutoffs from the calibration part, with a 90% target. Above both is high risk, below both is low risk, in between is uncertain.
- Compared: the same cutoffs for everyone, and separate cutoffs for under 50, 50-69, 70-79, and 80 and over.
- Control: separate cutoffs for randomly shuffled ages. If grouping alone helped, this would help too.

## Main result

Readmitted patients wrongly called low risk (target: 10%), LightGBM:

| Age | Same cutoffs | Own cutoffs |
|---|---|---|
| Under 50 | 12.2% | 9.7% |
| 50-69 | 12.3% | 9.5% |
| 70-79 | 7.3% | 9.2% |
| 80 and over | 4.7% | 9.0% |

Gap between the best and worst age group, average of ten splits:

| Model | Same cutoffs | Own cutoffs | Shuffled ages (control) | Splits where own cutoffs were better |
|---|---|---|---|---|
| Logistic regression | 8.1 points | 4.3 | 7.7 | 9 of 10 |
| Random forest | 8.5 | 4.4 | 8.3 | 10 of 10 |
| XGBoost | 8.7 | 4.4 | 8.7 | 10 of 10 |
| Neural network | 7.3 | 3.4 | 7.2 | 9 of 10 |
| LightGBM | 8.2 | 3.8 | 8.1 | 10 of 10 |
| CatBoost | 8.7 | 3.9 | 8.5 | 10 of 10 |

![Missed patients by age group](missed_by_age.png)

## Limits

- Own cutoffs share the misses more evenly; they do not reduce the total (9.3% and 9.4% for LightGBM). More patients aged 70 and over are missed than before.
- About two thirds of patients are "uncertain".
- Part of the remaining gap is chance, because each age group has only about 350 to 800 readmitted patients per test set.
- The ten splits reuse the same patients, so they are not ten independent studies.
- The age groups were chosen during a pilot on the same data, and the model settings were tuned earlier on data that overlaps these test sets. Neither should favour one kind of cutoff, but a new dataset would be a stronger test.

## Files

| File | Contents |
|---|---|
| `triage_summary.csv` | Every model, method and age group, for 90% and 80% targets |
| `triage_by_split.csv` | The same for each split |
| `age_gap.csv` | Gap between age groups |
| `cutoffs.csv` | The cutoffs |
| `limited_staff.csv` | Readmissions found when only 5%, 10% or 20% can be called |
| `model_quality.csv` | AUC and PR-AUC |

## Run it again

```bash
python src/age_cutoffs_train.py      # about 10 minutes
python src/age_cutoffs_analyse.py    # under a minute
python -m unittest discover tests
```
