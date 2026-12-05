# Probabilistic Feasibility and Validation Limits

This stage examines the assumptions needed to translate environmental factors into a rare-event probability. Within the deep learning investigation, it clarifies why target definition, sample size, input availability, and independent validation must be addressed before model complexity.

## Recorded conditional-risk experiment

The target is at least one Category 4–5 Florida coastal landfall during October 26–November 10, 2026, using UTC and an exclusive end at November 11 00:00. The recorded issue date is October 12, 2026, with September environmental precursors.

The regional Poisson model uses the three annual factors from Task 2. A Beta conversion relates regional storms to the target landfall event. The **1.12% conditional research estimate** has an approximate model-conditional 95% interval of **0.00086%–6.48%**. This interval does not encompass all structural uncertainty and is not a prediction interval for a binary outcome.

The modern audit finds 38 regional storms and zero target events in 1966–2025; 29 regional storms fall within 1982–2025. Consequently, the target probability depends materially on prior and conversion assumptions. The recorded input audit uses observed SST/ENSO while integrating over distributions for nine missing atmospheric variables. See the saved availability evidence rather than treating those distributions as measurements.

## Evidence

- [Executed risk analysis](Predictive_risk_model.ipynb) and [methods and findings](Task3_Findings.md).
- [Baseline record](outputs/baseline_forecast.json), [assumption sensitivity](outputs/assumption_sensitivity.csv), and [event calibration audit](outputs/event_calibration_audit.csv).
- [Validation summary](outputs/validation_summary.json): rolling-origin evaluation of regional counts, which does not validate the exact landfall probability.
- [Input-access audit](data/data_access_audit.json) and source snapshots: forecast availability and provenance.

## Reproduce

From the repository root:

```bash
python -m pip install -r Task3/requirements.txt
python Task3/prepare_task3_data.py
python Task3/model_task3.py
python Task3/test_task3.py
```

The analysis depends on the Task 1 annual table, Task 2 weather features and PCA code, and the saved HURDAT2 snapshot. Configuration is in `config.json`; the scripts implement the recorded window, not an arbitrary-date forecasting service. This exploratory environment is distinct from the pinned neural-experiment environment.

## Implication for the neural experiment

A computable probability is not necessarily a validated prediction. The [deep learning experiment](../DeepLearning/README.md) therefore investigates a more directly testable component of hurricane behavior: 24-hour intensity change for an existing storm. It uses observed storm-level outcomes, fixed temporal splits, baseline comparisons, and a controlled compression ablation.

The conditional probabilities do not become neural labels or inputs. The comparison with ridge in the neural experiment is a same-target baseline comparison; this risk model addresses a different target and is not included in that performance ranking. Neither component establishes an operational emergency spending threshold.

[Research development](../RESEARCH_PATH.md) · [Project overview](../README.md)
