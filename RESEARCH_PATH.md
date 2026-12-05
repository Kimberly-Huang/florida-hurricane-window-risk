# Research Development: Hurricane Information, Representation, and Prediction

The deep learning experiment addresses a question developed through the repository's exploratory analyses: **what information is needed for a defensible hurricane prediction, and can a compact representation preserve it?** The stages below connect the evidence without treating different targets or datasets as interchangeable.

## 1. Establish the prediction problem

`Storm_history.ipynb` and `Task1/` investigate storms active in the Gulf, Caribbean, and Florida region during October 26–November 10. The historical exploration records 91 storms over 1851–2025. The audited Florida-box landfall filter contains zero Category 4–5 events in this calendar window; it is an approximate geography filter, not a definitive coastal intersection method.

The analysis distinguishes regional activity, maximum storm category, and intensity at landfall. These are different labels. Historical observation changes also complicate long-term trend claims. The implication for learning is that a narrow annual landfall target offers too few positive examples for a credible supervised neural classifier with the available data.

**Evidence:** [history notebook](Storm_history.ipynb), [track map](Task1/task1_map.png), [event audit](Task2/outputs/task1_audit.json).

## 2. Investigate environmental representation

`Task2/` constructs 13 September environmental predictors for 1982–2025, including years with no regional storms. Three rotated PCs retain 67.33% of standardized predictor variance. ENSO and Gulf shear are less well represented than several other variables.

This provides a concrete reason to question compression. A low-dimensional representation may summarize common variation while discarding information relevant to the prediction target. The neural experiment turns that concern into a controlled ablation with held-out forecast errors.

**Evidence:** [executed weather analysis](Task2/Weather_drivers.ipynb), [variance retention](Task2/outputs/explained_variance.csv), [variable retention](Task2/outputs/variable_information_retention.csv).

## 3. Examine probabilistic assumptions and forecast availability

`Task3/` connects the annual factors to regional storm counts through a Poisson model, then applies a Beta landfall/intensity conversion. Its recorded October 12, 2026 analysis yields a 1.12% conditional probability for the specified Florida window. With no observed target events in the modern calibration window, that estimate depends strongly on prior and structural assumptions. Missing atmospheric inputs introduce additional dependence on modeled weather distributions.

The exercise exposes the difference between calculating a probability and validating it. Regional-count backtests do not validate the exact landfall event. This informs the scope of the deep learning experiment: a fixed 24-hour target, many storm-level training cases, explicitly available forecast inputs, and independent-season evaluation.

**Evidence:** [risk analysis](Task3/Predictive_risk_model.ipynb), [sensitivity](Task3/outputs/assumption_sensitivity.csv), [validation summary](Task3/outputs/validation_summary.json).

## 4. Test the representation question with deep learning

`DeepLearning/` reimplements the 24-hour MLP experiment of Xu et al. (2021), using their 121 SHIPS predictors and observed wind-change labels. Development validation selects epochs before test scoring. Final training uses 58,995 records through 2018; independent evaluation uses 1,348 unique operational records in 2019–2020.

The compact architecture is held constant across raw, three-PC, and 80%-variance PCA inputs. The raw ensemble achieves 7.74 kt MAE, versus 11.04 kt with three PCs and 9.65 kt with 20 PCs retaining 80% variance. This tests predictive information retention directly under the registered architecture and training budget.

**Evidence:** [protocol](DeepLearning/protocol.md), [selection lock](DeepLearning/results/selection_lock.json), [executed experiment](DeepLearning/code/Forecasting_experiments.ipynb), [paired comparisons](DeepLearning/results/paired_comparisons.csv).

## What connects the stages

| Aspect | Environmental and risk exploration | Neural forecasting experiment |
|---|---|---|
| Observation unit | Annual September environment and seasonal-window events | Individual storm initialization |
| Representation | 13 variables; three rotated PCs | 121 SHIPS predictors; raw or freshly fitted PCA |
| Target | Regional counts and conditional rare landfall event | Observed 24-hour maximum-wind change |
| Role | Define limitations and develop the compression question | Test nonlinear prediction and compression with independent outcomes |
| Transfer | Research questions, temporal-validation principles, and diagnostic reasoning | No annual feature rows, factor weights, or risk probabilities are transferred as neural inputs or labels |

The project therefore develops its prediction task as the evidence becomes clearer. The intensity experiment does not validate the Florida-window probability or replace a landfall model. Its contribution is an evaluated deep learning method and a measured answer to the representation question.

## 5. Examine usefulness beyond average error

The [practical-use extension](DeepLearning/PRACTICAL_USE.md) asks whether aggregate skill survives cohort restrictions, how it changes with initial intensity, and whether fewer missed RI events justify more review cases. It also measures loaded-model CPU latency. This extension follows inspection of the primary results and is explicitly exploratory. A frozen development model supplies both validation and test screening forecasts; the refitted main model retains its original evaluation. The next confirmatory step requires fresh seasons and intended-user workload assessment.
