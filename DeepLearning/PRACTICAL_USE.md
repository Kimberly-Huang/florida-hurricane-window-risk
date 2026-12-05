# Practical Value and Exploratory Screening Study

## Intended use

The project supports research into hurricane-intensity guidance and the design of human review workflows. Its contribution is evidence about where a compact neural model helps, where its errors grow, and what additional review workload accompanies better detection of rapid intensification (RI).

This extension was designed **after inspecting the primary test results**. Its plan is recorded in `config/practical_extension.json`; it is exploratory and requires confirmation on fresh seasons. The registered primary models, predictions, and headline scores are unchanged.

## 1. Identify where the model is useful

Removing invest identifiers leaves 876 cases in 49 non-invest storm-ID groups. The main compact ensemble achieves **8.70 kt MAE**, compared with **10.60 kt for ridge**. The paired compact-minus-ridge interval is **−2.83 to −1.11 kt**, supporting an advantage within this sensitivity analysis. Paper width achieves 8.65 kt; the compact model is not uniformly the most accurate option.

| Initial sustained wind | Cases | Compact MAE | Ridge MAE |
|---|---:|---:|---:|
| <34 kt | 176 | 5.34 kt | 6.81 kt |
| 34–<64 kt | 474 | 7.85 kt | 8.81 kt |
| 64–<96 kt | 152 | 11.83 kt | 14.53 kt |
| ≥96 kt | 74 | 15.68 kt | 23.00 kt |

These are initial-wind strata, not verified storm-status classes. Only nine groups contribute to the ≥96 kt stratum, and the rows are not independent samples. Among the 472 invest records, persistence performs better than the compact model (5.19 versus 5.95 kt MAE). This is evidence against applying one average performance claim to every storm regime.

## 2. Explore a human-review trigger

**Question:** could a lower predicted-change threshold identify more RI cases for further analyst review?

The prototype uses the frozen **development** compact ensemble trained through 2016, with the same weights and preprocessing for validation and test. It is distinct from the refitted main model. The largest half-knot threshold meeting an illustrative 80% empirical validation-recall target is selected on non-invest 2017–2018 cases: **predicted change ≥7.5 kt**. The event definition remains **observed change ≥30 kt in 24 hours**. Lowering the review threshold does not redefine RI or turn predicted knots into a probability.

| Fixed rule, evaluated on 876 non-invest 2019–2020 cases | Predicted change ≥30 kt | Validation-selected ≥7.5 kt |
|---|---:|---:|
| RI cases identified / observed | 9 / 52 | 42 / 52 |
| RI cases missed | 43 | 10 |
| Cases sent for review | 12 | 242 |
| Reviews without observed RI | 3 | 200 |
| RI recall | 17.3% | 80.8% |
| Fraction of all cases reviewed | 1.4% | 27.6% |
| RI precision | 75.0% | 17.4% |

The rule identifies 33 additional RI cases at the cost of 230 additional reviews, of which 197 do not develop RI. A review without RI is not proof that the storm was harmless; it is a false positive for this specific endpoint. The analysis does not price reviewer time, establish agency capacity, or select an economically optimal policy.

The 95% storm-ID bootstrap interval for review-rule recall is **63.0–93.1%**, and for precision **9.2–25.8%**. Thus 80.8% is an observed two-season result, not a promised future sensitivity. The validation period was also used for early stopping. Fresh seasons and an independent calibration period are needed before evaluating any operational use. Threshold selection itself uses validation outcomes only, but this supplemental study is not a new untouched confirmatory test.

![Exploratory practical evidence](results/practical/practical_evidence.png)

The left panel evaluates the registered final model. The right panel evaluates the separate, frozen development-model screening prototype. The models and case definitions are deliberately reported rather than mixed into one score.

## 3. Measure the computation, not just the parameter count

With models already loaded, four CPU threads on the recorded arm64 machine, and 100 repetitions after warm-up:

| Model | One-case median | 128-case median |
|---|---:|---:|
| Three-member compact ensemble | 0.177 ms | 0.431 ms |
| One paper-width network | 0.329 ms | 3.274 ms |

This measures preprocessing plus forward passes. It excludes obtaining SHIPS forecasts, downloading data, starting Python, loading weights, HTTP overhead, and operational integration. Cheap inference makes local research and demonstration accessible; it does not solve forecast-data availability or reliability. Timings are machine-specific, not a universal speed guarantee.

## A realistic path to use

A candidate analyst workflow would attach a forecast and a review flag to an existing advisory, send flagged cases for comparison with official guidance and current observations, and log the disposition and later outcome. Unflagged cases must retain normal monitoring: this prototype misses 10 of 52 RI cases in the test cohort. The current demo remains an archived-forecast explorer; it does not implement an operational review queue.

Intensity change alone cannot determine local wind exposure or an evacuation/funding decision. NHC wind-speed probabilities combine track, intensity, wind radii, and their uncertainties. Those ingredients are outside this model. [NHC product description](https://www.nhc.noaa.gov/templates/graphics_wsp_inc.shtml).

Before further use, the next study should:

1. Freeze the model and review rule, then test newer seasons that played no role in these analyses.
2. Reconcile storm identifiers and document exactly which predictors were available at each issue time.
3. Compare with official or established operational intensity guidance on identical cases.
4. Measure review workload and missed events with intended users; evaluate calibration and uncertainty before considering probabilistic decisions.

## Reproduce and inspect

From `DeepLearning/`, complete the main data preparation and model-development instructions first. Development checkpoints are not included in the inference-only release bundle. Then run:

```bash
python code/practical_analysis.py
python -m unittest discover -s code -p 'test_*.py'
```

The [output directory](results/practical/) contains scenario metrics, paired intervals, the selected review rule, per-case screening predictions, confusion counts, bootstrap intervals, timings, and provenance hashes. `vs0` units are verified against Xu et al. (2021), Table 7 and Appendix A1. The primary prediction-file hash is checked before and after the extension. The [research path](../RESEARCH_PATH.md) explains how this study develops the repository's representation and validation questions.
