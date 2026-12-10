# Experiment outputs

| Files | Use |
|---|---|
| `comparison.csv`, `paired_comparisons.csv` | Main results and paired storm-ID bootstrap intervals |
| `test_metrics.csv` | Pooled, annual, and individual-seed metrics |
| `test_predictions.csv` | Unique test initializations with observed and predicted changes |
| `rapid_intensification.csv`, `storm_errors.csv`, `case_selection.json` | Tail-event and storm-level error analysis |
| `resource_summary.csv`, `model_resources.csv` | Input dimensions, parameters, and measured refit time |
| `figures/` | Figures in PNG and PDF |
| `selection_lock.json`, `ridge_validation.csv`, `development_*.json` | Validation choices recorded before test scoring |
| `final_*.json`, `histories/`, `runtime.json` | Training records, learning curves, and software versions |
| `data_audit.json`, `split_summary.csv`, `feature_audit.csv` | Source, split, missing-value, and range checks |
| `uncertainty_method.json` | Resampling method and limitations |
| `model_bundle_manifest.json` | Release-bundle checksum and file inventory |

`checkpoints/` and `model_bundle.zip` are excluded from Git. Regenerate them by training or download the published bundle with `code/fetch_demo_bundle.py`. Derived data and prediction rows are attributed to Xu et al. (2021), Zenodo DOI 10.5281/zenodo.4784610, CC BY 4.0.

`practical/` contains the exploratory cohort, initial-intensity, screening-workload, and inference-latency study. Its separate development-model screening predictions must not be substituted for the main final-model predictions. See `../PRACTICAL_USE.md` for scope and reproduction.
