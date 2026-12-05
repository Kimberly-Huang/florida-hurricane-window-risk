# Environmental Representation and Information Retention

This stage investigates whether correlated hurricane-environment variables can be summarized with a small set of factors. It develops the representation question evaluated by the repository's deep learning experiment: **does preserving input variance preserve useful predictive information?**

## Data and finding

`data/weather_features_september.csv` contains 44 annual records for 1982–2025 and 13 September predictors, including years without regional storms. Three rotated PCs retain **67.33%** of standardized variance. Retention varies across variables, with weaker representation of ENSO and Gulf shear. The storm-count columns in `weather_with_task1_counts.csv` are not PCA inputs.

The annual precursor design uses September conditions for a late-October/early-November window. It is suitable for this exploratory seasonal question, not a source of storm-level neural training cases.

## Analysis and outputs

| Artifact | Purpose |
|---|---|
| [Weather_drivers.ipynb](Weather_drivers.ipynb) | Executed environmental analysis |
| [Task2_Findings.md](Task2_Findings.md) | Detailed methods and results |
| `outputs/factor_scores.csv` | Three annual factors for the conditional-risk analysis |
| `outputs/transform.json`, `outputs/factor_weights.csv` | Feature order, scaling, and scoring transformation |
| `outputs/rotated_loadings.csv` | Variable-factor correlations, distinct from scoring weights |
| `outputs/variable_information_retention.csv` | Information retained for each input variable |
| `outputs/temporal_reconstruction_validation.csv` | Temporal reconstruction checks |

## Reproduce

From the repository root:

```bash
python -m pip install -r Task2/requirements.txt
python Task2/reduce_weather.py
python Task2/audit_task1.py
```

Annual feature tables and the HURDAT2 audit snapshot are versioned. To rebuild weather features from NOAA, run `python Task2/build_weather_data.py` before reduction. Re-downloadable NetCDF caches are excluded from Git; exact source requests and hashes are recorded in `data/source_manifest.json`. Source revisions can change regenerated values.

## Connection to prediction

The factors feed the [conditional-risk exploration](../Task3/README.md). Their uneven information retention motivates the [neural compression ablation](../DeepLearning/README.md), which fits its own PCA on 121 storm-level SHIPS predictors. The annual transform is not reused by the MLP; variance-retention percentages across these datasets are not directly comparable.

The recorded forecast-availability audit is documented in Task 3. Historical factor estimation does not establish that all atmospheric inputs are available for a particular forecast date.

[Research development](../RESEARCH_PATH.md) · [Project overview](../README.md)
