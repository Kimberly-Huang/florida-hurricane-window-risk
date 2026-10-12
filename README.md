# Florida Hurricane Window Risk

**A data-driven study of Category 4–5 hurricane landfall risk on Florida's coast during October 26–November 10, 2026.**

佛罗里达飓风时间窗口风险研究：从历史风暴分析、气象变量降维，到概率建模、情景模拟与应急准备决策。

The target is **at least one Florida coastal landfall at Category 4 or 5 intensity during the specified window**, including both endpoints (16 days). A storm reaching Category 4–5 elsewhere is not the target event.

## Research progress

| Task | Status | Main artifact |
|---|---|---|
| 1. Historical data processing and trend discovery | Analysis completed and independently reproduced; landfall geography remains an approximate filter | [Storm history notebook](Storm_history.ipynb), [review](Task2/Task1_Review.md) |
| 2. Weather variable reduction | First empirical analysis completed; information-preservation criterion remains unresolved | [Weather drivers notebook](Task2/Weather_drivers.ipynb), [findings](Task2/Task2_Findings.md) |
| 3. Predictive risk modeling | Conditional research baseline computed; exact-event calibration unresolved | [Executed model notebook](Task3/Predictive_risk_model.ipynb), [findings](Task3/Task3_Findings.md) |
| 4. Scenario simulation and uncertainty | Pending | Planned 5,000+ simulations |
| 5. Emergency management briefing | Pending | Probability estimate and operational action threshold |

Task 3 produces a **1.12% conditional research baseline** as of October 12, 2026. It depends materially on the rare-event prior and missing-weather assumptions; it is not an operationally validated forecast. No operational spending threshold has been issued.

## Current findings

- **Task 1:** 91 tropical/subtropical storms and 1,388 track points in the regional October 26–November 10 window over 1851–2025. Seven storms reached Category 4–5 within that region and window; the original Florida-box filter contains **zero Category 4–5 landfall records**. Zero observed events is not proof of zero risk.
- **Trends:** the full historical record shows significant growth in regional storm counts, while conclusions in modern observation periods depend on the test and start year. This is not a trend estimate for the exact Florida landfall event.
- **Task 2:** 44 annual observations (1982–2025), with 13 September environmental predictors from NOAA. Three rotated principal components retain **67.33%** of standardized predictor variance; ENSO and Gulf wind shear are weakly represented.
- **Task 3:** a three-factor regional Poisson model and an explicit Beta landfall/intensity conversion model give 1.12%, with an approximate model-conditional 95% probability interval of 0.00086%–6.48%. This does not encompass all structural uncertainty. Regional-count backtests do not validate the exact landfall probability.
- **Timing and availability:** Task 2 initially assumed October 10, 2026; Task 3 explicitly advances the issue date to October 12 while keeping September precursor definitions. Current SST/ENSO are observed, but nine atmospheric variables are integrated over a modeled distribution because NOAA R1 production stopped in March 2026. Historical data vintages and release delays remain limitations.

![Historical storm tracks during the calendar window](Task1/task1_map.png)

## Repository layout

```text
Storm_history.ipynb            Original historical analysis notebook
Task1/                        Historical tables and figures
Task2/
  Weather_drivers.ipynb        Executed PCA analysis and interpretation
  Task1_Review.md              Chinese review of the historical analysis
  Task2_Findings.md            Detailed English methods and findings
  build_weather_data.py       NOAA download and feature construction
  reduce_weather.py           PCA, rotation and reconstruction diagnostics
  audit_task1.py              Independent historical count/trend audit
  requirements.txt            Python dependencies
  data/                       Annual features, variable dictionary, manifest
    raw/                      Versioned HURDAT2 / Niño text; local grid cache
  outputs/                    Figures, scores, loadings and diagnostics
Task3/
  Predictive_risk_model.ipynb  Executed conditional risk model and validation
  Task3_Findings.md            Methods, limitations and submission paragraph
  prepare_task3_data.py        Current observations and event exposure audit
  model_task3.py               Poisson thinning, integration and backtesting
  test_task3.py                Numerical, provenance and data-contract checks
  config.json                 Recorded modeling choices
  data/                       Current inputs, exposure tables and source snapshots
  outputs/                    Probability, sensitivity, validation and figures
```

## Reproduce the existing results

From the repository root, create a Python environment and install the dependencies:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r Task2/requirements.txt
```

The annual feature tables and the HURDAT2 release used for the audit are versioned, so these analyses can run without downloading the grid cache:

```sh
python Task2/reduce_weather.py
python Task2/audit_task1.py
python Task3/prepare_task3_data.py
python Task3/model_task3.py
python Task3/test_task3.py
```

Open `Task2/Weather_drivers.ipynb` to follow the analysis step by step. To rebuild the annual weather inputs from NOAA, download the regional grid subsets first:

```sh
python Task2/build_weather_data.py
python Task2/reduce_weather.py
```

The original Task 1 notebook was written for Google Colab and includes Colab-specific download cells and cartopy/pymannkendall dependencies. The independent audit above reproduces its tabulated counts and original trend tests without those Colab cells.

## Data provenance

NOAA regional NetCDF downloads, installed dependencies, notebook checkpoints and local ZIP bundles are excluded from Git. The local copies remain on disk. The repository keeps the annual CSVs, figures, executed notebooks, source request manifest, and modest-sized source text snapshots needed to trace the analysis. The downloader can rebuild the omitted grid cache; NOAA may revise source products after the recorded snapshot.

- [NHC HURDAT2](https://www.nhc.noaa.gov/data/) — storm tracks and landfall flags.
- [NOAA OISST](https://www.ncei.noaa.gov/products/optimum-interpolation-sst) — daily sea surface temperature.
- [NCEP/NCAR Reanalysis](https://psl.noaa.gov/data/gridded/data.ncep.reanalysis.html) — background winds, humidity and pressure.
- [NOAA climate indices](https://psl.noaa.gov/data/climateindices/list/) — ENSO context; the downloaded Niño file records its own version and anomaly baseline.
- [CAPRA-HURRICANES](https://ecapra.org/topics/capra-hurricanes) — reference for synthetic-event hazard modeling; CAPRA has not been run in this project.

Data provided by NOAA PSL, Boulder, Colorado, USA. Exact request URLs and hashes are recorded in [source_manifest.json](Task2/data/source_manifest.json); the HURDAT2 release and hash are recorded in [task1_audit.json](Task2/outputs/task1_audit.json).

See [Task 2 documentation](Task2/README.md) for factor-transform interfaces, validation boundaries and next steps.

See [Task 3 documentation](Task3/README.md) for the conditional probability model, current-data gap, sensitivity analysis and reproduction instructions. The R1 availability correction is documented by [NOAA's data notices](https://psl.noaa.gov/data/notices/).
