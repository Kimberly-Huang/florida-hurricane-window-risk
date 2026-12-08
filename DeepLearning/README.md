# Hurricane Intensity Forecasting with Deep Learning

**Kimberly Huang · Columbia University · STAT UN3108: Applied Deep Learning and AI · Fall 2026**

The central experiment in a developing investigation of hurricane information and prediction: a reimplementation of Xu et al. (2021), extended with a controlled study of PCA input compression. The target is the change in maximum sustained wind, in knots, for an existing cyclone. This is a historical forecasting experiment, not a Florida landfall probability model.

**Start here:** [executed notebook](code/Forecasting_experiments.ipynb) · [two-page report](report/huang_hurricane_intensity_2page_report.pdf) · [research poster](poster/huang_hurricane_intensity_poster.pdf)

## Research context

Historical event exploration identifies sparse labels for a narrow landfall target. Annual-weather PCA reveals uneven information retention, and conditional-risk modeling exposes strong dependence on assumptions. These findings motivate the testable question here: can a compact MLP learn storm-level intensity change, and does input compression preserve its forecast skill? See the [research path](../RESEARCH_PATH.md). The SHIPS predictors and fitted transforms are specific to this experiment; annual factors and risk estimates are not transferred as neural inputs.

## Chosen result

Xu et al., *Deep Learning Experiments for Tropical Cyclone Intensity Forecasts*, [Weather and Forecasting, 2021](https://doi.org/10.1175/WAF-D-20-0104.1), use an MLP with SHIPS predictors. This project investigates their independent 2019–2020 experiment in Figure 2 and Table 5.

The paper reports **8.22 kt MAE / 11.07 kt RMSE on 828 matched operational-comparison cases**. Our evaluation uses **1,348 unique archived cases**. These cohorts differ; the paper's scores are reference values, not a direct head-to-head comparison. The original LOYO sweep and synthetic-track experiment are outside scope.

## Results

| Model | Inputs | Test MAE, kt | Test RMSE, kt |
|---|---:|---:|---:|
| Persistence | — | 10.54 | 16.44 |
| Ridge regression | 121 | 9.65 | 13.61 |
| Paper-width MLP, one seed | 121 | 7.94 | 10.79 |
| **Compact MLP, raw inputs** | **121** | **7.74** | **10.87** |
| Compact MLP, three PCs | 3 | 11.04 | 16.49 |
| Compact MLP, 80% variance PCA | 20 | 9.65 | 14.33 |

Compact results average three seeds. The main raw-feature ensemble improves on ridge by **1.92 kt MAE**, with a paired 95% interval of **1.34–2.54 kt** for the reduction. Its 0.20 kt advantage over paper width is not clearly resolved by the paired interval. PCA compression increases error under the registered architecture and training budget.

![Independent test errors](results/figures/test_mae.png)

Intervals use 5,000 resamples of 73 archived storm-ID groups. They condition on fitted models and two test seasons; invest IDs can be reused for different disturbances or change when a storm is named, so groups do not exactly represent independent physical storms. Main-model rapid-intensification recall is only **12 of 53 cases (22.6%)**. See [paired comparisons](results/paired_comparisons.csv), [year and seed metrics](results/test_metrics.csv), and [error analysis](results/figures/error_analysis.png).

## Reimplementation and extension

The paper-width network is `121 → 2048 sigmoid → 2048 ReLU → 1 linear output`, trained with Adam and MAE loss. Compact networks use 128 units per hidden layer. Raw, three-PC, and 80%-variance PCA variants share the compact architecture, learning rate, and seeds. Each raw compact member has **32,257 parameters**, versus **4,448,257** at paper width; its ensemble totals **96,771** parameters.

Development training ends in 2016; operational 2017–2018 cases select ridge alpha and epochs. Final models refit through 2018 before independent 2019–2020 evaluation. Imputation, scaling, and PCA are fitted only on the respective training split. The author tables were already filled upstream, which this pipeline cannot reverse.

PyTorch replaces Keras. Batch size 256, a maximum 80-epoch development budget, and fixed temporal validation are documented adaptations. One duplicate is removed and two invalid distance values are imputed. Source features and code are pinned. See the [pre-fitting protocol](protocol.md) and [selection lock](results/selection_lock.json).

## Repository contents

| Path | Purpose |
|---|---|
| `code/` | Data preparation, training, evaluation, tests, notebook, and demo |
| `config/` | Registered settings and the 121 source features |
| `data/` | Download instructions and verified source manifest |
| `results/` | Predictions, tables, figures, training records, and audits |
| `poster/` | 36 × 24-inch PDF and ten-minute presentation guide |
| `report/` | Two-page PDF summary |
| `references/` | Pinned upstream code, license, and dataset metadata |

## Reproduce from source

Python **3.13** and `curl` are required. Run these commands inside `DeepLearning/`:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python code/download_data.py
python code/prepare_data.py
python -m unittest discover -s code -p 'test_*.py'
python code/train_models.py develop
python code/train_models.py final
python code/evaluate.py
python code/demo.py --check
```

Downloads total approximately **309 MB**. The recorded run used four CPU training threads and no GPU. Neural-network fitting across development and refitting took approximately 16 minutes; allow additional time for downloads and setup. Versions are pinned in [requirements.txt](requirements.txt) and recorded in [runtime.json](results/runtime.json). Hardware/library differences can change numerical results and timing.

Completed runs resume only when configuration and processed-data hashes match. Use a separate checkout for a changed experiment; do not overwrite this evaluation and present it as untouched test evidence. Expected outputs include six model comparisons, seed/year metrics, per-case predictions, uncertainty intervals, and four figure sets.

The notebook reads committed results and can be reviewed without retraining. Regenerate it with `python code/build_notebook.py`. Regenerate the course PDFs with:

```bash
python -m pip install -r requirements-deliverables.txt
python code/build_deliverables.py
```

## Browser demonstration

**Hurricane Wind Lab** makes the experiment accessible without Python. The browser evaluates the saved compact ensemble, then reveals the archived outcome. Visitors can change wind units, compare average errors, inspect a difficult storm, and compare two human-review rules. All 1,348 browser forecasts agree with saved Python predictions within 0.0002 knots; see the [parity audit](results/web_inference_parity.json). [Web source, setup and presentation route](site/README.md).

The screening panel reports a distinct development-model experiment; it does not turn the replay model into an operational alert system.

## Local Python demo

After training, run `python code/demo.py` and open **http://127.0.0.1:8766**. Select an archived storm and time, then run a forecast. The server performs actual network forward passes before returning the observed outcome for comparison. It binds locally; use `--port 8767` if needed.

For inference without retraining, download the verified processed arrays and final weights from the release:

```bash
python code/fetch_demo_bundle.py
python code/demo.py --check
python code/demo.py
```

This historical demo provides no live-weather forecast, calibrated landfall probability, or emergency-management action threshold.

## Practical value and further exploration

The [practical-use study](PRACTICAL_USE.md) tests non-invest cohort robustness, initial-intensity regimes, validation-selected RI review rules, and measured CPU inference cost. On 876 non-invest cases, the main model achieves 8.70 kt MAE versus ridge at 10.60 kt. A separate development-model screening prototype identifies 42 of 52 RI cases while reviewing 242 cases, including 200 without RI. This quantifies the tradeoff between misses and workload; it is an exploratory result, not an operational action threshold.

Run `python code/practical_analysis.py` after developing the models. Its outputs are in `results/practical/`. The primary experiment remains unchanged, and fresh-season confirmation is required.

## Conclusion

A compact MLP learns useful intensity-change relationships on the held-out archive with far fewer parameters than the paper-width network. PCA retains predictor variance but loses forecast accuracy in this experiment. Average error and rare-event performance must be assessed separately. Future work should match the original cohort, reconcile storm identities, and test additional independent seasons under a new protocol.

## References and acknowledgements

- W. Xu, K. Balaguru, A. August, N. Lalo, N. Hodas, M. DeMaria, and D. Judi (2021). *Deep Learning Experiments for Tropical Cyclone Intensity Forecasts*. Weather and Forecasting, 36, 1453–1470. [DOI](https://doi.org/10.1175/WAF-D-20-0104.1).
- Xu et al. (2021), supporting dataset, version 1. [Zenodo DOI](https://doi.org/10.5281/zenodo.4784610), **CC BY 4.0**. Derived arrays and prediction tables retain this attribution.
- [Author code](https://github.com/DOE-ICoM/tropicalcyclone_MLP), pinned at `73800596fc824c6d3f150fc41af0bdb7b9c3a7dc`, **BSD-2-Clause**. Notice retained in `references/upstream_LICENSE`.
- Software: [PyTorch](https://pytorch.org/docs/), [scikit-learn](https://scikit-learn.org/stable/), [NumPy](https://numpy.org/), [pandas](https://pandas.pydata.org/), [SciPy](https://scipy.org/), [Matplotlib](https://matplotlib.org/), [Jupyter](https://jupyter.org/), [Python](https://www.python.org/), [ReportLab](https://www.reportlab.com/), and [pypdf](https://pypdf.readthedocs.io/). Versions are pinned in the requirement files.

Prepared as an individual Applied Deep Learning and AI course project. The investigation develops through storm-history exploration, annual environmental representation, and probabilistic feasibility analysis documented in this repository. Its central contribution is the storm-level reimplementation, compression experiment, independent evaluation, and reproducible demonstration. OpenAI Codex assisted with implementation, experiment execution, and documentation. New code is MIT licensed; upstream code and data retain their own licenses.
