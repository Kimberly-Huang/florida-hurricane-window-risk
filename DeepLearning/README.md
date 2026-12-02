# Hurricane Intensity Forecasting with Deep Learning

Reimplementation of the 24-hour tropical-cyclone intensity-change model in Xu et al. (2021), with a controlled study of PCA input compression. Prepared for STAT UN3108: Applied Deep Learning and AI, Fall 2026.

**Target:** maximum sustained wind change in knots over the next 24 hours for an existing tropical cyclone. This is a retrospective intensity-forecasting experiment, not a Florida landfall probability forecast.

## Chosen result

Xu et al., *Deep Learning Experiments for Tropical Cyclone Intensity Forecasts*, Weather and Forecasting, DOI [10.1175/WAF-D-20-0104.1](https://doi.org/10.1175/WAF-D-20-0104.1). Figure 2 and Table 5 evaluate 24-hour intensity predictions, including independent Atlantic tests in 2019–2020. The published MLP MAE of 8.22 kt and RMSE of 11.07 kt refer to a homogeneous 828-case operational-model comparison subset, not necessarily all available test rows.

## Experiment

See [config/experiment.json](config/experiment.json) for the specification recorded before model fitting and [protocol.md](protocol.md) for evaluation and reproduction boundaries. The author feature list, architecture, and source-data provenance are retained. Framework, validation, and compute-budget changes are documented.

| Directory | Contents |
|---|---|
| `code/` | Data acquisition, preparation, model fitting, evaluation, and checks |
| `config/` | Frozen model and evaluation settings |
| `data/` | Download instructions and source manifest; raw tables are excluded from Git |
| `results/` | Data audits, training histories, predictions, metrics, and figures |
| `references/` | Attributed upstream source snapshots and license |
| `poster/` | Course presentation material |
| `report/` | Course summary report |

## Reproduce

From this directory, using Python 3.13 and `curl`:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python code/download_data.py
python code/prepare_data.py
python code/test_pipeline.py
python code/train_models.py develop
python code/train_models.py final
```

The download is approximately 309 MB. Training uses four CPU threads; a GPU is not required. Development choices are written to `results/selection_lock.json` before final fitting. Checkpoints and processed arrays are regenerated locally and excluded from Git. Completed training runs resume only when the configuration and processed-data hashes match.

## Status

Data preparation and split checks are complete. Model development is in progress; independent test performance has not yet been evaluated.

## Prior work and contributions

The parent repository contains an earlier hurricane-window risk project. Its regional context and PCA implementation motivated this extension. Its 44 annual September records and rare-event probability are not used as training cases or labels here. This coursework adds storm-level data preparation, neural-network reimplementation, compression experiments, and independent-year evaluation. Contributions will be recorded in ordinary Git commits under the actual contributor identities.

## Sources and licensing

- [Author repository](https://github.com/DOE-ICoM/tropicalcyclone_MLP), pinned at `73800596fc824c6d3f150fc41af0bdb7b9c3a7dc`.
- [Supporting dataset](https://doi.org/10.5281/zenodo.4784610), version 1.
- The new implementation is MIT licensed. Upstream source snapshots retain their BSD-2-Clause notice in `references/upstream_LICENSE`. Dataset reuse follows its own published terms.

This course directory is currently versioned in the existing private project repository. The course requires a public final repository; publication and contributor details remain delivery tasks.
