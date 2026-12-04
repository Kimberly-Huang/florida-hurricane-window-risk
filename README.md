# Hurricane Intensity Forecasting and Florida Window Risk

**Kimberly Huang · Columbia University · Fall 2026**

This repository contains the STAT UN3108 Applied Deep Learning and AI final project and the earlier hurricane-risk study that motivated it. Each study has its own data, models, and interpretation.

## Deep learning final project

The complete course project is in **[DeepLearning/](DeepLearning/README.md)**. It reimplements the storm-intensity MLP of Xu et al. (2021) and tests PCA input compression on independent 2019–2020 Atlantic records.

| Deliverable | Location |
|---|---|
| Project overview and reproduction instructions | [DeepLearning/README.md](DeepLearning/README.md) |
| Executed experiment notebook | [Forecasting_experiments.ipynb](DeepLearning/code/Forecasting_experiments.ipynb) |
| Code and frozen settings | [code/](DeepLearning/code/) · [config/](DeepLearning/config/) |
| Data acquisition and attribution | [data/](DeepLearning/data/) |
| Results, uncertainty, and error analysis | [results/](DeepLearning/results/) |
| 36 × 24-inch research poster | [Poster PDF](DeepLearning/poster/huang_hurricane_intensity_poster.pdf) |
| Two-page report | [Report PDF](DeepLearning/report/huang_hurricane_intensity_2page_report.pdf) |
| Code license | [MIT license](DeepLearning/LICENSE) |

The designated compact MLP achieves **7.74 kt MAE**, compared with **9.65 kt for ridge** and **7.94 kt for the paper-width MLP**, on 1,348 unique archived test cases. Three-PC compression increases MAE to 11.04 kt. The paper uses a different 828-case matched cohort, so this is not a direct claim of beating its published score.

For the course project, first enter its self-contained directory:

```bash
cd DeepLearning
```

Then follow its README for dependency installation, training, the executed notebook, or the local fitted-model demo. Source-download instructions and a verified inference bundle are provided. All course deliverables and their actual development history are maintained in this repository.

## Earlier hurricane-risk study

[Research overview and original reproduction instructions](RISK_STUDY.md) document the prior annual-weather PCA and conditional Florida landfall analysis. Its files remain in `Storm_history.ipynb`, `Task1/`, `Task2/`, and `Task3/`.

The studies have different targets: the final project predicts historical 24-hour wind change for existing storms; the earlier study investigates a narrow Florida landfall window. Its 44 annual weather records and conditional probability are not neural-network training labels. Neither study supplies an operationally validated emergency action threshold.

## Attribution

The deep learning project was prepared individually for STAT UN3108. OpenAI Codex assisted with implementation, experiment execution, and documentation. The project README credits the paper, source code, dataset, and software. New deep learning code is MIT licensed; upstream BSD code and CC BY 4.0 data retain their respective notices. The earlier study uses public NOAA products with provenance recorded in its source manifests.
