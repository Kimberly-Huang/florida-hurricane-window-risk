# Hurricane Intensity Forecasting with Deep Learning

**Kimberly Huang · Columbia University · STAT UN3108: Applied Deep Learning and AI · Fall 2026**

How can environmental information support useful hurricane predictions, and what is lost when that information is compressed?

This repository develops that question through historical storm analysis, weather-factor exploration, probabilistic modeling, and a deep learning experiment. The central contribution is a reimplementation of Xu et al. (2021), extended with a controlled comparison of raw and PCA-compressed inputs for **24-hour tropical cyclone intensity forecasting**.

**[Executed experiment](DeepLearning/code/Forecasting_experiments.ipynb) · [Report](DeepLearning/report/huang_hurricane_intensity_2page_report.pdf) · [Poster](DeepLearning/poster/huang_hurricane_intensity_poster.pdf) · [Run the models and demo](DeepLearning/README.md)**

## A plain-language way into the research

The browser demonstration, **Hurricane Wind Lab**, lets visitors run the frozen model on real archived cases, reveal the next-day outcome, and explore the workload of reviewing more potential rapid-intensification cases. It introduces wind change and prediction error in everyday language, with mph/knots switching and links back to the full experiment. [Run the web demo locally](DeepLearning/site/README.md).

## Research development

| Stage | Question and evidence | Contribution to the deep learning investigation |
|---|---|---|
| [Historical storm exploration](Task1/README.md) | What events are observed in the regional calendar window? The audited Florida-box filter contains no Category 4–5 landfalls. | Establishes the difficulty of learning a narrowly defined rare-event target and the importance of precise labels. |
| [Environmental representation](Task2/README.md) | Can 13 September weather variables be represented by three factors? On 44 annual records, PCA retains 67.33% of variance, with uneven retention across variables. | Raises the question tested by the neural ablation: does compression preserve predictive information? |
| [Probabilistic feasibility](Task3/README.md) | What assumptions are needed to turn regional activity into a Florida landfall probability? Estimates depend on priors and missing-weather assumptions. | Makes sample size, forecast horizon, and validation limits explicit; motivates a target with observable storm-level outcomes. |
| [Deep learning and independent evaluation](DeepLearning/README.md) | Can an MLP learn 24-hour wind change, and how does PCA affect its skill? Test raw, three-PC, and 80%-variance inputs against baselines. | Provides the main experiment: 58,995 final training cases, 1,348 independent test cases, seed comparisons, uncertainty, and error analysis. |

These stages form a progression of research questions. The neural experiment uses the published SHIPS storm-level dataset and freshly fitted preprocessing. Annual factors and conditional landfall probabilities provide methodological context; they are not fed into the neural network. [Research development and evidence](RESEARCH_PATH.md) explains the connections and differences in scale.

## Main findings

| Model | Test MAE (kt) | Test RMSE (kt) |
|---|---:|---:|
| Persistence | 10.54 | 16.44 |
| Ridge regression | 9.65 | 13.61 |
| Paper-width MLP | 7.94 | 10.79 |
| **Compact MLP, raw inputs** | **7.74** | **10.87** |
| Compact MLP, three PCs | 11.04 | 16.49 |
| Compact MLP, 80%-variance PCA | 9.65 | 14.33 |

Compact results average three seeds; paper width uses one. The compact raw model improves on ridge by 1.92 kt MAE (paired 95% interval for the reduction: 1.34–2.54 kt). Its small advantage over paper width is not clearly resolved. PCA compression loses accuracy under the registered training setup: **preserving input variance does not guarantee preserving forecast skill**.

![Independent test comparison](DeepLearning/results/figures/test_mae.png)

Xu et al.'s Figure 2 and Table 5 motivate the reimplementation. Their published 8.22 kt MAE uses 828 matched cases; our 1,348-case archive cohort differs. This is not a direct claim of outperforming the paper. Rapid-intensification recall is only 22.6% for the main model, and uncertainty is conditional on two test seasons and approximate storm-ID groups.

## Practical relevance

The [supplemental study](DeepLearning/PRACTICAL_USE.md) asks where the model helps and what a human-review workflow would cost in additional cases to inspect. It checks non-invest cohort robustness, shows larger errors at high initial intensity, measures CPU latency, and evaluates a validation-selected rapid-intensification screening rule. The rule catches 42 of 52 RI cases but sends 242 cases for review, including 200 without RI. This is an exploratory tradeoff analysis requiring fresh-season confirmation, not a deployed warning policy.

## Explore and reproduce

| Location | Contents |
|---|---|
| `Storm_history.ipynb`, `Task1/` | Historical tracks, counts, trend exploration, and event definition |
| `Task2/` | Annual environmental data, PCA factors, and information-retention diagnostics |
| `Task3/` | Conditional-risk modeling, sensitivity, and temporal backtesting |
| `DeepLearning/code/`, `DeepLearning/config/` | Neural implementation, registered comparisons, tests, executed notebook, and demo |
| `DeepLearning/data/`, `DeepLearning/results/` | Source instructions, provenance, predictions, metrics, and figures |
| `DeepLearning/poster/`, `DeepLearning/report/` | Course presentation and two-page summary |

To reproduce the central experiment or run the fitted-model demo, enter `DeepLearning/` and follow its [setup instructions](DeepLearning/README.md). A verified model bundle is available in [Releases](https://github.com/Kimberly-Huang/florida-hurricane-window-risk/releases/tag/dl-v1.0.0). To inspect how the research question developed, follow the stages above; running those analyses is not a prerequisite for training the MLP.

## Attribution and scope

Developed as an individual deep learning project, building on the author's documented analyses in this repository. The [experiment documentation](DeepLearning/README.md#references-and-acknowledgements) credits Xu et al., the SHIPS archive, and software contributors. Exploration uses public NOAA products with recorded provenance. OpenAI Codex assisted with implementation, experiment execution, and documentation. New deep learning code is [MIT licensed](DeepLearning/LICENSE); upstream code and data retain their own notices.

The project investigates predictive methods and their limitations. Historical intensity estimates and exploratory risk probabilities do not establish an operational emergency-management action threshold.
