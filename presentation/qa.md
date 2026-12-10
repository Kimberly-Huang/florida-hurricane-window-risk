# Technical questions and concise answers

## What exactly does the model predict?

The 24-hour change in maximum sustained wind, in knots. Add that change to the initial wind to obtain the next-day forecast. It is a regression model for an existing storm, not a landfall probability model.

## How many layers and neurons?

Each compact MLP has **two hidden layers with 128 units each**, followed by one linear output: **three trainable dense layers**. Its first hidden activation is sigmoid and its second is ReLU. The input has 121 features. Each member has 32,257 parameters. Three independent members are averaged, for 96,771 parameters in total. The ensemble does not add network depth.

## How long did training take?

Recorded on an arm64 CPU using four threads, without a GPU:

| Scope | Sum of recorded fitting times |
|---|---:|
| Three raw compact members, final refitting only | 9.07 seconds |
| Same members, development plus final fitting | 26.54 seconds |
| Complete neural experiment, all 20 fitting runs | 958.47 seconds (15.97 minutes) |

These are sums of logged fitting durations, not end-to-end project elapsed time. Data acquisition, preparation and evaluation are excluded. The wide paper-style model dominates total time. Timings are specific to the recorded hardware and software.

## How many epochs? What optimizer and loss?

Adam, mean absolute error (MAE) loss, batch size 256. Compact learning rate is 0.001; paper-width learning rate is 0.0001. Development permits at most 80 epochs, with validation-based early stopping (patience 10; improvement threshold 0.05 kt). Final raw compact members use the selected **22, 13 and 19 epochs** for seeds 7, 23 and 42. Eighty is the budget, not the observed epoch count.

## Why use an MLP rather than a CNN, LSTM or Transformer?

The chosen paper predicts from fixed-length tabular SHIPS predictors, rather than images or an explicit time sequence. An MLP is a faithful, tractable starting point for a controlled replication and size/compression experiment. This project does not establish that other architectures would be worse. A two-hidden-layer MLP is a multilayer neural network; it should not be described as a very deep architecture.

## Why MAE? How is overfitting controlled?

MAE matches the main error measure and is less dominated by large residuals than squared error. Chronological validation, early stopping and a compact architecture constrain fitting. There is no dropout layer in the reported compact model. Averaging seeds can stabilize predictions but does not prove that overfitting has been eliminated. RMSE and extreme-case analysis reveal weaknesses hidden by average MAE.

## How is data leakage addressed?

Development ends in 2016; operational 2017–2018 cases choose settings. Selected models are then refitted through 2018 and evaluated on operational 2019–2020 inputs. Imputation, scaling and PCA fit only on the appropriate training partition. There is no random row split. Forecast-valued predictors refer to information available at issue time, not observed future wind. The released tables were already filled upstream, which limits our audit of their original preprocessing.

## Why are final training rows not development plus validation rows?

Final fitting uses the full source archive through 2018, including additional reanalysis records. Validation uses operational inputs only. Thus 56,562 development rows plus 793 operational validation rows need not equal the 58,995 final fitting rows.

## What is the main result? Did it beat the paper?

On the same 1,348 test cases, the compact ensemble has **7.74 kt MAE**, versus **9.65 kt for ridge** and **7.94 kt for the paper-width reimplementation**. The compact–ridge difference is supported by a paired bootstrap interval. The compact–paper-width accuracy difference is not clearly resolved; the comparison also uses three compact seeds versus one paper-width seed. The original paper's 8.22 kt uses a different 828-case matched cohort, so we cannot claim to beat the published result or official NHC forecasts.

## Why did PCA perform worse?

PCA preserves input variance without using the target. Three components retained 39.1% of variance but produced 11.04 kt MAE; 20 components retained 80.6% and produced 9.65 kt. Some low-variance information may matter for forecasting, and compressed representations may need different optimization. This is a result under the tested architecture and budget, not proof that PCA always fails.

## Why show a bad prediction?

The main model identified only 12 of 53 rapid-intensification cases using a predicted-change trigger of 30 kt. Delta illustrates that weakness. Showing only successful selected examples would conceal a practically important limitation. MAE confidence intervals describe aggregate error, not a guaranteed interval for a particular storm.

## What is the practical contribution?

The project makes a small trained forecast model reproducible and inspectable, and quantifies how average accuracy, extreme misses and analyst workload differ. A separate exploratory screening model identifies 42 of 52 RI cases but requires 242 reviews among 876 non-invest cases. It uses frozen development weights, so its counts must not be mixed with the main model's 12 of 53. This screening extension was designed after test inspection and requires fresh-season confirmation.

## Can it support evacuation or emergency spending now?

No. Those decisions need location-specific hazards, calibrated uncertainty, lead time, exposure, decision costs and official guidance. The present work is a historical intensity experiment and educational research demo. Next steps are additional seasons, a matched operational baseline, reconciled storm identities and measured reviewer workload.

## Is the demo a recording or a lookup table?

The browser executes the frozen three-member neural network on archived 121-feature vectors. All 1,348 browser forecasts agree with saved Python forecasts within 0.0002 kt. Observations are loaded separately on reveal. It uses historical weather, not a live weather feed. The selected examples are illustrative.

## What was original, and what assistance was used?

The paper supplies the scientific starting point, source data and reference architecture. The course work reimplements the models, compares compact and PCA variants, evaluates uncertainty and failure cases, and adds the exploratory workload study and browser deployment. OpenAI Codex assisted with implementation, execution and documentation. Upstream licenses and attribution are preserved.

Sources: [experiment protocol](../protocol.md), [runtime records](../results/training_summary.json), [results](../results/README.md), [practical study](../PRACTICAL_USE.md), and [browser parity record](../results/web_inference_parity.json).
