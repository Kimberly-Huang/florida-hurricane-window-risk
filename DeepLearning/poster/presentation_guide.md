# Ten-minute presentation guide

| Time | Content |
|---|---|
| 0:00–1:00 | Trace the question: sparse historical events, uneven weather-factor retention, and limits of conditional risk estimates. Introduce the resulting 24-hour intensity target and Xu et al. experiment. |
| 1:00–2:30 | Explain the 121 predictors, temporal splits, and operational test inputs. |
| 2:30–4:00 | Describe the network, MAE loss, validation selection, and controlled PCA variants. |
| 4:00–6:00 | Read test errors and paired intervals. Explain why 7.74 versus 7.94 kt is not a clear architecture advantage. |
| 6:00–7:00 | Explain the exploratory screening tradeoff: 42/52 RI cases identified, 242 reviews, 200 without RI. Distinguish its development model and non-invest cohort from the main experiment. |
| 7:00–8:30 | Run an archived forecast, reveal its observation, and include a high-error example. |
| 8:30–9:30 | Explain cohort mismatch, upstream filling, and storm-ID limitations; describe the next experiment. |
| 9:30–10:00 | State the conclusion and allow a short question. |

## Demo preparation

From `DeepLearning/`, run `python code/demo.py --check`, then `python code/demo.py`. Open `http://127.0.0.1:8766`. Keep the executed notebook and PDF available as offline evidence. The demo needs no network after dependencies and weights are installed.

The selected median-error case is `AL:AL142020:2020`; the highest-error case is `AL:AL262020:2020`, among non-invest Atlantic IDs with at least eight initializations. These are archive identifiers, not a count of independent named storms.

## Questions to prepare for

- **Why PCA?** To test whether unsupervised compression preserves target-relevant information; explained variance is not forecast skill.
- **Why no random row split?** Nearby initializations are related. Years and storm identifiers must not cross evaluation boundaries.
- **Did this beat the paper?** No direct claim is possible: 828 matched cases in the paper versus 1,348 archive cases here.
- **Why a compact network?** To test accuracy at far lower parameter count, while acknowledging three ensemble members versus one paper-width run.
- **Can it trigger emergency spending?** No. Historical intensity regression is not a calibrated landfall probability or decision-cost model.
- **What comes next?** Match the comparison cohort, reconcile storm aliases, and test more seasons or target-aware compression under a fresh protocol.
- **Why a 7.5 kt review threshold?** It is the largest candidate meeting an illustrative 80% empirical recall target on 2017–2018 validation. It is not the RI definition, a probability, or an agency-approved action rule. Test recall has a wide 63.0–93.1% bootstrap interval.
- **Does more detection mean a better warning system?** Not by itself: the prototype adds 230 reviews to identify 33 additional RI cases. Its value depends on missed-event consequences, review capacity, input availability, and fresh-season validation.


## Optional browser demonstration

Use Hurricane Wind Lab for a plain-language explanation. [The three-minute route](../site/README.md#presentation-route-about-three-minutes) covers an archived forecast, its observed error, a difficult storm and the review-workload tradeoff. Keep this within the ten-minute presentation budget; omit other detail if showing the full route. The app performs real inference on historical inputs and clearly separates the final forecast model from the exploratory screening model.
