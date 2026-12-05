# Experimental Protocol

Recorded on December 1, 2026, before fitting or scoring any model in this project.

## Scientific question

Can an MLP predict 24-hour tropical-cyclone intensity change more accurately than persistence and ridge regression, and how does input compression affect accuracy and model size?

## Target and inputs

The target is `dvs24`, the change in maximum sustained wind over 24 hours, measured in knots. The 121 predictors are the exact `hand_features` list in the pinned author's `utils.py`. No labels, storm identifiers, future observed winds, or test outcomes enter the predictor matrix.

Operational `_t24` environmental variables are model forecasts available at initialization, not observed future weather. SHIPS reanalysis uses retrospective fields and best tracks; it is used only as training material. Independent evaluation uses the author's operational 2019–2020 files. Those files have already been filled by the authors; their upstream imputation is a limitation distinct from our fitted preprocessing.

## Split and selection

1. Development training: global reanalysis and Atlantic operational records with year <= 2016.
2. Development validation: Atlantic operational records in 2017–2018. All other observations from those years are excluded from development training, including reanalysis counterparts.
3. Lock architecture, preprocessing rules, ridge alpha, and per-run epoch counts using development validation only.
4. Refit each registered model using all available reanalysis and operational records through 2018, with the locked number of epochs and freshly fitted preprocessing.
5. Evaluate all registered final models on Atlantic operational records in 2019–2020. Do not tune against these scores. Report performance by year as well as pooled performance.

Storm-year identifiers and initialization times are checked for overlap. Identical duplicate rows within a source are removed and counted; conflicting duplicates must be resolved explicitly. Reanalysis and operational versions of the same historical case may coexist within training, as in the paper, but never cross a development train/validation boundary.

## Preprocessing

Feature availability, sentinel codes, missing labels, basin conventions, identifiers, dates, and sample counts are audited before training. Feature means, imputation values, scaling parameters, and PCA are fitted only on the respective training set. The exported pre-scaled author table is not used. Model inputs remain continuous; labels are not standardized.

## Registered comparisons

- Persistence: predict zero wind change.
- Ridge regression: alpha chosen from 1, 10, 100 using validation MAE.
- Paper-width MLP: 2048 sigmoid units, 2048 ReLU units, one linear output; Adam with learning rate 0.0001 and MAE loss. One fixed seed is budgeted for this architecture.
- Compact MLP: 128 sigmoid units, 128 ReLU units, one linear output; Adam with learning rate 0.001 and MAE loss, three fixed seeds.
- The same compact MLP with either three PCs or enough PCs to retain 80% of training variance. PCA is unrotated because rotations do not change the represented subspace; this is not the old annual weather transformation.

Batch size 256 and a maximum 80-epoch development budget are compute adaptations. Early stopping uses validation MAE, improvement threshold 0.05 kt, patience 10 epochs, and restoration of the best evaluated weights. Final refits use each run's selected epoch count. Initialization uses Xavier uniform weights and zero biases; library and device differences preclude claiming bit-for-bit Keras reproduction.

## Evaluation

Primary metric: MAE in knots. Additional metrics: RMSE, signed mean error, R-squared for wind change, and rapid-intensification subset errors (observed change >=30 kt). Per-seed scores and ensemble-mean predictions are separate results. The 3-seed raw-feature compact MLP is the designated main model; it is not chosen based on test performance.

Use paired storm-level bootstrap resampling for differences in test MAE, with the same sampled storms for every model. Repeated rows of one storm are not treated as independent observations. Report the clustering convention and the number of distinct storms.

The paper's Table 5 uses a matched operational-model subset. Without reproducing that filter, its numbers are reference values rather than a head-to-head benchmark. Reproduce the scientific experiment with explicit protocol differences; do not claim exact reproduction of all paper results or superiority to NHC forecasts.

## Publication and integrity

Preserve source checksums, split manifests, fitted preprocessing, model checkpoints, training curves, prediction rows, runtime versions, and the configuration hash. Keep raw data and environments out of Git. Presentation and report must distinguish actual results from proposed extensions and prior coursework.

## Pre-training data audit

The supplied tables already contain filled feature values; the archive does not expose all upstream filling operations. Our preprocessing is fitted within the designated training split, but this cannot reverse upstream preparation. The 2020 file contains one exact copy of a July 2019 case also present in the 2019 file; it is counted once using its actual timestamp. Two 2020 `DTL_t24` values of -999 are invalid distance sentinels, converted to missing and filled from training means. The final test cohort has 1,348 unique initialization cases across 73 archived storm-identifier groups; it includes invest-numbered identifiers. This differs from the paper's 828-case homogeneous comparison.

Post-evaluation figure audit: invest identifiers can be reused within a season. Case-study plots therefore use non-invest Atlantic IDs (storm number below 80) with at least eight cases, selecting median and maximum main-model group MAE. This descriptive correction does not change the frozen model selection, primary test cohort, predictions, or bootstrap groups. Plot lines break at missing six-hour initializations.

## Exploratory extension recorded December 4, 2026

The practical-use study in `config/practical_extension.json` was designed after primary test inspection. It adds cohort and initial-intensity diagnostics, a validation-selected review rule using a separate frozen development ensemble, and CPU latency measurements. These results are exploratory, do not modify the primary forecast file, and need confirmation on fresh seasons. See `PRACTICAL_USE.md`; the initial pre-fitting protocol above is not retroactively expanded to claim these analyses were pre-registered.
