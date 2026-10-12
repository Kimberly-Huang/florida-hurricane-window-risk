# Task 2 — Weather Variable Reduction

**Availability correction — October 12, 2026:** NOAA R1 production stopped on March 17, 2026 ([NOAA notice](https://psl.noaa.gov/data/notices/)). The historical factor analysis below remains unchanged, but the nine September 2026 atmospheric predictors cannot be obtained from the same production stream. [Task 3](../Task3/Task3_Findings.md) explicitly treats them as missing and reports a conditional research baseline. Completion of this historical PCA does not establish availability of all current forecast inputs.

**Result: an exploratory three-driver representation is reproducible, but the strong claim that no key information is lost is not supported by this dataset.** Three components retain 67.33% of standardized predictor variance. Keep the original variables for later predictive validation.

## Forecast design and sample

The event remains at least one Category 4 or 5 hurricane landfall on Florida's coast during October 26–November 10, 2026, inclusive (16 days). This task does not estimate that probability.

The working issuance date is October 10, 2026. We therefore use **September of each corresponding year** as the antecedent environmental period, not observed weather during the future event window. All 44 years from 1982 through 2025 are included, including years without a storm. September 1981 exists in OISST; 1982 is a conservative common sample start selected before PCA, not a product availability boundary.

These are retrospective observations/reanalyses downloaded on October 10, 2026, not archived real-time vintages. Observation dates precede the target window, but historical release lags and revisions have not been validated. No 2026 feature vector is fitted or forecast issued here. Task 3 must check current data availability and latency; if issuance changes to October 25, retrain with a matching antecedent definition rather than silently swapping inputs.

## Weather variables and aggregation

| Family | Variables | Source and interpretation |
|---|---|---|
| Sea surface warmth | Gulf, Caribbean, Florida-adjacent SST, °C | NOAA high-resolution daily OISST, 0.25°; September mean |
| Background wind barrier | Three regional 200–850 hPa shear proxies, m/s | NCEP/NCAR Reanalysis 1 monthly u/v fields, 2.5° |
| Midlevel moisture | Three regional 600 hPa RH means, % | NCEP/NCAR Reanalysis 1 |
| Pressure/circulation | Three regional sea level pressure means, hPa | NCEP/NCAR Reanalysis 1; downloaded units are millibars, equivalent to hPa |
| ENSO | September Niño 3.4 anomaly, °C | NOAA PSL; downloaded text identifies **ERSST V6, 1981–2010 baseline** |

The version in the downloaded Niño file takes precedence over an older web description mentioning V5. Preserve the raw text and manifest rather than mixing anomaly baselines.

Environmental boxes: Gulf 20–30°N / 98–81°W; Caribbean 10–22°N / 88–60°W; Florida-adjacent 24–30°N / 84–78°W. These are analyst-defined environmental summaries, with some overlap, not political or landfall boundaries. Each regional mean uses cosine-latitude weights. SST excludes land fill values; atmospheric averages include land and ocean within each box. Florida is coarsely sampled in the 2.5° atmospheric data, a spatial-resolution limitation. Equal weighting of the 13 standardized variables gives four three-region families more representation than the single ENSO variable; this design choice should be tested later.

At each atmospheric grid cell the shear proxy is

\[
S=\sqrt{(\overline u_{200}-\overline u_{850})^2+(\overline v_{200}-\overline v_{850})^2},
\]

followed by the regional area mean. Bars denote September monthly-mean winds. This is **not** the average of daily or six-hourly shear magnitudes. SST describes surface warmth, not subsurface ocean heat content or potential intensity. Pressure and humidity are environmental fields, not HURDAT storm-center measurements.

## Method

1. Construct the 44 × 13 annual feature matrix. Require complete, finite observations; validate dates, levels, units and plausible ranges. No imputation was needed.
2. Standardize each variable using training means and standard deviations: \(Z_{yj}=(X_{yj}-\mu_j)/\sigma_j\).
3. Fit PCA to the correlation structure; compare 2 and 3 retained components. The response, year and storm counts never enter PCA.
4. Apply orthogonal varimax rotation to the three-component loading matrix for interpretation. Whiten component scores before rotation, so exported factors have unit population variance and are mutually uncorrelated in the fitting sample. Rotation preserves the retained subspace and total explained variance; it adds no information.
5. Save means, scales and a 13 × 3 weight matrix. New observations use `F = ((X - mean) / scale) @ weights`; do not refit on the forecast year. PCA weights and correlation loadings are different objects and are saved separately.

The full-record transformation is descriptive and may eventually fit the final model using all historical data. All model backtests must refit scaling and reduction inside each training fold.

## Measured compression

| Components retained | Total standardized variance retained |
|---|---:|
| 2 | 50.82% |
| 3 | 67.33% |
| 4, diagnostic only | 78.21% |
| 5, diagnostic only | 85.51% |

80% is an explicit diagnostic reference, not a universal statistical rule. A high variance fraction would still not prove preservation of predictive information. Three factors leave **32.67%** of standardized variance outside the representation.

## Interpreted drivers

Numbers below are correlations between each original variable and the rotated factor. Signs are presentation conventions, not estimated effects on hurricane risk.

| Driver | Physical label | Dominant loadings | Share of total variance after rotation |
|---|---|---|---:|
| F1 | **Regional Pressure and Circulation Background** | SLP Gulf +0.89, Caribbean +0.85, Florida +0.90; Caribbean shear +0.57, Florida shear −0.53 | 27.67% |
| F2 | **Surface Warmth–Caribbean Dryness Pattern** | SST Gulf +0.90, Caribbean +0.72, Florida +0.85; Caribbean RH −0.73 | 22.15% |
| F3 | **Midlevel Moisture–Shear Pattern** | RH Gulf +0.77, Florida +0.75; shear Caribbean +0.65, Gulf +0.58 | 17.51% |

F1 describes a shared pressure background plus regional contrasts in shear, not an actual predicted steering trajectory. F2 identifies warmer surface conditions coupled with drier Caribbean midlevels in this sample; it must not be treated as an unqualified heat-energy or favorability score. F3 combines moisture and shear, which can have opposing physical implications for storm development. The data do not justify a clean “Wind Barrier Factor” independent of moisture. These are empirical covariance patterns, not demonstrated independent causal mechanisms.

## Information loss and robustness

- Per-variable variance retained: SST 80.2–87.1%; SLP 76.7–85.8%; RH 60.2–65.1%; regional shear 36.3–78.8%; Niño 3.4 **21.0%**. Gulf shear and ENSO are poorly represented; discarding their residual information is not justified merely to satisfy a three-column format.
- Expanding temporal splits train through 2001, 2009 and 2017 and test the next eight years. Three-factor reconstruction reduces standardized squared error relative to the training-mean baseline by **61.9%, 60.9%, and 66.2%**, respectively. These are weather reconstruction diagnostics, **not forecast accuracy or hurricane-risk calibration**.
- A 500-replicate circular moving-block bootstrap (five-year blocks) gives a 2.5–97.5 percentile range of **66.0–73.4%** for the three-PC retained fraction. This is a descriptive stability diagnostic, not a probability confidence interval; circular resampling and nonstationarity limit its interpretation.
- The largest angle between bootstrap and original three-dimensional loading subspaces has median **22.1°**, reaching **73.0°** at the 97.5 percentile. Factor identities can be unstable in a 44-year sample; physical labels are provisional.
- Removing linear time trends lowers three-PC retention to **62.0%**. Some original structure reflects long-term changes. Detrending is a diagnostic here, not the operational transformation.

## Decision for the next task

Use the three factors as a compact exploratory summary and retain all 13 source variables. **Task 2's empirical reduction and interpretation are complete; the “without losing key information” criterion remains unproven and has clear warning signs.** Before treating the factors as exclusive Task 3 inputs, compare a physically constrained three-driver representation or richer regularized model against this PCA representation using temporally separated predictive validation. Do not drop variables only to raise a reported variance percentage or name mixed factors as pure physical mechanisms.

There is a separate outcome issue: the Task1 Florida-box filter has zero target Cat 4–5 landfall records. Conventional supervised annual logistic regression cannot identify weather effects from that exact response alone. Event definitions and a wider or hierarchical training strategy must be settled first. CAPRA's synthetic-event hazard approach is a relevant conceptual reference, but it is not an off-the-shelf forecast probability for this particular 2026 window, and CAPRA has not been run here.

The 500 bootstrap draws above address **Task 2 stability only**. They do not fulfill Task 4's requirement for 5,000+ weather-and-risk simulations.

## Sources and reproducibility

Data provided by NOAA PSL, Boulder, Colorado, USA, from https://psl.noaa.gov. Raw regional NetCDF subsets, exact request URLs and SHA-256 hashes are preserved in `data/raw/` and `data/source_manifest.json`.

- [NOAA daily OISST product](https://www.ncei.noaa.gov/products/optimum-interpolation-sst)
- [NOAA PSL OISST access](https://psl.noaa.gov/data/gridded/data.noaa.oisst.v2.highres.html)
- [NCEP/NCAR Reanalysis 1 access](https://psl.noaa.gov/data/gridded/data.ncep.reanalysis.html)
- [NOAA climate indices](https://psl.noaa.gov/data/climateindices/list/)
- [Downloaded Niño 3.4 time series](https://psl.noaa.gov/data/correlation/nina34.anom.data)
- [scikit-learn PCA API](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html)
- [CAPRA-HURRICANES methodology overview](https://ecapra.org/topics/capra-hurricanes)
