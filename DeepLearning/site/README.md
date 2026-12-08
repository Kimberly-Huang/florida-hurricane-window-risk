# Hurricane Wind Lab

A public-facing historical replay of the project's **frozen final compact ensemble**. Visitors run real inference, reveal archived outcomes, compare aggregate errors, and examine the separate human-review study in plain English. It does not ingest live weather or issue warnings.

## Run locally

Node 20 or later is sufficient. No npm packages, API keys or Python server are needed:

```bash
cd DeepLearning/site
npm test
npm run build
npm run dev
```

Open http://127.0.0.1:8767. The static production output is `dist/`.

## Model and data

- `public/inference.js` applies training-set mean imputation, scaling, two dense hidden layers (sigmoid, ReLU), and a linear output. It averages the three final compact networks and also computes ridge predictions for comparison.
- `public/assets/weights.bin` stores 96,771 float32 parameters; `inputs.bin` stores 1,348 × 121 original inputs as float64. Arrays are little-endian and row-major.
- `model.json` holds layer offsets, preprocessing parameters, feature names and checkpoint hashes. `manifest.json` supplies exported-file hashes, source prediction hash and attribution.
- All interactive assets are integrity-checked before use. Observations are fetched when the visitor reveals an outcome and never enter model inference. Client-side assets are public; hiding the outcome is an educational interaction, not access control or a blinded study.
- The default archive excludes invest-numbered IDs (876 cases). Visitors can include all 1,348 cases. Aggregate headline scores always use all 1,348; the separately labeled screening study uses 876 non-invest cases and a distinct frozen development model.
- Storm names come from the repository's NOAA HURDAT2 snapshot, matched by archive ID. Examples use the previously documented median- and maximum-storm-error selection. Specific timestamps are illustrative, chosen after evaluation; they are not a new statistical sample.

The shipped browser forward pass is tested against all 1,348 saved Python forecasts with a tolerance of **0.0002 knots**. Tests cover missing-value imputation, export integrity, metadata ordering, cohort filters and screening counts. The generated parity record is `../results/web_inference_parity.json`.

## Regenerate assets

After reproducing the main experiment and practical study, from the repository root:

```bash
DeepLearning/.venv/bin/python DeepLearning/code/export_web_demo.py
cd DeepLearning/site
npm test
npm run build
```

The exporter does not train models or modify primary predictions. Development checkpoints are unnecessary for this export because the screening panel reads the previously evaluated aggregate results. The `tests/expected.json` fixture is excluded from deployment. Browser assets total about 2 MB before transfer compression; no external CDN or tracking scripts are required.

## Deploy to Vercel

Deploy **this directory**, not the repository root. `vercel.json` selects a static build and declares security headers. `.vercelignore` excludes test fixtures and local account metadata.

```bash
vercel link
vercel deploy --prod
```

For a Git-connected Vercel project, set Root Directory to `DeepLearning/site`, Framework Preset to Other, Build Command to `npm run build`, and Output Directory to `dist`. Model or data changes should be re-exported and pass parity tests before deployment. Hosting metadata and credentials must stay untracked.

## Presentation route (about three minutes)

1. Explain the question: the next day's strongest sustained wind, not the storm's destination.
2. Run Marco, then reveal the outcome. Read the forecast error in mph; switch to knots to connect to the paper.
3. Run Delta to show a documented difficult storm. Do not present a selected case as typical accuracy.
4. Show aggregate error and the six-model comparison. Explain that three compressed summaries lost predictive information.
5. Toggle the review rules: 33 more RI cases identified requires 230 extra reviews. Explain that a review without RI can still be worthwhile for other hazards.
6. End with the evidence needed next: new seasons, matched official guidance and measured human workload.

## Attribution and scope

Dataset: Xu et al. (2021), https://doi.org/10.5281/zenodo.4784610, CC BY 4.0. Paper: https://doi.org/10.1175/WAF-D-20-0104.1. The project reimplements and adapts the published architecture; upstream BSD-2-Clause notices remain in `../references/`. New project code is MIT licensed under `../LICENSE`.

No calibrated probability, local impact prediction or funding threshold is produced by this site. The review rule is exploratory and uses a different model from the forecast replay. Primary research results stay unchanged.
