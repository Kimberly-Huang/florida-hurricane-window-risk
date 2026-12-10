# Hurricane Wind Lab

**Kimberly Huang · Columbia University · STAT UN3108 Applied Deep Learning and AI · Fall 2026**

Can a small neural network predict how a storm's strongest sustained winds will change over the next 24 hours? This project reimplements the MLP in **Xu et al. (2021)**, tests a much smaller network, and studies whether PCA compression preserves forecast accuracy.

**[Presentation](presentation/) · [Two-page report](report/huang_hurricane_intensity_2page_report.pdf) · [Poster](poster/huang_hurricane_intensity_poster.pdf) · [Executed notebook](code/Forecasting_experiments.ipynb)**

## Demo

**[Open the live demo](https://hurricane-wind-lab.vercel.app)**

The browser runs the actual trained compact ensemble on archived 2019–2020 inputs. Three built-in cases illustrate moderate strengthening, rapid strengthening that the model misses, and weakening. Run a forecast, reveal the historical outcome, and compare the error. No live-weather feed or operational alerts are provided.

```bash
cd site
npm run dev
```

Open **http://127.0.0.1:8767**. Node 20+ is the only demo requirement. No npm installation, Python, GPU or internet connection is needed after cloning. [Demo and Vercel instructions](site/README.md).

## Chosen paper and result

Xu et al., *Deep Learning Experiments for Tropical Cyclone Intensity Forecasts*, [Weather and Forecasting (2021)](https://doi.org/10.1175/WAF-D-20-0104.1). The paper learns intensity change from SHIPS predictors. We investigate **Figure 2 and Table 5**, the independent 2019–2020 evaluation.

The published MLP has **8.22 kt MAE on 828 matched cases**. Our archive contains **1,348 unique cases**, so these scores are not a direct head-to-head comparison. Architecture is reimplemented, with documented changes to framework, training budget and validation. [Protocol](protocol.md).

## Method

- **Target:** 24-hour change in maximum sustained wind, in knots. One row is one forecast initialization.
- **Inputs:** 121 storm, atmospheric and ocean predictors from the authors' released SHIPS-derived tables.
- **Compact MLP:** 121 inputs, two hidden layers of 128 units (sigmoid, ReLU), one linear output. Three trained members are averaged.
- **Training:** Adam, MAE loss, batch size 256, learning rate 0.001, at most 80 epochs, validation-based early stopping. Paper-width model uses 2,048 units and learning rate 0.0001.
- **Time separation:** 56,562 development cases through 2016, 793 validation cases in 2017–2018, then a 58,995-case final refit through 2018. Test: 1,348 cases in 2019–2020. Imputation, scaling and PCA use training data only.

The recorded CPU run used four threads and no GPU. All **20 neural fits took 15.97 minutes** in total. The raw compact ensemble took **26.54 seconds** across development and final fitting, of which **9.07 seconds** was final fitting. These timings exclude data preparation and evaluation. [Training records](results/training_summary.json).

## Results

| Model | Test MAE (knots) |
|---|---:|
| Assume no wind change | 10.54 |
| Ridge regression | 9.65 |
| Paper-width MLP | 7.94 |
| **Compact MLP, all 121 inputs** | **7.74** |
| Compact MLP, 3 PCA components | 11.04 |
| Compact MLP, 20 PCA components (80% variance) | 9.65 |

MAE is the average size of the prediction error. **7.74 knots is about 8.9 mph.** The compact ensemble improves on ridge by 1.92 knots, with a paired 95% interval for the reduction of 1.34–2.54 knots. Its small difference from the paper-width model is not statistically resolved. Compact models average three seeds; paper width uses one.

![Test errors](results/figures/test_mae.png)

**Main lesson:** a small network can retain useful forecast skill, while unsupervised input compression can lose information needed for prediction. Good average error does not imply reliable detection of rare extreme changes. The main model identifies only 12 of 53 rapid-intensification cases at a 30-knot prediction threshold.

An [exploratory human-review study](PRACTICAL_USE.md) uses a separate development model: a lower, validation-selected trigger identifies 42 of 52 RI cases among 876 non-invest cases, but sends 242 cases for review. This quantifies workload, not an operational warning policy.

## Repository contents

| Folder | Contents |
|---|---|
| `code/`, `config/` | Acquisition, preprocessing, models, evaluation, tests and notebook |
| `data/`, `references/` | Download instructions, verified source records and attribution |
| `results/` | Predictions, metrics, learning curves, uncertainty and runtime records |
| `presentation/`, `poster/`, `report/` | Course presentation, speaking guide, poster and report |
| `site/` | Browser inference, built-in examples and Vercel configuration |

## Reproduce the experiment

Python **3.13**, `curl`, and approximately **309 MB** of source downloads are needed. From the repository root:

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
python code/practical_analysis.py
```

Fitting took about 16 minutes on the recorded machine. Exact versions are pinned. Reproduction on different hardware may change timing and floating-point results. The [model release](https://github.com/Kimberly-Huang/florida-hurricane-window-risk/releases/tag/dl-v1.0.0) supports Python inference without retraining: run `python code/fetch_demo_bundle.py` and `python code/demo.py --check`. The public browser demo already includes the smaller final weights and archived inputs.

## Limits and next steps

Only two test seasons are evaluated. Released source tables were already filled upstream, and archive storm IDs only approximately identify independent storms. Reported bootstrap intervals describe average-error uncertainty, not individual forecast ranges. Next steps are fresh-season testing, matched operational baselines, and measured reviewer workload. This regression model does not estimate landfall probability or determine evacuation or funding decisions.

## References and acknowledgements

- Xu et al. (2021), [paper](https://doi.org/10.1175/WAF-D-20-0104.1) and [dataset](https://doi.org/10.5281/zenodo.4784610), CC BY 4.0.
- [Author code](https://github.com/DOE-ICoM/tropicalcyclone_MLP), commit `73800596fc824c6d3f150fc41af0bdb7b9c3a7dc`, BSD-2-Clause. Notices retained in `references/`.
- Python, PyTorch, scikit-learn, NumPy, pandas, SciPy, Matplotlib and Jupyter. Versions appear in `requirements.txt` and `results/runtime.json`.

Individual Applied Deep Learning and AI course project. OpenAI Codex assisted with implementation, execution and documentation. New code is [MIT licensed](LICENSE). Upstream code and data retain their own licenses.
