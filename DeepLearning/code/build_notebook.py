"""Build and execute the review notebook using the recorded experiment outputs."""
from pathlib import Path
import nbformat as nbf
from nbclient import NotebookClient

ROOT=Path(__file__).resolve().parents[1]


def main():
    nb=nbf.v4.new_notebook()
    cells=[]
    def md(s): cells.append(nbf.v4.new_markdown_cell(s))
    def code(s): cells.append(nbf.v4.new_code_cell(s))
    md('# Hurricane Intensity Forecasting with Deep Learning\n\n'
       '**Kimberly Huang · STAT UN3108 · Fall 2026**\n\n'
       'Reimplementation of Xu et al. (2021), with a controlled PCA compression study. '
       'This notebook inspects the recorded runs; it does not silently retrain or tune models. '
       'To regenerate the experiment, run the acquisition, preparation, development, final-fit, and evaluation scripts in the README order.')
    code("from pathlib import Path\nimport json\nimport pandas as pd\nfrom IPython.display import display, Image\n"
         "ROOT = Path.cwd()\nif ROOT.name == 'code':\n    ROOT = ROOT.parent\n"
         "if not (ROOT / 'results/comparison.csv').exists():\n    raise FileNotFoundError('Run this notebook from the project root or code directory.')\n"
         "R = ROOT / 'results'\npd.set_option('display.precision', 3)\n"
         "models = ['persistence', 'ridge', 'paper_mlp', 'compact_raw', 'compact_pca3', 'compact_pca80']")
    md('## Research development\n\n'
       'The repository develops the forecasting question through historical event exploration, environmental representation, '
       'and probabilistic feasibility analysis. Sparse landfall labels constrain a rare-event learning task. '
       'Uneven retention in annual-weather PCA motivates testing compression against predictive error, '
       'while conditional-risk modeling highlights the need for observable outcomes and independent validation. '
       'This experiment evaluates those questions using storm-level SHIPS data. Annual factors and risk probabilities '
       'are not neural-network inputs or labels. See [the research path](../../RESEARCH_PATH.md).')
    md('## 1. Chosen result and scope\n\n'
       'The target is 24-hour maximum-wind change, in knots, for an existing cyclone. '
       'Xu et al. evaluate this experiment in Figure 2 and Table 5. The published 8.22 kt MAE and 11.07 kt RMSE '
       'apply to 828 matched operational-comparison cases. Our cohort includes all 1,348 unique archived 2019–2020 cases, '
       'including invest identifiers. These cohorts are not directly comparable.\n\n'
       '[Paper](https://doi.org/10.1175/WAF-D-20-0104.1) · [Dataset](https://doi.org/10.5281/zenodo.4784610)')
    md('## 2. Data and temporal separation\n\n'
       'Development training ends in 2016; operational 2017–2018 records select training epochs. '
       'Final refitting uses data through 2018. Independent evaluation uses 2019–2020. '
       'No preprocessing is fitted on the test set. The archived tables were already filled upstream; that limitation remains.')
    code("display(pd.read_csv(R / 'split_summary.csv'))\n"
         "audit = json.loads((R / 'data_audit.json').read_text())\n"
         "display(pd.DataFrame(audit['source_audits'])[['file','rows','missing_dtl_sentinel_count','provided_feature_nan_count']])\n"
         "print('Exact duplicate removed:', audit['exact_operational_duplicates_removed'])\n"
         "print('Split overlap checks:', audit['split_overlap_checks_passed'])")
    md('## 3. Networks and locked selection\n\n'
       'Paper-width architecture: **121 → 2048 sigmoid → 2048 ReLU → 1 linear output**. '
       'Compact variants use 128 units in both hidden layers. The loss is MAE. '
       'Raw, three-PC, and 80%-variance PCA variants use the same compact architecture, learning rate, and seeds. '
       'The original raw-feature compact ensemble is the designated main model. '
       'Batch size, framework, validation design, and training budget differ from the paper; see `protocol.md`.')
    code("lock = json.loads((R / 'selection_lock.json').read_text())\n"
         "selected = pd.DataFrame([{'model': v['model'], 'seed': v['seed'], 'epochs': v['selected_epochs'], 'validation_MAE_kt': v['validation']['mae_kt']} for v in lock['variants'].values()])\n"
         "display(selected)\nprint('Selected ridge alpha:', lock['ridge_alpha'])\n"
         "display(pd.read_csv(R / 'resource_summary.csv'))")
    md('## 4. Independent test results\n\n'
       'MAE is the primary metric. Confidence intervals resample whole archived storm-ID groups 5,000 times. '
       'They describe sampling uncertainty conditional on the fitted models and these two seasons; '
       'they are not prediction intervals or operational risk probabilities. Invest IDs can be reused or change when a system is named, so these groups are only an approximation to physical storms.')
    code("display(pd.read_csv(R / 'comparison.csv'))\ndisplay(Image(filename=str(R / 'figures/test_mae.png')))\n"
         "scores = pd.read_csv(R / 'test_metrics.csv')\n"
         "display(scores[scores.model.isin(models)][['period','model','rows','mae_kt','rmse_kt','bias_kt']])")
    md('## 5. Paired comparisons and seed variation\n\n'
       'Read differences together with their intervals. An interval spanning zero does not establish a clear difference. '
       'The paper-width model uses one seed; compact results are three-seed ensembles, so their parameter totals and seed-specific scores are reported separately.')
    code("display(pd.read_csv(R / 'paired_comparisons.csv'))\n"
         "display(scores[(scores.period.astype(str) == 'all') & scores.model.str.contains('_seed')][['model','mae_kt','rmse_kt']])\n"
         "display(Image(filename=str(R / 'figures/learning_and_size.png')))")
    md('## 6. Error analysis\n\n'
       'Rapid intensification is defined here as observed wind change of at least 30 kt in 24 hours. '
       'Thresholding a regression estimate is not a calibrated event-probability model. '
       'Case examples are chosen by a fixed, disclosed rule: median and highest storm MAE among non-invest Atlantic IDs (number below 80) with at least eight initializations.')
    code("display(pd.read_csv(R / 'rapid_intensification.csv'))\n"
         "display(Image(filename=str(R / 'figures/error_analysis.png')))\n"
         "print(json.loads((R / 'case_selection.json').read_text())['rule'])\n"
         "display(Image(filename=str(R / 'figures/case_studies.png')))")
    md('## 7. Interpretation\n\n'
       'The compact raw-feature ensemble improves on ridge in this held-out experiment. '
       'Its small MAE difference from the paper-width model is not clearly resolved by the paired interval. '
       'PCA compression increases error under the registered architecture and training budget: retaining predictor variance '
       'does not guarantee retaining the information needed for this target. Rapid-intensification recall remains limited.\n\n'
       'Next steps require a new protocol: match the original comparison cohort, reconcile invest and named-storm identities, '
       'test additional independent seasons, and compare target-aware compression. '
       'No 2026 Florida landfall probability or emergency spending threshold is inferred from this regression experiment.')
    md('## 8. Practical relevance: exploratory extension\n\n'
       'This extension was designed after reviewing the primary test results. It checks non-invest cohort robustness, '
       'initial-intensity regimes, and CPU inference latency. A separate frozen development ensemble supplies both '
       'validation and test predictions for a human-review prototype. Its threshold is selected on validation only, '
       'but the study requires fresh-season confirmation and is not an operational warning policy. '
       'The 80% validation recall target is illustrative, and validation was also used for early stopping. '
       'Read [Practical Value](../PRACTICAL_USE.md) for the full design and limitations.')
    code("P = R / 'practical'\n"
         "display(pd.read_csv(P / 'cohort_sensitivity.csv'))\n"
         "display(pd.read_csv(P / 'screening_metrics.csv'))\n"
         "display(pd.read_csv(P / 'screening_intervals.csv'))\n"
         "display(pd.read_csv(P / 'inference_latency.csv'))\n"
         "display(Image(filename=str(P / 'practical_evidence.png')))")
    md('## 9. Reproduction and demonstration\n\n'
       'From the `DeepLearning/` project directory, after installing `requirements.txt`:\n\n'
       '```bash\npython code/download_data.py\npython code/prepare_data.py\n'
       'python -m unittest discover -s code -p "test_*.py"\n'
       'python code/train_models.py develop\npython code/train_models.py final\n'
       'python code/evaluate.py\npython code/demo.py --check\npython code/demo.py\n```\n\n'
       'The demo runs fitted networks locally at `http://127.0.0.1:8766`. '
       'Choose an archived identifier and time, run the forecast, then compare the revealed observation. '
       'Source attribution and exact versions are recorded in the README, source manifest, and runtime record.')
    nb.cells=cells
    nb.metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
                 'language_info':{'name':'python','version':'3.13.7'}}
    executed=NotebookClient(nb,timeout=120,kernel_name='python3',resources={'metadata':{'path':str(ROOT)}}).execute()
    path=ROOT/'code/Forecasting_experiments.ipynb'; nbf.write(executed,path)
    print(f'Executed {sum(c.cell_type == "code" for c in executed.cells)} code cells: {path.name}')


if __name__ == '__main__':
    main()
