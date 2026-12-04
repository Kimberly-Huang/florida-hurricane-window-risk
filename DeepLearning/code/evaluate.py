"""Evaluate frozen forecasts with paired cluster bootstrap and error analysis."""
from pathlib import Path
import json
import os
os.environ.setdefault('MPLCONFIGDIR', str(Path(__file__).resolve().parents[1]/'.cache/matplotlib'))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from train_models import CFG, RESULTS, metrics

MODELS = ['persistence', 'ridge', 'paper_mlp', 'compact_raw', 'compact_pca3', 'compact_pca80']
LABELS = dict(persistence='Persistence', ridge='Ridge', paper_mlp='Paper-width MLP',
              compact_raw='Compact MLP (raw)', compact_pca3='Compact MLP (3 PCs)',
              compact_pca80='Compact MLP (80% PCA)')
COLORS = ['#8293a5', '#536e89', '#8b7fb5', '#087f8c', '#d28e42', '#3477b1']
FIGURES = RESULTS / 'figures'


def bootstrap_mae(frame, columns, repetitions=5000, seed=20261201):
    """Case-weighted MAE after resampling whole archived storm-ID groups."""
    group_index, groups = pd.factorize(frame.storm_id, sort=True)
    counts = np.bincount(group_index)
    sums = np.column_stack([np.bincount(group_index, weights=np.abs(frame[c]-frame.dvs24))
                            for c in columns])
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(groups), size=(repetitions, len(groups)))
    return sums[draws].sum(axis=1) / counts[draws].sum(axis=1)[:, None]


def savefig(fig, name):
    fig.savefig(FIGURES/f'{name}.png', dpi=200, bbox_inches='tight', facecolor='white')
    fig.savefig(FIGURES/f'{name}.pdf', bbox_inches='tight', facecolor='white')
    plt.close(fig)


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(RESULTS/'test_predictions.csv')
    score_rows = []
    boot = bootstrap_mae(d, MODELS, CFG['bootstrap_repetitions'], CFG['bootstrap_seed'])
    for i, name in enumerate(MODELS):
        low, high = np.quantile(boot[:, i], [.025, .975])
        score_rows.append(dict(model=name, cases=len(d), groups=d.storm_id.nunique(),
                               **metrics(d.dvs24.values, d[name].values),
                               mae_ci_low=low, mae_ci_high=high))
    summary = pd.DataFrame(score_rows)
    summary.to_csv(RESULTS/'comparison.csv', index=False)
    paired = []
    for reference in ['ridge', 'compact_raw']:
        ref = MODELS.index(reference)
        for i, name in enumerate(MODELS):
            if name == reference:
                continue
            delta = boot[:, i] - boot[:, ref]
            low, high = np.quantile(delta, [.025, .975])
            paired.append(dict(model=name, reference=reference,
                               mae_difference_kt=float(np.abs(d[name]-d.dvs24).mean()-np.abs(d[reference]-d.dvs24).mean()),
                               ci_low=low, ci_high=high, bootstrap_repetitions=len(boot)))
    pd.DataFrame(paired).to_csv(RESULTS/'paired_comparisons.csv', index=False)

    ri = d.dvs24 >= 30
    ri_rows = []
    for name in MODELS:
        predicted = d[name] >= 30
        tp, fp, fn = int((ri & predicted).sum()), int((~ri & predicted).sum()), int((ri & ~predicted).sum())
        ri_rows.append(dict(model=name, ri_cases=int(ri.sum()), ri_groups=d.loc[ri, 'storm_id'].nunique(),
                            ri_mae_kt=float(np.abs(d.loc[ri, name]-d.loc[ri, 'dvs24']).mean()),
                            true_positives=tp, false_positives=fp, false_negatives=fn,
                            recall=tp/(tp+fn) if tp+fn else np.nan,
                            precision=tp/(tp+fp) if tp+fp else np.nan))
    pd.DataFrame(ri_rows).to_csv(RESULTS/'rapid_intensification.csv', index=False)

    resources = pd.read_csv(RESULTS/'model_resources.csv')
    resource_summary = resources.groupby('model').agg(
        inputs=('inputs', 'first'), parameters_per_member=('parameters', 'first'),
        ensemble_parameters=('parameters', 'sum'), seeds=('seed', 'count'),
        retained_variance=('retained_variance', 'first'), fit_seconds=('fit_seconds', 'sum')).reset_index()
    resource_summary.to_csv(RESULTS/'resource_summary.csv', index=False)
    storm_rows = []
    for storm, part in d.groupby('storm_id'):
        storm_rows.append(dict(storm_id=storm, cases=len(part),
                               **metrics(part.dvs24.values, part.compact_raw.values)))
    per_storm = pd.DataFrame(storm_rows).sort_values(['mae_kt', 'storm_id'])
    per_storm.to_csv(RESULTS/'storm_errors.csv', index=False)
    storm_numbers = per_storm.storm_id.str.extract(r'^AL:AL(\d{2})', expand=False).astype(int)
    eligible = per_storm[(per_storm.cases >= 8) & (storm_numbers < 80)]
    # Select one typical and one high-error case without hiding the selection rule.
    cases = {'median_error': eligible.iloc[len(eligible)//2].storm_id,
             'largest_error': eligible.iloc[-1].storm_id}
    (RESULTS/'case_selection.json').write_text(json.dumps(
        dict(rule='Median and maximum main-model storm MAE among non-invest Atlantic IDs (number <80) with >=8 cases.', cases=cases), indent=2))
    (RESULTS/'uncertainty_method.json').write_text(json.dumps(dict(
        repetitions=CFG['bootstrap_repetitions'], seed=CFG['bootstrap_seed'],
        units='Archived basin:name:year groups, including invest IDs',
        interval='Pointwise percentile 95% cluster-bootstrap interval',
        estimator='MAE over all initialization cases in sampled groups; paired draws across models',
        limitations='Conditions on fitted models and two test seasons; not predictive intervals. Invest IDs can be reused for distinct disturbances, and invest/named IDs can split one physical storm. No multiple-comparison adjustment.'), indent=2))

    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.labelcolor': '#26394c', 'text.color': '#26394c'})
    fig, ax = plt.subplots(figsize=(9.4, 4.7))
    ax.barh(range(len(MODELS)), summary.mae_kt, color=COLORS)
    ax.errorbar(summary.mae_kt, range(len(MODELS)),
                xerr=[summary.mae_kt-summary.mae_ci_low, summary.mae_ci_high-summary.mae_kt],
                fmt='none', color='#25384a', capsize=4)
    ax.set_yticks(range(len(MODELS)), [LABELS[m] for m in MODELS]); ax.invert_yaxis()
    ax.set_xlabel('Mean absolute error (kt); 95% storm-ID bootstrap intervals')
    ax.set_title('Independent Atlantic evaluation: 2019–2020, 1,348 cases', loc='left', pad=16)
    ax.grid(axis='x', alpha=.18); ax.set_axisbelow(True)
    fig.tight_layout(); savefig(fig, 'test_mae')

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    ax = axes[0]
    ax.scatter(d.dvs24, d.compact_raw, s=12, alpha=.3, c='#087f8c', edgecolors='none')
    limits = [min(d.dvs24.min(), d.compact_raw.min())-5, max(d.dvs24.max(), d.compact_raw.max())+5]
    ax.plot(limits, limits, '--', color='#8a98a6', lw=1)
    ax.set(xlabel='Observed 24-hour wind change (kt)', ylabel='Predicted change (kt)',
           title='Compact raw-feature ensemble', xlim=limits, ylim=limits)
    bins = pd.cut(d.dvs24, [-np.inf, -30, -10, 10, 30, np.inf], right=False)
    grouped = d.assign(bin=bins, error=d.compact_raw-d.dvs24).groupby('bin', observed=True)
    means = grouped.error.mean(); counts = grouped.size()
    axes[1].bar(range(len(means)), means.values, color='#087f8c')
    axes[1].axhline(0, color='#8a98a6', lw=1)
    labels_by_interval = {
        -np.inf:'<−30', -30:'−30 to <−10', -10:'−10 to <10', 10:'10 to <30', 30:'≥30'}
    axes[1].set_xticks(range(len(means)),
                       [f'{labels_by_interval[interval.left]}\nn={int(counts.loc[interval])}' for interval in means.index])
    axes[1].tick_params(axis='x', labelsize=8)
    axes[1].set(xlabel='Observed change range (kt)', ylabel='Mean prediction minus observation (kt)',
                title='Errors across intensity-change ranges')
    fig.tight_layout(); savefig(fig, 'error_analysis')

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))
    for i, name in enumerate(MODELS[2:]):
        h = pd.read_csv(RESULTS/f'histories/development_{name}_seed7.csv')
        axes[0].plot(h.epoch, h.validation_mae_kt, label=LABELS[name], color=COLORS[i+2], lw=1.7)
        r = resource_summary.set_index('model').loc[name]
        s = summary.set_index('model').loc[name]
        axes[1].scatter(r.ensemble_parameters, s.mae_kt, s=75, c=COLORS[i+2])
        axes[1].annotate(f'{int(r.inputs)} inputs', (r.ensemble_parameters, s.mae_kt),
                          xytext=(5, 5), textcoords='offset points', fontsize=9)
    axes[0].set(xlabel='Development epoch', ylabel='Validation MAE (kt)', title='Seed 7 learning curves')
    axes[0].legend(fontsize=8, frameon=False)
    axes[1].set(xscale='log', xlabel='Total neural-network parameters (log scale)', ylabel='Test MAE (kt)',
                title='Accuracy and ensemble size')
    fig.tight_layout(); savefig(fig, 'learning_and_size')

    import matplotlib.dates as mdates
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.6), layout='constrained')
    for ax, (label, storm) in zip(axes, cases.items()):
        part = d[d.storm_id == storm].sort_values('time')
        dates = pd.DatetimeIndex(pd.to_datetime(part.time))
        grid = pd.date_range(dates.min(), dates.max(), freq='6h')
        observed = pd.Series(part.dvs24.to_numpy(), index=dates).reindex(grid)
        predicted = pd.Series(part.compact_raw.to_numpy(), index=dates).reindex(grid)
        ax.plot(grid, observed, color='#26394c', marker='o', ms=3, label='Observed change')
        ax.plot(grid, predicted, color='#087f8c', marker='o', ms=3, label='Predicted change')
        ax.axhline(0, color='#bdc6ce', lw=.8)
        ax.set_title(f'{label.replace("_", " ").title()}: {storm} ({len(part)} cases)', loc='left')
        ax.set_ylabel('24-hour change (kt)'); ax.legend(loc='best', fontsize=8, frameon=False)
        ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3, maxticks=6))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %d'))
        ax.set_xlabel('Forecast initialization date (UTC); gaps indicate missing cases')
    savefig(fig, 'case_studies')
    print(summary.to_string(index=False))


if __name__ == '__main__':
    main()
