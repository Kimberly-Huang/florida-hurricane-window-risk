"""Standardized PCA + orthogonal varimax rotation, with honest loss diagnostics."""
from pathlib import Path
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.linalg import subspace_angles
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs'
OUT.mkdir(exist_ok=True)
SEED = 20261010


def varimax(loadings, max_iter=1000, tol=1e-8):
    # Kaiser row normalization for rotation; returned R is orthogonal.
    norms = np.sqrt((loadings**2).sum(axis=1))
    A = loadings / norms[:, None]
    p, k = A.shape
    R = np.eye(k)
    previous = 0
    for _ in range(max_iter):
        B = A @ R
        u, s, vh = np.linalg.svd(A.T @ (B**3 - B @ np.diag((B**2).sum(0))/p))
        R = u @ vh
        value = s.sum()
        if previous and abs(value - previous) <= tol * previous:
            break
        previous = value
    return R


def fit_reduction(frame, k=3):
    scaler = StandardScaler()
    Z = scaler.fit_transform(frame)
    pca = PCA(svd_solver='full').fit(Z)
    sd = np.sqrt(pca.explained_variance_[:k] * (len(Z)-1)/len(Z))
    L = pca.components_[:k].T * sd
    R = varimax(L)
    Lr = L @ R
    weights = pca.components_[:k].T / sd @ R
    # Stable presentation only: order by rotated retained variance, and make
    # each largest absolute loading positive. Signs do not imply risk effects.
    order = np.argsort(-(Lr**2).sum(axis=0))
    Lr, weights = Lr[:, order], weights[:, order]
    signs = np.sign(Lr[np.abs(Lr).argmax(axis=0), np.arange(k)])
    Lr, weights = Lr * signs, weights * signs
    scores = Z @ weights
    assert np.allclose(scores.T @ scores / len(Z), np.eye(k), atol=1e-10)
    assert np.allclose(Z @ pca.components_[:k].T @ pca.components_[:k],
                       scores @ Lr.T, atol=1e-10)
    return scaler, pca, Z, Lr, weights, scores


def run():
    X = pd.read_csv(ROOT / 'data/weather_features_september.csv', index_col='year')
    assert X.shape == (44,13) and X.index.is_unique and X.notna().all().all()
    scaler, pca, Z, loads, weights, scores = fit_reduction(X)
    factors = ['F1', 'F2', 'F3']
    explained = pd.DataFrame(dict(component=np.arange(1,14),
        variance_fraction=pca.explained_variance_ratio_,
        cumulative_fraction=np.cumsum(pca.explained_variance_ratio_)))
    explained.to_csv(OUT / 'explained_variance.csv', index=False)
    load_df = pd.DataFrame(loads, index=X.columns, columns=factors)
    load_df.index.name = 'variable'
    load_df.to_csv(OUT / 'rotated_loadings.csv')
    pd.DataFrame(weights, index=X.columns, columns=factors).to_csv(OUT / 'factor_weights.csv')
    pd.DataFrame(scores, index=X.index, columns=factors).to_csv(OUT / 'factor_scores.csv')
    X.corr().to_csv(OUT / 'correlation_matrix.csv')
    diagnostics = pd.DataFrame(index=X.columns)
    for k in (2,3):
        diagnostics[f'retained_variance_{k}pc'] = (
            pca.components_[:k].T**2 * (pca.explained_variance_[:k] * 43/44)).sum(axis=1)
    diagnostics.to_csv(OUT / 'variable_information_retention.csv', index_label='variable')

    # Fit ONLY earlier years for this diagnostic; later observations never fit
    # the validation scaler or PCA. Test MSE measured in training SD units.
    validation = []
    for end in (2001, 2009, 2017):
        train, test = X.loc[:end], X.loc[end+1:min(end+8,2025)]
        scale = StandardScaler().fit(train)
        ztrain, ztest = scale.transform(train), scale.transform(test)
        base_mse = np.mean(ztest**2, axis=0)
        for k in (2,3):
            model = PCA(n_components=k, svd_solver='full').fit(ztrain)
            rec = model.inverse_transform(model.transform(ztest))
            mse = np.mean((ztest-rec)**2, axis=0)
            validation.append(dict(train_end=end, test_start=int(test.index.min()),
                test_end=int(test.index.max()), components=k,
                standardized_rmse=float(np.sqrt(mse.mean())),
                skill_vs_training_mean=float(1-mse.mean()/base_mse.mean())))
    pd.DataFrame(validation).to_csv(OUT / 'temporal_reconstruction_validation.csv', index=False)

    # Moving-block bootstrap quantifies sampling sensitivity (not risk uncertainty).
    rng = np.random.default_rng(SEED)
    boot = []
    reference = pca.components_[:3].T
    for _ in range(500):
        starts = rng.integers(0, len(X), size=9)
        ix = np.concatenate([(s+np.arange(5)) % len(X) for s in starts])[:len(X)]
        zb = StandardScaler().fit_transform(X.iloc[ix])
        pb = PCA(svd_solver='full').fit(zb)
        boot.append(dict(retained_3pc=float(pb.explained_variance_ratio_[:3].sum()),
            max_subspace_angle_deg=float(np.rad2deg(subspace_angles(reference,pb.components_[:3].T)).max())))
    pd.DataFrame(boot).to_csv(OUT / 'bootstrap_diagnostics.csv', index=False)
    # Sensitivity: remove each variable's full-record linear trend for a
    # descriptive comparison only; this is NOT a validated forecast transform.
    t = np.column_stack([np.ones(len(X)), X.index.to_numpy()-X.index.min()])
    residual = X.to_numpy() - t @ np.linalg.lstsq(t, X.to_numpy(), rcond=None)[0]
    dp = PCA().fit(StandardScaler().fit_transform(residual))
    summary = dict(years=[int(X.index.min()),int(X.index.max())],n_years=len(X),n_variables=13,
        precursor_period='September',issue_date_design='2026-10-10',target_window='Oct 26–Nov 10 inclusive (16 days)',
        retained_2pc=float(pca.explained_variance_ratio_[:2].sum()),
        retained_3pc=float(pca.explained_variance_ratio_[:3].sum()),
        components_for_80pct=int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_),.8)+1),
        rotated_variance_fraction=dict(zip(factors,((loads**2).sum(axis=0)/13).tolist())),
        below_50pct_variable_retention=diagnostics.index[diagnostics.retained_variance_3pc<.5].tolist(),
        bootstrap_3pc_retention_quantiles=np.quantile([b['retained_3pc'] for b in boot],[.025,.5,.975]).tolist(),
        bootstrap_subspace_angle_quantiles=np.quantile([b['max_subspace_angle_deg'] for b in boot],[.025,.5,.975]).tolist(),
        detrended_retained_3pc=float(dp.explained_variance_ratio_[:3].sum()),
        warnings=['PCA preserves predictor variance, not necessarily predictive signal.',
                  'Retrospective reanalysis is not an archived real-time data vintage.',
                  'September monthly background shear is not daily shear magnitude.',
                  'Three drivers cannot establish an exact-event risk model with zero observed positive outcomes.',
                  'Subregion selection and equal per-variable weighting are modeling assumptions.'])
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2))
    # Portable numeric transformation; no pickle execution required.
    (OUT / 'transform.json').write_text(json.dumps(dict(
        features=list(X.columns), mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist(),
        standardized_weights=weights.tolist(),rotated_loadings=loads.tolist(),factor_names=factors,
        formula='F = ((X - mean) / scale) @ standardized_weights',
        fit_years=[1982,2025],period='September',seed=SEED),indent=2))
    sns.set_theme(style='white',font_scale=.9)
    fig, ax = plt.subplots(figsize=(12,10))
    sns.heatmap(X.corr(),vmin=-1,vmax=1,cmap='RdBu_r',annot=True,fmt='.2f',ax=ax)
    ax.set_title('September weather predictors | 1982–2025 | 44 annual observations',pad=18)
    fig.tight_layout(); fig.savefig(OUT/'task2_correlation.png',dpi=180); plt.close(fig)
    fig, axs = plt.subplots(1,2,figsize=(13,5),gridspec_kw={'width_ratios':[1,1.5]})
    axs[0].bar(np.arange(1,14),pca.explained_variance_ratio_*100,color='#5386a1')
    axs[0].plot(np.arange(1,14),np.cumsum(pca.explained_variance_ratio_)*100,'o-',color='#183344')
    axs[0].axhline(80,ls='--',color='#d47b39',label='80% reference (not a guarantee)')
    axs[0].axvline(3.5,color='gray',ls=':'); axs[0].set(xlabel='Number of principal components',ylabel='Explained variance (%)',ylim=(0,105),xticks=np.arange(1,14))
    axs[0].legend(fontsize=8)
    (diagnostics*100).plot.barh(ax=axs[1],color=['#a8c1cf','#245673'])
    axs[1].set(xlabel='Variance retained in each original variable (%)',xlim=(0,100))
    axs[1].legend(['2 PCs','3 PCs'],loc='lower right')
    fig.suptitle('Compression quality: overall and per variable',fontsize=14)
    fig.tight_layout(); fig.savefig(OUT/'task2_variance_retention.png',dpi=180); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,8))
    sns.heatmap(load_df,vmin=-1,vmax=1,cmap='RdBu_r',annot=True,fmt='.2f',ax=ax)
    ax.set_title('Three rotated drivers | variable–factor correlations\nPhysical labels require interpretation; signs are arbitrary',pad=15)
    fig.tight_layout(); fig.savefig(OUT/'task2_factor_loadings.png',dpi=180); plt.close(fig)
    fig,axs=plt.subplots(3,1,figsize=(12,7),sharex=True)
    for j,ax in enumerate(axs):
        ax.plot(X.index,scores[:,j],color=['#bb6937','#275875','#55856b'][j])
        ax.axhline(0,color='gray',lw=.7); ax.set_ylabel(factors[j]+' (SD)')
    axs[0].set_title('September environmental driver scores | no forecast probability implied',loc='left')
    axs[-1].set_xlabel('Year'); fig.tight_layout(); fig.savefig(OUT/'task2_factor_scores.png',dpi=180); plt.close(fig)
    print(json.dumps(summary,indent=2)); print(load_df.round(3).to_string())
    return summary


if __name__ == '__main__':
    run()
