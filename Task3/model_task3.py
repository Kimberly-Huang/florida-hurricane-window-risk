"""Conditional rare-event research model, with explicit zero-event prior.

N_y ~ Poisson(exp(a + b.T F_y)); K_y|N_y,q ~ Binomial(N_y,q).
P(K_2026>=1|F,a,b,q) = 1-exp(-q*exp(a+b.T F)).
The weather response of q is NOT learned from zero positive observations.
"""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm, beta as beta_dist, gamma, qmc
from sklearn.covariance import LedoitWolf
from sklearn.metrics import mean_poisson_deviance, mean_absolute_error, brier_score_loss
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'outputs'
sys.path.insert(0,str(ROOT.parent/'Task2'))
from reduce_weather import fit_reduction
CFG=json.loads((ROOT/'config.json').read_text())
OBS=['sst_gulf_c','sst_caribbean_c','sst_florida_c','nino34_c']


def fit_weather_count(X,y,kind='pca3',slope_sd=None):
    if slope_sd is None:
        slope_sd=CFG['factor_slope_prior_sd']
    scaler,pca,Z,L,B,F=fit_reduction(X,3)
    if kind=='pca3_plus_enso':
        v=np.zeros((X.shape[1],1)); v[X.columns.get_loc('nino34_c'),0]=1
        B=np.column_stack([B,v])
    elif kind=='all13':
        B=np.eye(X.shape[1])
        slope_sd*=np.sqrt(3/X.shape[1])
    elif kind!='pca3':
        raise ValueError(kind)
    D=np.column_stack([np.ones(len(X)),Z@B])
    mean=np.r_[CFG['intercept_prior_mean'],np.zeros(B.shape[1])]
    precision=np.diag(np.r_[CFG['intercept_prior_sd']**-2,np.repeat(slope_sd**-2,B.shape[1])])
    def objective(theta):
        eta=D@theta
        return np.exp(eta).sum()-np.dot(y,eta)+.5*(theta-mean)@precision@(theta-mean)
    def grad(theta):
        return D.T@(np.exp(D@theta)-y)+precision@(theta-mean)
    def hess(theta):
        return D.T@(np.exp(D@theta)[:,None]*D)+precision
    fit=minimize(objective,mean,jac=grad,hess=hess,method='trust-exact',options={'gtol':1e-8})
    assert np.linalg.norm(grad(fit.x))<1e-5, fit.message
    covariance=np.linalg.inv(hess(fit.x))
    return dict(scaler=scaler,pca=pca,weights=B,Z=Z,theta=fit.x,cov=covariance,kind=kind,
                prior_slope_sd=slope_sd,gradient_norm=float(np.linalg.norm(grad(fit.x))))


def conditional_atmosphere(X,observed,model):
    z=(observed.to_numpy()-model['scaler'].mean_)/model['scaler'].scale_
    observed_indices=np.flatnonzero(np.isfinite(z)); missing=np.flatnonzero(~np.isfinite(z))
    lw=LedoitWolf().fit(model['Z']); C=lw.covariance_; mu=lw.location_
    A=np.linalg.solve(C[np.ix_(observed_indices,observed_indices)],C[np.ix_(observed_indices,missing)]).T
    conditional_mean=mu[missing]+A@(z[observed_indices]-mu[observed_indices])
    conditional_cov=C[np.ix_(missing,missing)]-A@C[np.ix_(observed_indices,missing)]
    assert np.linalg.eigvalsh(conditional_cov).min()>0
    return z,missing,conditional_mean,conditional_cov,float(lw.shrinkage_)


def posterior_weather_draws(X,observed,model,power=15,seed=None):
    if seed is None:
        seed=CFG['seed']
    z,miss,m,C,shrinkage=conditional_atmosphere(X,observed,model)
    k=len(model['theta'])
    u=qmc.Sobol(d=k+len(miss)+1,scramble=True,seed=seed).random_base2(power)
    eps=norm.ppf(np.clip(u,1e-12,1-1e-12))
    theta=model['theta']+eps[:,:k]@np.linalg.cholesky(model['cov']).T
    Z=np.broadcast_to(z,(len(u),len(z))).copy()
    Z[:,miss]=m+eps[:,k:k+len(miss)]@np.linalg.cholesky(C).T
    weather=Z*model['scaler'].scale_+model['scaler'].mean_
    valid=np.ones(len(u),dtype=bool)
    for i,name in enumerate(X.columns):
        if name.startswith('shear_'): valid&=(weather[:,i]>=0)
        if name.startswith('rh600_'): valid&=(weather[:,i]>=0)&(weather[:,i]<=100)
        if name.startswith('slp_'): valid&=(weather[:,i]>=850)&(weather[:,i]<=1100)
    # Rejection implements a truncated conditional Gaussian; never clip invalid
    # values and pretend the resulting point masses are observations.
    Z=Z[valid]; theta=theta[valid]; weather=weather[valid]; u=u[valid]
    assert len(u)>.9*(2**power),'Excessive nonphysical mass; revise missing-data model.'
    F=Z@model['weights']; eta=theta[:,0]+np.sum(F*theta[:,1:],axis=1)
    rates=np.exp(eta)
    assert np.isfinite(rates).all()
    return dict(rates=rates,u_q=u[:,-1],factors=F,weather=weather,
                rejected_fraction=float(1-valid.mean()),shrinkage=shrinkage,missing=miss)


def conversion_posterior(counts,start=None,prior=None):
    if start is None:
        start=CFG['conversion_calibration_years'][0]
    if prior is None:
        prior=(CFG['conversion_prior_alpha'],CFG['conversion_prior_beta'])
    d=counts.loc[start:CFG['conversion_calibration_years'][1]]
    n=int(d.n_storms.sum()); k=int(d.n_target_storms.sum())
    assert 0<=k<=n
    return prior[0]+k,prior[1]+n-k,n,k


def probability_summary(draws,counts,start=None,prior=None):
    a,b,n,k=conversion_posterior(counts,start,prior)
    q=beta_dist.ppf(draws['u_q'],a,b)
    p=-np.expm1(-draws['rates']*q)
    assert np.all((p>=0)&(p<=1))
    return dict(mean_probability_pct=float(p.mean()*100),
        probability_quantiles_pct=(np.quantile(p,[.025,.5,.975])*100).tolist(),
        mean_regional_storm_count=float(draws['rates'].mean()),
        conversion_posterior_alpha=a,conversion_posterior_beta=b,
        conversion_posterior_mean=a/(a+b),calibration_regional_storms=n,
        calibration_target_storms=k),p,q


def backtest(X,counts,start_year=2002,prefix=''):
    rows=[]
    for year in range(start_year,2026):
        train=X.loc[:year-1]; y=counts.loc[train.index,'n_storms'].to_numpy()
        observed=X.loc[year].where(X.columns.isin(OBS))
        truth=int(counts.loc[year,'n_storms'])
        for kind in ['pca3','pca3_plus_enso','all13']:
            model=fit_weather_count(train,y,kind)
            samples=posterior_weather_draws(train,observed,model,power=10,seed=CFG['seed']+year)
            rows.append(dict(year=year,train_start=1982,train_end=year-1,model=kind,observed_count=truth,
                expected_count=float(samples['rates'].mean()),
                probability_any_regional_storm=float((-np.expm1(-samples['rates'])).mean())))
        # Jeffreys posterior for a constant annual Poisson rate, exposure=n_years.
        a=float(y.sum()+.5); exposure=len(y)
        rows.append(dict(year=year,train_start=1982,train_end=year-1,model='climatology',observed_count=truth,
            expected_count=a/exposure,probability_any_regional_storm=1-(exposure/(exposure+1))**a))
    forecasts=pd.DataFrame(rows)
    forecasts.to_csv(OUT/f'{prefix}rolling_origin_predictions.csv',index=False)
    metrics=[]
    for kind,d in forecasts.groupby('model'):
        metrics.append(dict(model=kind,test_years=len(d),
            poisson_deviance_of_mean=mean_poisson_deviance(d.observed_count,d.expected_count),
            count_mae=mean_absolute_error(d.observed_count,d.expected_count),
            regional_occurrence_brier=brier_score_loss(d.observed_count>0,d.probability_any_regional_storm)))
    pd.DataFrame(metrics).to_csv(OUT/f'{prefix}validation_metrics.csv',index=False)
    return forecasts,pd.DataFrame(metrics)


def run():
    OUT.mkdir(exist_ok=True)
    X=pd.read_csv(ROOT.parent/'Task2/data/weather_features_september.csv',index_col='year')
    counts=pd.read_csv(ROOT/'data/annual_event_counts.csv',index_col='year')
    X=X.loc[CFG['training_years'][0]:CFG['training_years'][1]]
    current=pd.read_csv(ROOT/'data/current_weather_observed.csv',index_col='year').loc[CFG['target_year'],X.columns]
    assert list(current[current.notna()].index)==OBS
    y=counts.loc[X.index,'n_storms'].to_numpy()
    model=fit_weather_count(X,y)
    saved=json.loads((ROOT.parent/'Task2/outputs/transform.json').read_text())
    assert np.allclose(model['weights'],saved['standardized_weights'])
    draws=posterior_weather_draws(X,current,model,power=CFG['numerical_integration_power'])
    result,p,q=probability_summary(draws,counts)
    # Check the scale of numerical integration error using an independent scramble.
    second=posterior_weather_draws(X,current,model,power=CFG['numerical_integration_power'],seed=CFG['seed']+1)
    check,_,_=probability_summary(second,counts)
    result.update(issue_date=CFG['issue_date'],target_start=CFG['target_start'],target_end_exclusive=CFG['target_end_exclusive'],
        status=CFG['status'],model='PCA3 Bayesian Poisson thinning; Laplace coefficient posterior',
        training_years=CFG['training_years'],conversion_calibration_years=CFG['conversion_calibration_years'],
        n_observed_2026_features=4,n_marginalized_2026_features=9,
        numerical_draws=len(p),numerical_repeat_difference_percentage_points=abs(result['mean_probability_pct']-check['mean_probability_pct']),
        nonphysical_draws_rejected_fraction=draws['rejected_fraction'],covariance_shrinkage=draws['shrinkage'],
        unmodeled_uncertainty=['PCA loadings and covariance estimation','reanalysis vintage and measurement error',
            'nonstationarity and September-to-target-window relationship','weather dependence of conditional landfall/intensity probability q',
            'Poisson and exchangeable-storm assumptions','coastline and historical-record uncertainties'])
    (OUT/'baseline_forecast.json').write_text(json.dumps(result,indent=2))
    names=['intercept','F1','F2','F3']; sd=np.sqrt(np.diag(model['cov']))
    pd.DataFrame(dict(parameter=names,map_estimate=model['theta'],laplace_sd=sd,
        lower95=model['theta']-1.96*sd,upper95=model['theta']+1.96*sd,
        rate_ratio=np.exp(model['theta']))).to_csv(OUT/'model_coefficients.csv',index=False)
    pd.DataFrame(draws['factors'],columns=['F1','F2','F3']).describe(percentiles=[.025,.5,.975]).to_csv(OUT/'current_factor_distribution.csv')
    pd.DataFrame(dict(variable=X.columns,observed=current.values,
        conditional_mean=draws['weather'].mean(0),conditional_sd=draws['weather'].std(0),
        lower95=np.quantile(draws['weather'],.025,axis=0),upper95=np.quantile(draws['weather'],.975,axis=0),
        source=np.where(current.notna(),'observed','modeled conditional distribution; not observed'))).to_csv(OUT/'current_weather_distribution.csv',index=False)
    pd.DataFrame(dict(lambda_regional=draws['rates'],q_conversion=q,event_probability=p)).to_csv(OUT/'posterior_integration_draws.csv',index=False)
    serial=dict(features=list(X.columns),mean=model['scaler'].mean_.tolist(),scale=model['scaler'].scale_.tolist(),
        factor_weights=model['weights'].tolist(),theta_map=model['theta'].tolist(),theta_cov=model['cov'].tolist(),
        q_alpha=result['conversion_posterior_alpha'],q_beta=result['conversion_posterior_beta'],config=CFG)
    (OUT/'fitted_model.json').write_text(json.dumps(serial,indent=2))
    sensitivity=[]
    for start in [1851,1966,1982]:
        for label,prior in [('Jeffreys',(.5,.5)),('Uniform',(1.,1.)),('Rare-event mean 1%',(1.,99.))]:
            s,_,_=probability_summary(draws,counts,start,prior)
            sensitivity.append(dict(scenario=f'{label}; {start}–2025',**s))
    for kind in ['pca3_plus_enso','all13']:
        m=fit_weather_count(X,y,kind)
        ds=posterior_weather_draws(X,current,m)
        s,_,_=probability_summary(ds,counts)
        sensitivity.append(dict(scenario=kind,**s))
    for slope_sd in [.25,1.]:
        m=fit_weather_count(X,y,slope_sd=slope_sd)
        ds=posterior_weather_draws(X,current,m)
        s,_,_=probability_summary(ds,counts)
        sensitivity.append(dict(scenario=f'PCA3 slope prior SD={slope_sd}',**s))
    # Constant-rate baseline uses the same conversion model and history as primary.
    us=qmc.Sobol(d=2,scramble=True,seed=CFG['seed']).random_base2(15)
    climate_draws=dict(rates=gamma.ppf(us[:,0],a=y.sum()+.5,scale=1/len(X)),u_q=us[:,1])
    s,_,_=probability_summary(climate_draws,counts)
    sensitivity.append(dict(scenario='constant-rate climatology',**s))
    pd.DataFrame(sensitivity).to_csv(OUT/'assumption_sensitivity.csv',index=False)
    forecasts,metrics=backtest(X,counts)
    backtest(X,counts,start_year=1997,prefix='extended_')
    # In-sample dispersion is descriptive, not evidence of exact-event calibration.
    fitted=np.exp(model['theta'][0]+(model['Z']@model['weights'])@model['theta'][1:])
    diagnostics=dict(regional_count_pearson_dispersion=float(np.sum((y-fitted)**2/fitted)/(len(y)-4)),
        fit_gradient_norm=model['gradient_norm'],all_target_event_labels_zero=True,
        forecast_validation_scope='regional storm count and regional occurrence only',
        exact_target_calibration='not identifiable/validated with zero historical positives',
        current_nino34_out_of_range=bool(current.nino34_c>X.nino34_c.max()),
        climate_only_validation_metric=float(metrics.loc[metrics.model.eq('climatology'),'poisson_deviance_of_mean'].iloc[0]),
        pca3_validation_metric=float(metrics.loc[metrics.model.eq('pca3'),'poisson_deviance_of_mean'].iloc[0]))
    (OUT/'validation_summary.json').write_text(json.dumps(diagnostics,indent=2))
    plots(result,p,sensitivity,forecasts,metrics)
    print(json.dumps(result,indent=2)); print(metrics.to_string(index=False))
    print(pd.DataFrame(sensitivity)[['scenario','mean_probability_pct']].to_string(index=False))
    return result


def plots(result,p,sensitivity,forecasts,metrics):
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axs=plt.subplots(1,2,figsize=(12,4.7))
    cap=np.quantile(p*100,.995)
    axs[0].hist(p*100,bins=np.linspace(0,cap,70),color='#4e8198',alpha=.85,density=True)
    axs[0].axvline(result['mean_probability_pct'],color='#b75b31',lw=2,label='Posterior predictive mean')
    axs[0].set(xlabel='Conditional event probability (%)',ylabel='Density',title='Uncertain probability under stated assumptions')
    axs[0].legend(fontsize=8); axs[0].text(.98,.9,'Tail beyond 99.5th percentile not shown',ha='right',transform=axs[0].transAxes,fontsize=7)
    ss=pd.DataFrame(sensitivity).iloc[:9]
    axs[1].barh(ss.scenario,ss.mean_probability_pct,color='#597f90')
    axs[1].axvline(result['mean_probability_pct'],color='#b75b31',ls='--')
    axs[1].set(xlabel='Mean event probability (%)',title='Prior and calibration-period sensitivity')
    fig.suptitle('Oct 26–Nov 10, 2026 | conditional research baseline, not validated operational forecast',fontsize=11)
    fig.tight_layout();fig.savefig(OUT/'task3_probability_sensitivity.png',dpi=180);plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(12,4.4))
    for kind,color in [('pca3','#b75b31'),('climatology','#244e66')]:
        d=forecasts[forecasts.model==kind]
        axs[0].plot(d.year,d.expected_count,label=kind,color=color)
    d=forecasts[forecasts.model=='pca3'];axs[0].scatter(d.year,d.observed_count,label='Observed regional storms',color='#555555',s=20)
    axs[0].set(xlabel='Held-out year',ylabel='Regional storms in target window',title='Expanding-window validation; September inputs')
    axs[0].legend(fontsize=8)
    axs[1].barh(metrics.model,metrics.poisson_deviance_of_mean,color='#597f90')
    axs[1].set(xlabel='Poisson deviance of predicted mean (lower is better)',title='Tests regional activity, not Cat 4–5 landfall calibration')
    fig.tight_layout();fig.savefig(OUT/'task3_validation.png',dpi=180);plt.close(fig)


if __name__=='__main__':
    run()
