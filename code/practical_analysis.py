"""Exploratory deployment-relevance diagnostics; primary model results stay frozen."""
from pathlib import Path
import hashlib
import json
import platform
import time
import numpy as np
import pandas as pd
import torch
from train_models import ROOT, CHECKPOINTS, make_model, transform, predict, metrics
from evaluate import bootstrap_mae, plt

OUT=ROOT/'results/practical'
CONFIG=json.loads((ROOT/'config/practical_extension.json').read_text())


def non_invest(meta):
    return meta.storm_id.str.extract(r'^AL:AL(\d{2})',expand=False).astype(int).to_numpy()<80


def screening(y, forecast, threshold):
    truth=np.asarray(y)>=30; flagged=np.asarray(forecast)>=threshold
    tp=int((truth & flagged).sum()); fp=int((~truth & flagged).sum()); fn=int((truth & ~flagged).sum())
    return dict(cases=len(truth),ri_cases=int(truth.sum()),reviews=int(flagged.sum()),
                true_positives=tp,false_positives=fp,false_negatives=fn,
                recall=tp/int(truth.sum()) if truth.sum() else np.nan,
                precision=tp/int(flagged.sum()) if flagged.sum() else np.nan,
                review_fraction=float(flagged.mean()))


def choose_threshold(y, forecast, recall_target=.8):
    if not np.any(np.asarray(y)>=30):
        raise ValueError('Validation has no RI cases; a recall threshold cannot be selected.')
    grid=np.arange(-120,60.5,.5)
    eligible=[v for v in grid if screening(y,forecast,v)['recall']>=recall_target]
    if not eligible:
        raise ValueError('No threshold meets the validation recall target.')
    return float(max(eligible))


def load_ensemble(phase, name='compact_raw', width=128, seeds=(7,23,42)):
    with np.load(CHECKPOINTS/f'{phase}_raw_preprocessing.npz',allow_pickle=False) as f:
        spec={k:f[k] for k in f.files}
    models=[]
    for seed in seeds:
        model=make_model(121,width)
        model.load_state_dict(torch.load(CHECKPOINTS/f'{phase}_{name}_seed{seed}.pt',map_location='cpu',weights_only=True))
        model.eval();models.append(model)
    def run(X):
        Z=transform(X,spec)
        return np.mean([predict(model,Z) for model in models],axis=0)
    return run


def main():
    OUT.mkdir(parents=True,exist_ok=True);torch.set_num_threads(4)
    data=np.load(ROOT/'data/processed/splits.npz',allow_pickle=False)
    d=pd.read_csv(ROOT/'results/test_predictions.csv')
    meta=pd.read_csv(ROOT/'data/processed/test_metadata.csv')
    assert np.array_equal(d.event_id,meta.event_id)
    original_hash=hashlib.sha256((ROOT/'results/test_predictions.csv').read_bytes()).hexdigest()
    named=non_invest(meta); vs0=data['X_test'][:,list(data['features']).index('vs0')]
    assert np.isfinite(vs0).all()
    slices=[('all',np.ones(len(d),bool)),('non_invest',named),('invest',~named)]
    for low,high in zip(CONFIG['initial_wind_bins_kt'][:-1],CONFIG['initial_wind_bins_kt'][1:]):
        slices.append((f'non_invest_initial_{low}_to_{high}_kt',named & (vs0>=low) & (vs0<high)))
    rows=[]; pairs=[]
    for label,mask in slices:
        subset=d[mask]
        if subset.empty: continue
        for model in ['persistence','ridge','paper_mlp','compact_raw']:
            rows.append(dict(cohort=label,model=model,cases=len(subset),groups=subset.storm_id.nunique(),
                             **metrics(subset.dvs24.values,subset[model].values)))
        if label in ['all','non_invest']:
            boot=bootstrap_mae(subset,['compact_raw','ridge'],CONFIG['bootstrap_repetitions'],CONFIG['bootstrap_seed'])
            delta=boot[:,0]-boot[:,1]; low,high=np.quantile(delta,[.025,.975])
            pairs.append(dict(cohort=label,compact_minus_ridge_mae=float((abs(subset.compact_raw-subset.dvs24)-abs(subset.ridge-subset.dvs24)).mean()),ci_low=low,ci_high=high))
    pd.DataFrame(rows).to_csv(OUT/'scenario_metrics.csv',index=False)
    pd.DataFrame(pairs).to_csv(OUT/'cohort_sensitivity.csv',index=False)

    # Threshold and forecast model must remain the same between validation and test.
    run=load_ensemble('development')
    vmeta=pd.read_csv(ROOT/'data/processed/validation_metadata.csv'); vmask=non_invest(vmeta)
    vpred=run(data['X_validation']); tpred=run(data['X_test'])
    threshold=choose_threshold(data['y_validation'][vmask],vpred[vmask],CONFIG['recall_target'])
    selection=dict(threshold_kt=threshold,source='Non-invest 2017-2018 validation cases only',
                   model='Frozen development compact_raw ensemble; no refit',
                   empirical_validation_recall_target=CONFIG['recall_target'],
                   test_used_to_choose_threshold=False,
                   status=CONFIG['status'],limits=CONFIG['limits'])
    (OUT/'review_rule.json').write_text(json.dumps(selection,indent=2)+'\n')
    screen_rows=[]
    for period,y,pred,mask in [('validation_2017_2018',data['y_validation'],vpred,vmask),('test_2019_2020',data['y_test'],tpred,named)]:
        for rule,t in [('default_30kt',30.),('validation_selected_review',threshold)]:
            screen_rows.append(dict(period=period,rule=rule,threshold_kt=t,**screening(y[mask],pred[mask],t)))
    screen=pd.DataFrame(screen_rows);screen.to_csv(OUT/'screening_metrics.csv',index=False)
    recorded=meta[['event_id','storm_id','time']].copy()
    recorded['non_invest']=named;recorded['observed_change_kt']=data['y_test'];recorded['development_prediction_kt']=tpred
    recorded['review_flag']=tpred>=threshold;recorded.to_csv(OUT/'screening_predictions.csv',index=False)

    # Descriptive uncertainty for the fixed review rule, clustered on non-invest IDs.
    part=recorded[named];rng=np.random.default_rng(CONFIG['bootstrap_seed'])
    counts=[]
    for _,g in part.groupby('storm_id',sort=True):
        s=screening(g.observed_change_kt,g.development_prediction_kt,threshold)
        counts.append([s['true_positives'],s['false_positives'],s['false_negatives'],s['cases']])
    counts=np.asarray(counts);draws=rng.integers(0,len(counts),size=(CONFIG['bootstrap_repetitions'],len(counts)))
    totals=counts[draws].sum(axis=1);tp,fp,fn,n=totals.T
    ci=[]
    for name,num,den in [('recall',tp,tp+fn),('precision',tp,tp+fp),('review_fraction',tp+fp,n)]:
        valid=den>0;lo,hi=np.quantile(num[valid]/den[valid],[.025,.975])
        ci.append(dict(metric=name,ci_low=lo,ci_high=hi,valid_draws=int(valid.sum())))
    pd.DataFrame(ci).to_csv(OUT/'screening_intervals.csv',index=False)

    benchmarks=[]
    for name,width,seeds in [('compact_raw',128,(7,23,42)),('paper_mlp',2048,(7,))]:
        infer=load_ensemble('final',name,width,seeds)
        for batch in [1,128]:
            X=data['X_test'][:batch]
            for _ in range(CONFIG['benchmark_warmups']): infer(X)
            durations=[]
            for _ in range(CONFIG['benchmark_repetitions']):
                start=time.perf_counter_ns();infer(X);durations.append((time.perf_counter_ns()-start)/1e6)
            benchmarks.append(dict(model=name,batch_cases=batch,members=len(seeds),median_ms=float(np.median(durations)),
                                   p95_ms=float(np.quantile(durations,.95)),repeats=len(durations),cpu_threads=4))
    pd.DataFrame(benchmarks).to_csv(OUT/'inference_latency.csv',index=False)
    (OUT/'provenance.json').write_text(json.dumps(dict(status=CONFIG['status'],machine=platform.machine(),
        processor=platform.processor(),torch=torch.__version__,prediction_sha256=original_hash,
        config_sha256=hashlib.sha256((ROOT/'config/practical_extension.json').read_bytes()).hexdigest(),
        checkpoint_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(CHECKPOINTS.glob('development_compact_raw_seed*.pt'))},
        units_source='Xu et al. 2021, Table 7 and Appendix A1: vs0 is initial sustained wind in knots.',
        benchmark_scope='Warm in-process CPU preprocessing plus forward passes; excludes loading weights, data acquisition, networking, and HTTP. Machine-specific; no GPU synchronization required.'),indent=2)+'\n')

    fig,axes=plt.subplots(1,2,figsize=(11,4.6),layout='constrained')
    scenarios=pd.DataFrame(rows);initial=scenarios[scenarios.cohort.str.contains('initial')]
    for model,color in [('ridge','#7895aa'),('compact_raw','#087f8c')]:
        a=initial[initial.model==model]
        axes[0].plot(range(len(a)),a.mae_kt,marker='o',label=model,color=color)
    a=initial[initial.model=='compact_raw']
    axes[0].set_xticks(range(4),[f'{s}\nn={n}' for s,n in zip(['<34','34–<64','64–<96','≥96'],a.cases)])
    axes[0].set(xlabel='Initial sustained wind (kt), non-invest cases',ylabel='Test MAE (kt)',title='Where does average skill hold?');axes[0].legend()
    t=screen[screen.period=='test_2019_2020'].reset_index(drop=True)
    x=np.arange(2)
    axes[1].bar(x-.18,t.recall*100,width=.36,label='RI recall',color='#087f8c')
    axes[1].bar(x+.18,t.review_fraction*100,width=.36,label='Cases sent for review',color='#d28e42')
    axes[1].set_xticks(x,['Predicted change ≥30 kt',f'Validation-selected ≥{threshold:g} kt'])
    axes[1].tick_params(axis='x',labelsize=9);axes[1].set(ylabel='Percent',ylim=(0,100),title='Screening trades misses for review workload');axes[1].legend()
    fig.savefig(OUT/'practical_evidence.png',dpi=180);fig.savefig(OUT/'practical_evidence.pdf');plt.close(fig)
    assert hashlib.sha256((ROOT/'results/test_predictions.csv').read_bytes()).hexdigest()==original_hash
    print(pd.DataFrame(pairs).to_string(index=False));print(screen.to_string(index=False));print(pd.DataFrame(benchmarks).to_string(index=False))


if __name__=='__main__':
    main()
