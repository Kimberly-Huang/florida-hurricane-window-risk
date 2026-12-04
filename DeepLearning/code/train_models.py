"""Frozen development selection, full-history refitting, and held-out evaluation."""
from pathlib import Path
import argparse
import copy
import hashlib
import json
import platform
import random
import time
import importlib.metadata
import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'
CHECKPOINTS = RESULTS / 'checkpoints'
HISTORIES = RESULTS / 'histories'
CFG = json.loads((ROOT / 'config/experiment.json').read_text())
CONFIG_HASH = hashlib.sha256((ROOT / 'config/experiment.json').read_bytes()).hexdigest()
DATA_HASH = hashlib.sha256((ROOT / 'data/processed/splits.npz').read_bytes()).hexdigest() if (ROOT / 'data/processed/splits.npz').exists() else None


def preprocessing(X, representation):
    X = X.astype(np.float64)
    mean = np.nanmean(X, axis=0)
    if not np.isfinite(mean).all():
        raise ValueError('A feature is entirely missing in the training split')
    filled = np.where(np.isfinite(X), X, mean)
    scale = filled.std(axis=0)
    scale[scale == 0] = 1.0
    Z = (filled - mean) / scale
    if representation == 'raw':
        center, components, retention = np.zeros(X.shape[1]), np.eye(X.shape[1]), 1.0
    else:
        pca = PCA(n_components=3 if representation == 'pca3' else .8, svd_solver='full').fit(Z)
        center, components = pca.mean_, pca.components_
        retention = float(pca.explained_variance_ratio_.sum())
    spec = dict(mean=mean, scale=scale, center=center, components=components)
    return spec, transform(X, spec), retention


def transform(X, spec):
    X = np.asarray(X, dtype=np.float64)
    filled = np.where(np.isfinite(X), X, spec['mean'])
    Z = (filled - spec['mean']) / spec['scale']
    return ((Z - spec['center']) @ spec['components'].T).astype(np.float32)


def make_model(inputs, width):
    model = torch.nn.Sequential(torch.nn.Linear(inputs, width), torch.nn.Sigmoid(),
                                torch.nn.Linear(width, width), torch.nn.ReLU(), torch.nn.Linear(width, 1))
    for layer in model:
        if isinstance(layer, torch.nn.Linear):
            torch.nn.init.xavier_uniform_(layer.weight)
            torch.nn.init.zeros_(layer.bias)
    return model


def metrics(y, pred):
    return dict(mae_kt=float(mean_absolute_error(y, pred)),
                rmse_kt=float(np.sqrt(mean_squared_error(y, pred))),
                bias_kt=float(np.mean(pred-y)),
                r2_change=float(r2_score(y, pred)) if len(y) >= 2 else float('nan'))


def predict(model, X):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(torch.from_numpy(X[i:i+2048])).flatten()
                          for i in range(0, len(X), 2048)]).numpy()


def train(X, y, variant, seed, tag, Xval=None, yval=None, fixed_epochs=None):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    model = make_model(X.shape[1], variant['width'])
    opt = torch.optim.Adam(model.parameters(), lr=variant['learning_rate'], eps=1e-7)
    x_tensor, y_tensor = torch.from_numpy(X), torch.from_numpy(y.astype(np.float32))
    best_loss, reference, stale, best_epoch = np.inf, np.inf, 0, 0
    best_state, rows = None, []
    start = time.perf_counter()
    for epoch in range(1, (fixed_epochs or CFG['max_epochs']) + 1):
        model.train(); order = torch.randperm(len(X)); total = 0.0
        epoch_start = time.perf_counter()
        for indices in order.split(CFG['batch_size']):
            opt.zero_grad(set_to_none=True)
            loss = (model(x_tensor[indices]).flatten() - y_tensor[indices]).abs().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f'Non-finite loss: {tag}, epoch {epoch}')
            loss.backward(); opt.step(); total += loss.item() * len(indices)
        row = dict(epoch=epoch, train_mae_kt=total / len(X), seconds=time.perf_counter()-epoch_start)
        if Xval is not None:
            val_loss = float(np.mean(np.abs(predict(model, Xval)-yval)))
            row['validation_mae_kt'] = val_loss
            if val_loss < best_loss:
                best_loss, best_epoch = val_loss, epoch
                best_state = copy.deepcopy(model.state_dict())
            if val_loss < reference-CFG['min_delta_kt']:
                reference, stale = val_loss, 0
            else:
                stale += 1
        rows.append(row)
        pd.DataFrame(rows).to_csv(HISTORIES/f'{tag}.csv', index=False)
        if epoch == 1 or epoch % 10 == 0:
            print(f'{tag} epoch={epoch} train={row["train_mae_kt"]:.3f}' +
                  (f' val={row["validation_mae_kt"]:.3f}' if Xval is not None else ''), flush=True)
        if Xval is not None and stale >= CFG['patience']:
            break
    if Xval is not None:
        model.load_state_dict(best_state)
    else:
        best_epoch = fixed_epochs
    info = dict(selected_epochs=int(best_epoch), epochs_run=len(rows),
                fit_seconds=time.perf_counter()-start, parameters=sum(p.numel() for p in model.parameters()),
                inputs=X.shape[1], config_sha256=CONFIG_HASH, data_sha256=DATA_HASH)
    if Xval is not None:
        info['validation'] = metrics(yval, predict(model, Xval))
    torch.save(model.state_dict(), CHECKPOINTS/f'{tag}.pt')
    return model, info


def check_record(path):
    record = json.loads(path.read_text())
    assert record['config_sha256'] == CONFIG_HASH, 'Configuration changed; use a new result directory.'
    assert record['data_sha256'] == DATA_HASH, 'Data changed; use a new result directory.'
    return record


def develop(arrays):
    choices = dict(config_sha256=CONFIG_HASH, data_sha256=DATA_HASH, variants={})
    specs = {}
    for rep in ['raw', 'pca3', 'pca80']:
        spec, X, retained = preprocessing(arrays['X_train'], rep)
        specs[rep] = (spec, X, retained)
        np.savez(CHECKPOINTS/f'development_{rep}_preprocessing.npz', **spec)
    rawspec, X, _ = specs['raw']; Xval = transform(arrays['X_validation'], rawspec)
    baseline_rows = []
    for alpha in CFG['ridge_alphas']:
        ridge = Ridge(alpha=alpha).fit(X, arrays['y_train'])
        baseline_rows.append(dict(alpha=alpha, **metrics(arrays['y_validation'], ridge.predict(Xval))))
    choices['ridge_alpha'] = min(baseline_rows, key=lambda d:d['mae_kt'])['alpha']
    pd.DataFrame(baseline_rows).to_csv(RESULTS/'ridge_validation.csv', index=False)
    for variant in CFG['models']:
        spec, X, retained = specs[variant['representation']]
        Xval = transform(arrays['X_validation'], spec)
        for seed in variant['seeds']:
            tag = f'development_{variant["name"]}_seed{seed}'
            path = RESULTS/f'{tag}.json'
            if path.exists() and (CHECKPOINTS/f'{tag}.pt').exists():
                record = check_record(path)
            else:
                _, record = train(X, arrays['y_train'], variant, seed, tag, Xval, arrays['y_validation'])
                record.update(model=variant['name'], seed=seed, retained_variance=retained)
                path.write_text(json.dumps(record, indent=2))
            choices['variants'][f'{variant["name"]}_seed{seed}'] = record
            print(f'Locked {variant["name"]} seed={seed}: {record["selected_epochs"]} epochs', flush=True)
    (RESULTS/'selection_lock.json').write_text(json.dumps(choices, indent=2))


def final_fit(arrays):
    lock = check_record(RESULTS/'selection_lock.json')
    meta = pd.read_csv(ROOT/'data/processed/test_metadata.csv')
    predictions = meta.copy()
    specs, rows = {}, []
    for rep in ['raw', 'pca3', 'pca80']:
        spec, X, retained = preprocessing(arrays['X_refit'], rep)
        specs[rep] = (spec, X, retained)
        np.savez(CHECKPOINTS/f'final_{rep}_preprocessing.npz', **spec)
    spec, X, _ = specs['raw']; Xtest = transform(arrays['X_test'], spec)
    ridge = Ridge(alpha=lock['ridge_alpha']).fit(X, arrays['y_refit'])
    predictions['persistence'] = 0.0
    predictions['ridge'] = ridge.predict(Xtest)
    np.savez(CHECKPOINTS/'ridge.npz', coef=ridge.coef_, intercept=ridge.intercept_)
    for variant in CFG['models']:
        spec, X, retained = specs[variant['representation']]
        Xtest = transform(arrays['X_test'], spec)
        seed_columns = []
        for seed in variant['seeds']:
            key = f'{variant["name"]}_seed{seed}'; tag = 'final_'+key
            path = RESULTS/f'{tag}.json'
            if path.exists() and (CHECKPOINTS/f'{tag}.pt').exists():
                record = check_record(path)
                assert record['selected_epochs'] == lock['variants'][key]['selected_epochs'], (
                    'Validation epoch selection changed; use a fresh results directory for the final refit.')
                model = make_model(X.shape[1], variant['width'])
                model.load_state_dict(torch.load(CHECKPOINTS/f'{tag}.pt', map_location='cpu', weights_only=True))
            else:
                model, record = train(X, arrays['y_refit'], variant, seed, tag,
                                      fixed_epochs=lock['variants'][key]['selected_epochs'])
                record.update(model=variant['name'], seed=seed, retained_variance=retained)
                path.write_text(json.dumps(record, indent=2))
            predictions[key] = predict(model, Xtest); seed_columns.append(key)
            rows.append(record)
        predictions[variant['name']] = predictions[seed_columns].mean(axis=1)
    predictions.to_csv(RESULTS/'test_predictions.csv', index=False)
    pd.DataFrame(rows).to_csv(RESULTS/'model_resources.csv', index=False)
    score_rows = []
    prediction_columns = ['persistence','ridge'] + [c for c in predictions if c not in meta.columns and c not in ['persistence','ridge']]
    for group, d in [('all',predictions)] + [(str(year),d) for year,d in predictions.groupby('year')]:
        for column in prediction_columns:
            score_rows.append(dict(period=group, model=column, rows=len(d),
                                  **metrics(d.dvs24.to_numpy(), d[column].to_numpy())))
    pd.DataFrame(score_rows).to_csv(RESULTS/'test_metrics.csv', index=False)
    print(pd.DataFrame(score_rows).query('period == "all"').to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('phase', choices=['develop','final','all'])
    args = parser.parse_args()
    CHECKPOINTS.mkdir(parents=True, exist_ok=True); HISTORIES.mkdir(exist_ok=True)
    versions = dict(python=platform.python_version(), machine=platform.machine(), device='cpu', threads=4)
    for name in ['torch','numpy','pandas','scikit-learn','scipy']:
        versions[name] = importlib.metadata.version(name)
    (RESULTS/'runtime.json').write_text(json.dumps(versions, indent=2))
    with np.load(ROOT/'data/processed/splits.npz', allow_pickle=False) as source:
        arrays = {k:source[k] for k in source.files if k != 'features'}
    if args.phase in ['develop','all']: develop(arrays)
    if args.phase in ['final','all']: final_fit(arrays)


if __name__ == '__main__':
    main()
