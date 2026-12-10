"""Build audited, disjoint time splits from the archived author data."""
from pathlib import Path
import ast
import hashlib
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
META = ['name', 'year', 'month', 'day', 'hour', 'lat', 'lon', 'basin', 'type']


def feature_names():
    tree = ast.parse((ROOT / 'references/upstream_utils.py').read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'hand_features' for t in node.targets):
            features = ast.literal_eval(node.value)
            assert len(features) == 121 and len(set(features)) == 121
            assert 'dvs24' not in features
            return features
    raise ValueError('Upstream feature declaration not found')


def prepare():
    features = feature_names()
    cfg = json.loads((ROOT / 'config/experiment.json').read_text())
    manifest = json.loads((ROOT / 'data/source_manifest.json').read_text())
    frames, audits = [], []
    for record in manifest['sources']:
        path = ROOT / record['file']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == record['sha256']
        d = pd.read_csv(path, usecols=lambda c: c in features + META + ['dvs24'])
        assert set(features + META + ['dvs24']).issubset(d.columns)
        d['source_file'] = path.name
        d['time'] = pd.to_datetime(d[['year', 'month', 'day', 'hour']], utc=True)
        d['storm_id'] = d.basin.astype(str) + ':' + d.name.astype(str) + ':' + d.year.astype(str)
        d['event_id'] = d.storm_id + ':' + d.time.dt.strftime('%Y%m%d%H')
        assert d.hour.mod(6).eq(0).all()
        assert not d['event_id'].duplicated().any(), f'Within-source duplicate: {path}'
        assert np.isfinite(d.dvs24).all()
        provided_nan_count = int(d[features].isna().sum().sum())
        bad_dtl = d['DTL_t24'].eq(-999)
        d.loc[bad_dtl, 'DTL_t24'] = np.nan
        audits.append(dict(file=path.name, rows=len(d), years=sorted(d.year.unique().tolist()),
                           basins=sorted(d.basin.unique().tolist()),
                           missing_dtl_sentinel_count=int(bad_dtl.sum()),
                           provided_feature_nan_count=provided_nan_count,
                           cleaned_feature_nan_count=int(d[features].isna().sum().sum())))
        frames.append(d)
    all_data = pd.concat(frames, ignore_index=True)
    # Reanalysis and operational versions are allowed within training, but
    # identical copies of an operational event across annual files are not.
    keys = ['type', 'event_id']
    repeated = all_data[all_data.duplicated(keys, keep=False)]
    for _, group in repeated.groupby(keys):
        values = group[features + ['dvs24']].to_numpy(dtype=float)
        assert np.allclose(values, values[0], equal_nan=True), 'Conflicting source duplicates'
    duplicates_removed = int(all_data.duplicated(keys).sum())
    all_data = all_data.drop_duplicates(keys).sort_values(['time', 'storm_id', 'type']).reset_index(drop=True)
    splits = {
        'train': all_data[all_data.year.le(cfg['development_train_end'])],
        'validation': all_data[all_data.year.isin(cfg['validation_years']) & all_data.type.eq('opr') & all_data.basin.eq('AL')],
        'refit': all_data[all_data.year.le(cfg['refit_train_end'])],
        'test': all_data[all_data.year.isin(cfg['test_years']) & all_data.type.eq('opr') & all_data.basin.eq('AL')],
    }
    for a, b in [('train', 'validation'), ('train', 'test'), ('validation', 'test'), ('refit', 'test')]:
        assert not set(splits[a].event_id) & set(splits[b].event_id)
        assert not set(splits[a].storm_id) & set(splits[b].storm_id)
    output = ROOT / 'data/processed'; output.mkdir(parents=True, exist_ok=True)
    result_dir = ROOT / 'results'; result_dir.mkdir(exist_ok=True)
    split_records, data = [], {}
    for name, frame in splits.items():
        assert len(frame) > 0
        data[f'X_{name}'] = frame[features].to_numpy(dtype=np.float32)
        data[f'y_{name}'] = frame.dvs24.to_numpy(dtype=np.float32)
        meta = frame[META + ['time', 'storm_id', 'event_id', 'source_file', 'dvs24']]
        meta.to_csv(output / f'{name}_metadata.csv', index=False)
        split_records.append(dict(split=name, rows=len(frame), storms=frame.storm_id.nunique(),
            start_year=int(frame.year.min()), end_year=int(frame.year.max()),
            reanalysis_rows=int(frame.type.eq('rea').sum()),operational_rows=int(frame.type.eq('opr').sum())))
    data['features'] = np.asarray(features)
    np.savez_compressed(output / 'splits.npz', **data)
    pd.DataFrame(split_records).to_csv(result_dir / 'split_summary.csv', index=False)
    pd.DataFrame(dict(feature=features, training_missing_fraction=np.isnan(data['X_train']).mean(axis=0),
                      training_min=np.nanmin(data['X_train'],axis=0),training_max=np.nanmax(data['X_train'],axis=0)
                      )).to_csv(result_dir / 'feature_audit.csv', index=False)
    (ROOT / 'config/features.json').write_text(json.dumps(features, indent=2))
    audit = dict(protocol_version=cfg['protocol_version'],source_audits=audits,
        exact_operational_duplicates_removed=duplicates_removed,
        cleaned_test_rows=len(splits['test']),
        year_counts=splits['test'].year.value_counts().sort_index().to_dict(),
        split_overlap_checks_passed=True,
        source_preprocessing='All feature columns were already filled in the archived tables; upstream filling cannot be reversed. Our only explicit sentinel conversion is DTL_t24=-999 to NaN.',
        cohort='All unique archived Atlantic operational test cases, including invest-numbered identifiers; not the paper matched 828-case subset.',
        target_units='knots; supplied dvs24 values retained without rounding',
        split_npz_sha256=hashlib.sha256((output/'splits.npz').read_bytes()).hexdigest())
    (result_dir / 'data_audit.json').write_text(json.dumps(audit, indent=2))
    print(pd.DataFrame(split_records).to_string(index=False))
    print(f'Removed {duplicates_removed} exact cross-file duplicate; no split overlap.')


if __name__ == '__main__':
    prepare()
