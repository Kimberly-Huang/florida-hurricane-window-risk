"""Export frozen model parameters and historical inputs for browser inference.

No training, threshold tuning, or primary-result modification occurs here.
Binary arrays are little-endian, row-major; the browser applies the saved
training-only imputation and scaling before evaluating the three networks.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from train_models import ROOT, CHECKPOINTS

OUT = ROOT / 'site/public/assets'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(name, value):
    (OUT / name).write_text(json.dumps(value, separators=(',', ':'), allow_nan=False) + '\n')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = np.load(ROOT / 'data/processed/splits.npz', allow_pickle=False)
    meta = pd.read_csv(ROOT / 'data/processed/test_metadata.csv')
    saved = pd.read_csv(ROOT / 'results/test_predictions.csv')
    assert np.array_equal(meta.event_id, saved.event_id)
    before = digest(ROOT / 'results/test_predictions.csv')
    spec = np.load(CHECKPOINTS / 'final_raw_preprocessing.npz', allow_pickle=False)
    assert np.array_equal(spec['components'], np.eye(121))
    assert np.array_equal(spec['center'], np.zeros(121))
    features = list(data['features'])
    assert len(features) == 121 and features[0] == 'vs0'
    model = {'architecture': [121, 128, 128, 1], 'activations': ['sigmoid', 'relu', 'linear'],
             'mean': spec['mean'].tolist(), 'scale': spec['scale'].tolist(),
             'features': features, 'members': [], 'weights_dtype': 'float32-le',
             'inputs_dtype': 'float64-le', 'checkpoints': {}}
    blocks = []; offset = 0
    for seed in [7, 23, 42]:
        path = CHECKPOINTS / f'final_compact_raw_seed{seed}.pt'
        state = torch.load(path, map_location='cpu', weights_only=True)
        layers = []
        for layer in ['0', '2', '4']:
            weight = state[f'{layer}.weight'].numpy().astype('<f4')
            bias = state[f'{layer}.bias'].numpy().astype('<f4')
            layers.append({'rows': weight.shape[0], 'cols': weight.shape[1],
                           'weight_offset': offset, 'bias_offset': offset + weight.size})
            blocks.extend([weight.ravel(), bias.ravel()]); offset += weight.size + bias.size
        model['members'].append({'seed': seed, 'layers': layers})
        model['checkpoints'][path.name] = digest(path)
    np.concatenate(blocks).astype('<f4').tofile(OUT / 'weights.bin')
    data['X_test'].astype('<f8').tofile(OUT / 'inputs.bin')
    ridge = np.load(CHECKPOINTS / 'ridge.npz', allow_pickle=False)
    model['ridge'] = {'coef': ridge['coef'].ravel().tolist(), 'intercept': float(ridge['intercept'].item())}
    write_json('model.json', model)

    name_path = ROOT / 'references/storm_names.json'
    name_source = json.loads(name_path.read_text())
    names = name_source['names']
    cases = []
    for i, row in meta.iterrows():
        code = row['name']; invest = int(code[2:4]) >= 80
        name = names.get(code, code)
        if invest: name = f'Invest {code[2:4]}'
        if name == 'Unnamed': name = f'Storm {code[2:4]}'
        cases.append({'index': int(i), 'event_id': row.event_id, 'storm_id': row.storm_id,
                      'name': name, 'year': int(row.year), 'invest': invest,
                      'time': pd.Timestamp(row.time).isoformat(),
                      'initial_kt': float(data['X_test'][i, 0]),
                      'lat': float(row.lat), 'lon': float((row.lon + 180) % 360 - 180)})
    write_json('cases.json', cases)
    write_json('observations.json', data['y_test'].astype(float).tolist())

    screen = pd.read_csv(ROOT / 'results/practical/screening_metrics.csv')
    test = screen[screen.period == 'test_2019_2020']
    metrics = pd.read_csv(ROOT / 'results/test_metrics.csv')
    keep = ['persistence', 'ridge', 'paper_mlp', 'compact_raw', 'compact_pca3', 'compact_pca80']
    all_metrics = metrics[(metrics.period == 'all') & metrics.model.isin(keep)]
    errors = np.abs(saved.compact_raw - saved.dvs24)
    histogram = [int((errors <= 5).sum()), int(((errors > 5) & (errors <= 10)).sum()),
                 int(((errors > 10) & (errors <= 20)).sum()), int((errors > 20).sum())]
    write_json('evidence.json', {'test_cases': len(meta), 'metrics': all_metrics.to_dict('records'),
               'error_bins': histogram, 'error_labels': ['0–5 kt', '>5–10 kt', '>10–20 kt', '>20 kt'],
               'screening': test.to_dict('records'),
               'screening_intervals': pd.read_csv(ROOT / 'results/practical/screening_intervals.csv').to_dict('records'),
               'scenarios': pd.read_csv(ROOT / 'results/practical/scenario_metrics.csv').to_dict('records'),
               'case_selection': json.loads((ROOT / 'results/case_selection.json').read_text()),
               'featured': {'typical': 'AL:AL142020:2020:2020082212',
                            'challenge': 'AL:AL262020:2020:2020100512',
                            'weakening': 'AL:AL142020:2020:2020082406'}})
    # Test fixtures are not shipped: parity is checked against all saved predictions.
    tests = ROOT / 'site/tests'; tests.mkdir(exist_ok=True)
    (tests / 'expected.json').write_text(json.dumps({
        'compact': saved.compact_raw.tolist(), 'ridge': saved.ridge.tolist()}, separators=(',', ':')) + '\n')
    files = ['model.json', 'weights.bin', 'inputs.bin', 'cases.json', 'observations.json', 'evidence.json']
    write_json('manifest.json', {'schema_version': 1, 'source_prediction_sha256': before,
        'name_source_sha256': name_source['source_sha256'], 'name_source': name_source['source_file'],
        'name_table_sha256': digest(name_path),
        'dataset': 'https://doi.org/10.5281/zenodo.4784610', 'data_license': 'CC BY 4.0',
        'paper': 'https://doi.org/10.1175/WAF-D-20-0104.1', 'code_license': 'MIT',
        'files': {name: {'sha256': digest(OUT / name), 'bytes': (OUT / name).stat().st_size} for name in files}})
    assert before == digest(ROOT / 'results/test_predictions.csv')
    print(json.dumps({'cases': len(cases), 'parameters': offset,
                      'asset_bytes': sum((OUT / name).stat().st_size for name in files)}))


if __name__ == '__main__':
    main()
