"""Local historical forecast explorer using the actual fitted neural networks."""
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs
import numpy as np
import pandas as pd
import torch
from train_models import ROOT, CFG, CHECKPOINTS, make_model, transform, predict


class ForecastEngine:
    def __init__(self):
        torch.set_num_threads(4)
        self.meta = pd.read_csv(ROOT/'data/processed/test_metadata.csv')
        self.X = np.load(ROOT/'data/processed/splits.npz', allow_pickle=False)['X_test']
        self.specs, self.networks = {}, {}
        for variant in CFG['models']:
            rep, name = variant['representation'], variant['name']
            if rep not in self.specs:
                with np.load(CHECKPOINTS/f'final_{rep}_preprocessing.npz', allow_pickle=False) as f:
                    self.specs[rep] = {k:f[k] for k in f.files}
            networks = []
            for seed in variant['seeds']:
                net = make_model(len(self.specs[rep]['components']), variant['width'])
                net.load_state_dict(torch.load(CHECKPOINTS/f'final_{name}_seed{seed}.pt',
                                               map_location='cpu', weights_only=True))
                net.eval(); networks.append(net)
            self.networks[name] = networks
        with np.load(CHECKPOINTS/'ridge.npz', allow_pickle=False) as f:
            self.ridge = {k:f[k] for k in f.files}

    def forecast(self, index):
        if index < 0 or index >= len(self.meta):
            raise ValueError('Unknown initialization case')
        X = self.X[index:index+1]
        transformed = {rep:transform(X, spec) for rep,spec in self.specs.items()}
        values = {'persistence':0.0, 'ridge':float((transformed['raw'] @ self.ridge['coef'] + self.ridge['intercept']).item())}
        for variant in CFG['models']:
            name, rep = variant['name'], variant['representation']
            values[name] = float(np.mean([predict(m, transformed[rep])[0] for m in self.networks[name]]))
        row = self.meta.iloc[index]
        # Observations are returned for display only, after all forward passes finish.
        return dict(index=index, event_id=row.event_id, storm_id=row.storm_id, time=row.time,
                    observed=float(row.dvs24), predictions=values)

    def catalogue(self):
        return [dict(index=int(i), storm_id=r.storm_id, time=r.time)
                for i,r in self.meta.iterrows()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8766)
    parser.add_argument('--check', action='store_true', help='Verify inference against saved evaluation predictions')
    args = parser.parse_args()
    engine = ForecastEngine()
    if args.check:
        saved = pd.read_csv(ROOT/'results/test_predictions.csv')
        worst = 0.0
        for i in np.linspace(0, len(saved)-1, 12).astype(int):
            for name,value in engine.forecast(int(i))['predictions'].items():
                worst = max(worst, abs(value-saved.iloc[i][name]))
        assert worst < 2e-4, f'Inference parity failed: {worst}'
        print(json.dumps(dict(cases_checked=12, models_checked=6, maximum_difference_kt=worst)))
        return

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            parsed = urlparse(self.path)
            try:
                if parsed.path == '/':
                    body = (Path(__file__).with_name('demo.html')).read_bytes()
                    mime = 'text/html; charset=utf-8'
                elif parsed.path == '/api/cases':
                    body = json.dumps(engine.catalogue()).encode(); mime = 'application/json'
                elif parsed.path == '/api/predict':
                    index = int(parse_qs(parsed.query)['index'][0])
                    body = json.dumps(engine.forecast(index)).encode(); mime = 'application/json'
                else:
                    self.send_error(404); return
            except (ValueError, KeyError, IndexError):
                self.send_error(400, 'Invalid case selection'); return
            self.send_response(200); self.send_header('Content-Type', mime)
            self.send_header('Content-Length', str(len(body))); self.end_headers(); self.wfile.write(body)

    server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    print(f'Historical forecast explorer: http://127.0.0.1:{args.port}', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


if __name__ == '__main__':
    main()
