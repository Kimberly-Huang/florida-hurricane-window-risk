"""Acquire the published 24-hour source tables and verify archive checksums."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import subprocess

ROOT = Path(__file__).resolve().parents[1]
FILES = [
    'NOAA_reanalysis_vars_global_w_dvs24.csv',
    'NOAA_operational_vars_global_w_dvs24.csv',
    'NOAA_operational_vars_global_wLabels_fill_na_Y2019.csv',
    'NOAA_operational_vars_global_wLabels_fill_na_Y2020.csv',
]


def fetch(record):
    path = ROOT / 'data/raw' / record['key']
    path.parent.mkdir(parents=True, exist_ok=True)
    url = record['links']['self']
    if not path.exists():
        part = path.with_suffix('.csv.part')
        subprocess.run(['curl', '-sSL', '--fail', '--retry', '2', '--connect-timeout', '20',
                        '--max-time', '600', url, '-o', str(part)], check=True)
        assert part.stat().st_size == record['size'], f'Unexpected size: {path.name}'
        digest = hashlib.md5(part.read_bytes()).hexdigest()
        assert record['checksum'] == f'md5:{digest}', f'Archive checksum mismatch: {path.name}'
        part.replace(path)
    raw = path.read_bytes()
    assert record['checksum'] == 'md5:' + hashlib.md5(raw).hexdigest()
    print(f'Verified {path.name}: {len(raw):,} bytes', flush=True)
    return dict(file=str(path.relative_to(ROOT)), url=url, bytes=len(raw),
                archive_checksum=record['checksum'], sha256=hashlib.sha256(raw).hexdigest())


def main():
    metadata = json.loads((ROOT / 'references/zenodo_record.json').read_text())
    records = {r['key']: r for r in metadata['files']}
    with ThreadPoolExecutor(max_workers=4) as pool:
        sources = list(pool.map(fetch, [records[name] for name in FILES]))
    manifest = dict(dataset_doi='10.5281/zenodo.4784610', version=1,
                    license=metadata['metadata'].get('license'), sources=sources)
    (ROOT / 'data/source_manifest.json').write_text(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
