"""Package the recorded final models and processed arrays for reproducible inference."""
from pathlib import Path
import hashlib
import json
import zipfile

ROOT=Path(__file__).resolve().parents[1]


def main():
    checkpoints=ROOT/'results/checkpoints'
    files=sorted(list(checkpoints.glob('final_*.pt')) + list(checkpoints.glob('final_*_preprocessing.npz'))
                 + [checkpoints/'ridge.npz'] + list((ROOT/'data/processed').glob('*')))
    assert len(list(checkpoints.glob('final_*.pt'))) == 10
    assert all(p.is_file() for p in files)
    bundle=ROOT/'results/model_bundle.zip'
    records=[]
    with zipfile.ZipFile(bundle,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in files:
            name=p.relative_to(ROOT).as_posix(); data=p.read_bytes()
            # Fixed archive timestamps make the package reproducible.
            info=zipfile.ZipInfo(name,date_time=(2026,12,1,0,0,0)); info.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(info,data)
            records.append(dict(path=name,bytes=len(data),sha256=hashlib.sha256(data).hexdigest()))
    manifest=dict(release='dl-v1.0.0',
        url='https://github.com/Kimberly-Huang/florida-hurricane-window-risk/releases/download/dl-v1.0.0/model_bundle.zip',
        bytes=bundle.stat().st_size,sha256=hashlib.sha256(bundle.read_bytes()).hexdigest(),files=records,
        attribution='Derived data: Xu et al. (2021), Zenodo 10.5281/zenodo.4784610, CC BY 4.0. New model implementation: MIT.',
        purpose='Recorded final models and processed arrays; no development checkpoints or raw source tables.')
    (ROOT/'results/model_bundle_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(f'{len(files)} files; {bundle.stat().st_size/1e6:.1f} MB; SHA256 {manifest["sha256"]}')


if __name__ == '__main__':
    main()
