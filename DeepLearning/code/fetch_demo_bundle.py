"""Download, verify, and install the published inference bundle without overwrites."""
from pathlib import Path
import hashlib
import json
import subprocess
import zipfile

ROOT=Path(__file__).resolve().parents[1]


def install_bundle(bundle, manifest, root=ROOT):
    assert hashlib.sha256(bundle.read_bytes()).hexdigest() == manifest['sha256'], 'Bundle checksum mismatch'
    expected={r['path']:r for r in manifest['files']}
    with zipfile.ZipFile(bundle) as archive:
        assert len(archive.namelist()) == len(expected)
        assert set(archive.namelist()) == set(expected), 'Unexpected bundle contents'
        # Validate all names, bytes, and existing destinations before writing anything.
        for name, record in expected.items():
            dest=root/name
            assert dest.resolve().is_relative_to(root.resolve()), 'Unsafe archive path'
            data=archive.read(name)
            assert len(data) == record['bytes']
            assert hashlib.sha256(data).hexdigest() == record['sha256'], f'File checksum mismatch: {name}'
            if dest.exists():
                assert hashlib.sha256(dest.read_bytes()).hexdigest() == record['sha256'], f'Refusing to overwrite a different local file: {name}'
        for name in expected:
            dest=root/name
            if not dest.exists():
                dest.parent.mkdir(parents=True,exist_ok=True); dest.write_bytes(archive.read(name))
    print(f'Verified {len(expected)} bundle files. Run: python code/demo.py --check')


def main():
    manifest=json.loads((ROOT/'results/model_bundle_manifest.json').read_text())
    bundle=ROOT/'results/model_bundle.zip'
    if not bundle.exists():
        part=bundle.with_suffix('.zip.part')
        subprocess.run(['curl','-sSL','--fail','--retry','2','--connect-timeout','20','--max-time','600',
                        manifest['url'],'-o',str(part)],check=True)
        assert hashlib.sha256(part.read_bytes()).hexdigest() == manifest['sha256'], 'Download checksum mismatch'
        part.replace(bundle)
    install_bundle(bundle,manifest)


if __name__ == '__main__':
    main()
