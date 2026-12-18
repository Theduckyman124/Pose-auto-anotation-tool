"""Download only declared official artifacts atomically; retain checksums for audit."""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import requests
import yaml

# Standalone downloader container: no PyTorch, OpenCV or inference imports.
ROOT = Path(__file__).resolve().parents[1]
MODELS = yaml.safe_load((ROOT / 'configs/models.yaml').read_text())
WEIGHTS = Path(os.getenv('WEIGHTS_DIR', str(ROOT / 'weights')))

def download(name, spec):
    WEIGHTS.mkdir(parents=True,exist_ok=True)
    target = WEIGHTS/spec['checkpoint']
    manifest = WEIGHTS/(target.name+'.json')
    if target.exists() and manifest.exists():
        record = json.loads(manifest.read_text())
        digest = sha256(target)
        if digest == record['sha256']:
            print(f'{name}: cached, checksum verified',flush=True); return
        raise RuntimeError(f'Checksum mismatch: {target}')
    temporary = target.with_suffix(target.suffix+'.part')
    offset = temporary.stat().st_size if temporary.exists() else 0
    print(f'{name}: downloading {spec["url"]} (resume offset {offset})',flush=True)
    headers = {'Range': f'bytes={offset}-'} if offset else {}
    with requests.get(spec['url'],headers=headers,stream=True,timeout=(30,120)) as response:
        response.raise_for_status()
        if response.status_code == 206:
            match = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)', response.headers.get('Content-Range',''))
            if not match or int(match[1]) != offset:
                raise RuntimeError('Unexpected download range; partial file preserved')
            expected = int(match[3])
        else:
            offset = 0  # Server ignored Range: restart, never append duplicate bytes.
            expected = int(response.headers.get('content-length',0))
        size = offset
        with temporary.open('ab' if offset else 'wb') as output:
            for chunk in response.iter_content(1024**2):
                output.write(chunk); size += len(chunk)
        if expected and size != expected: raise RuntimeError('Incomplete checkpoint download')
    if size < 1024**2: raise RuntimeError('Checkpoint unexpectedly small')
    temporary.replace(target)
    manifest.write_text(json.dumps(dict(url=spec['url'],bytes=size,sha256=sha256(target)),indent=2))
    print(f'{name}: downloaded {size/1024**2:.1f} MiB',flush=True)

def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024**2),b''): digest.update(chunk)
    return digest.hexdigest()

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    catalog = {'yolov8x':MODELS['detector'],**MODELS['pose']}
    parser.add_argument('--models',nargs='+',choices=list(catalog),default=list(catalog))
    args = parser.parse_args()
    for name in args.models: download(name,catalog[name])
