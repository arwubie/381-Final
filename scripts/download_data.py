"""Download the pinned real-data sample. No authentication is required."""
from pathlib import Path
import hashlib
import json
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]


def download():
    manifest = json.loads((ROOT/'data/manifest.json').read_text())
    for entry in manifest['files']:
        target = ROOT/'data/raw'/entry['path'].replace('/', '_')
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == entry['sha256']:
            print('Verified', target.name)
            continue
        temporary = target.with_suffix('.download')
        print('Downloading', entry['url'])
        with urlopen(entry['url'], timeout=120) as response, temporary.open('wb') as output:
            while True:
                chunk = response.read(1024*1024)
                if not chunk:
                    break
                output.write(chunk)
        if hashlib.sha256(temporary.read_bytes()).hexdigest() != entry['sha256']:
            raise ValueError('Checksum mismatch: ' + target.name)
        temporary.replace(target)


if __name__ == '__main__':
    download()
