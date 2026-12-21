"""Check pinned public inputs. Only --fetch retrieves any missing reference files."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import tempfile

from study_paths import FIG, RAW8


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def check(fetch=False):
    manifest=json.loads((FIG/'provenance/public_sources.json').read_text())
    RAW8.mkdir(exist_ok=True)
    for filename,info in manifest.items():
        subset = 'filtered_sha256' in info
        saved = RAW8/('ENCODE_CTCF.hg38.bed' if subset else filename)
        desired = info.get('filtered_sha256',info['sha256'])
        if not saved.exists() and fetch:
            import requests
            with tempfile.TemporaryDirectory(dir=RAW8) as work:
                tmp=Path(work)/filename
                with requests.get(info['url'],timeout=(30,240),stream=True) as res:
                    res.raise_for_status()
                    with tmp.open('wb') as out:
                        for chunk in res.iter_content(1<<20):
                            out.write(chunk)
                if digest(tmp)!=info['sha256']:
                    raise ValueError(f'Reference changed since the recorded snapshot: {filename}')
                if subset:
                    with gzip.open(tmp,'rb') as bed, (tmp.parent/saved.name).open('wb') as out:
                        for line in bed:
                            if line.split(b'\t',4)[3]==b'CTCF':
                                out.write(line)
                    tmp=tmp.parent/saved.name
                assert digest(tmp)==desired
                tmp.replace(saved)
        if not saved.exists() or digest(saved)!=desired:
            raise ValueError(f'Missing or changed source: {saved}')
    print(f'Public inputs verified ({len(manifest)})')


if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('--fetch',action='store_true')
    check(arg.parse_args().fetch)
