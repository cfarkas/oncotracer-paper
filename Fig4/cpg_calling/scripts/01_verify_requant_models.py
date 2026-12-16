#!/usr/bin/env python3
"""Verify completed pore-model preparation without rewriting immutable models."""
import hashlib,json
from pathlib import Path
BASE=Path(__file__).resolve().parents[1]

def check(path,expected):
    h=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(8388608),b''):h.update(block)
    if h.hexdigest()!=expected:raise ValueError('Changed prepared pore-model asset '+str(path))


def main():
    record=json.loads((BASE/'raw_data/requant/models/provenance.json').read_text())
    for path_key,hash_key in [('script','script_sha256'),('requant_script','requant_script_sha256'),
                              ('official_replaced','official_replaced_sha256'),('normalized_replaced','normalized_replaced_sha256')]:
        check(record[path_key],record[hash_key])
    for item in record['exports']:
        check(item['source'],item['source_sha256']);check(item['output'],item['sha256'])
    if record['validated_rows']!=5**9 or record['genomic_CpG_imputation']:raise ValueError('Unexpected ReQuant scope')
    print('Verified native and ReQuant R10.4.1 pore models without modification.',flush=True)


if __name__=='__main__':main()
