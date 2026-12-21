"""Download public contact matrices for RUNX1 and PDGFRA."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
from urllib.parse import urlencode
import requests
import numpy as np
from sources import digest
from study_paths import RAW8, FIG, LOCI

SERIES={
 'RUNX1':{'CD4 T cells':[28], 'CD8 T cells':[29], 'T cells':[254],
          'ETP-ALL':[52,53,54,55], 'T-ALL':[250,251,252,253]},
 'PDGFRA':{'Astrocytes':[179], 'Glioma cell line':[41,42,215], 'Glioma tissue':[290]}}
HOME=RAW8/'comparators'
def retrieve(task):
    locus,group,idx=task
    meta=next(d for d in json.loads((RAW8/'datasets.json').read_text()) if d['id']==idx)
    assert meta['assembly']=='hg38' and meta['dataType']=='Hi-C'
    _,_,c,lo,hi=LOCI[locus]
    params=dict(x_chrom=f'chr{c}',x_start=lo,x_end=hi,y_chrom=f'chr{c}',y_start=lo,y_end=hi,
                resolution=50000,lock_resolution='true',normalization='raw',display_mode='rectangle',auto_resolution='false')
    url=f'https://3dgenome.fsm.northwestern.edu/api/data/datasets/{idx}/heatmap?'+urlencode(params)
    dest=HOME/f'{locus}_{idx}_50kb.json'
    for retry in range(3):
        try:
            payload=dest.read_bytes() if dest.is_file() else requests.get(url,timeout=50).content
            j=json.loads(payload)
            a=np.asarray(j['data'])
            assert a.shape==(56,56) and (a>=0).all() and a.sum()>0 and np.allclose(a,a.T)
            assert j['x_start']==j['y_start']==lo and j['x_end']==j['y_end']==hi
            assert j['x_chrom']==j['y_chrom']==f'chr{c}' and j['resolution']==50000
            if not dest.exists(): dest.write_bytes(payload)
            return dict(locus=locus,group=group,idx=idx,study=meta['refNo'],name=meta['name'],
                        doi=meta['doi'],file=dest.name,url=url,sha256=digest(dest))
        except Exception as error:
            if retry==2:
                print('Unavailable',idx,repr(error),flush=True)
                return
            time.sleep(2+retry*2)

if __name__=='__main__':
    HOME.mkdir(exist_ok=True)
    tasks=[(loc,group,i) for loc,sets in SERIES.items()for group,ids in sets.items()for i in ids]
    with ThreadPoolExecutor(3) as threads:
        rows=[r for r in threads.map(retrieve,tasks) if r is not None]
    path=FIG/'provenance/contact_comparators.json'
    if path.exists():
        assert json.loads(path.read_text())==rows
    elif len(rows)==len(tasks):
        path.write_text(json.dumps(rows,indent=2)+'\n')
    print(len(rows),'of',len(tasks),'matrices verified')
