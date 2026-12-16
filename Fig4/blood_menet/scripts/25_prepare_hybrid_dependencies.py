#!/usr/bin/env python3
"""Fetch pinned TAPE sources and install the small QP dependencies in a local target."""
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import urllib.request

ROOT=Path(__file__).resolve().parents[1]/'hybrid_20261124/vendor'
COMMIT='8ffb2f4600e1cbc689c6b1b1f428e1ddac773c6e'
BLOBS={'model.py':'36ab6133e58621271e7829ea00e8ea6f4295c559',
       'train.py':'2d58f435e87652f251dfb776484905c97c76a01c',
       'deconvolution.py':'da1de3550cafa952c2472427346913eaeeb4184d',
       'LICENSE':'f288702d2fa16d3cdf0035b15a9fcbc552cd88e7'}
PACKAGES={'qpth':'0.0.18','cvxpy':'1.6.5','clarabel':'0.11.1','osqp':'1.0.4','scs':'3.2.8'}

def main():
    source=ROOT/'TAPE';source.mkdir(parents=True,exist_ok=True);records=[]
    for name,expected in BLOBS.items():
        path=source/name
        if path.exists():data=path.read_bytes()
        else:
            remote=name if name=='LICENSE' else 'TAPE/'+name
            url=f'https://raw.githubusercontent.com/poseidonchan/TAPE/{COMMIT}/{remote}'
            with urllib.request.urlopen(url,timeout=90) as response:data=response.read()
        blob=hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
        if blob!=expected:raise ValueError('TAPE source differs from pinned commit: '+name)
        if not path.exists():path.write_bytes(data)
        records.append(dict(path=name,git_blob_sha=blob,sha256=hashlib.sha256(data).hexdigest(),bytes=len(data)))
    provenance=dict(repository='https://github.com/poseidonchan/TAPE',commit=COMMIT,license='GPL-3.0',files=records)
    (source/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    target=ROOT/'python';sys.path.insert(0,str(target))
    installed={d.metadata['Name'].lower():d.version for d in importlib.metadata.distributions(path=[str(target)])}
    missing=[f'{p}=={v}' for p,v in PACKAGES.items() if installed.get(p)!=v]
    if missing:
        subprocess.run([sys.executable,'-m','pip','install','--no-deps','--no-build-isolation','--target',str(target),*missing],check=True)
    from qpth.qp import QPFunction
    import torch,numpy,scipy
    (ROOT/'environment.json').write_text(json.dumps(dict(python=sys.version,torch=torch.__version__,numpy=numpy.__version__,
               scipy=scipy.__version__,isolated_dependencies=PACKAGES,base_environment_unchanged=True),indent=2)+'\n')
    print('Pinned TAPE sources and QP dependencies are ready.')

if __name__=='__main__':main()
