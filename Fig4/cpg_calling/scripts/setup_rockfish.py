#!/usr/bin/env python3
"""Install the pinned R10.4.1 Rockfish caller without changing shared environments.

A private venv reads the existing Figure 4 Python/torch installation; missing or
incompatible Rockfish dependencies are installed only in that private venv.
Pinned source and model downloads are checksum-verified. No clinical data are
read or transmitted by this setup script.
"""
from __future__ import annotations
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import urllib.request

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'Fig4/cpg_calling/tools/rockfish'
COMMIT = 'a9fb2ce122edd9654cd5789b84b38bde1de8f185'
SOURCE_SHA = '551a9bce6712b3b5d044f1c9604e3a9d2c82eb5e588e0f3dfd239b7dcc79f3e6'
MODEL_SHA = 'b1e1e864cbd3d58b49731b81d8a972db0d90b05578f25a9e9ce7f00728d66795'
MODEL_ID = '1yD7zAq58uj2_lRb53Wu6TT4tt1hAw4sj'
REQUIREMENTS = ['setuptools==75.8.2', 'lightning==2.5.1', 'pytorch-lightning==2.5.1',
    'jsonargparse[signatures]==4.38.0', 'mappy==2.28', 'ont-fast5-api==4.1.3',
    'gdown==5.2.0', 'pod5==0.3.23', 'polars==0.19.19', 'wandb==0.19.9',
    'einops==0.8.1', 'numpy==1.26.4', 'pysam==0.22.1', 'torchmetrics==1.9.0']


def digest(path):
    h = hashlib.sha256()
    with open(path,'rb') as f:
        for part in iter(lambda:f.read(8*1024*1024),b''):h.update(part)
    return h.hexdigest()


def checked(path, expected):
    actual = digest(path)
    if actual != expected:
        raise RuntimeError(f'Checksum mismatch for {path}: {actual} != {expected}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-python',type=Path,default=ROOT/'Fig4/env/bin/python')
    parser.add_argument('--verify-only',action='store_true')
    args = parser.parse_args()
    BASE.mkdir(parents=True,exist_ok=True)
    env = dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
               PYTHONDONTWRITEBYTECODE='1',WANDB_MODE='disabled',MPLBACKEND='Agg',
               PIP_CACHE_DIR=str(BASE/'cache/pip'),XDG_CACHE_HOME=str(BASE/'cache'))
    archive=BASE/f'source-{COMMIT}.tar.gz'
    source_url=f'https://codeload.github.com/lbcb-sci/rockfish/tar.gz/{COMMIT}'
    model=BASE/'models/rf_5kHz.ckpt'
    python=BASE/'env/bin/python'
    source=BASE/'source'
    commands=[]
    def run(command, **kwargs):
        commands.append([str(s) for s in command])
        return subprocess.run(command,check=True,env=env,**kwargs)
    if not args.verify_only:
        if not archive.exists():
            temporary=archive.with_suffix('.part')
            urllib.request.urlretrieve(source_url,temporary)
            checked(temporary,SOURCE_SHA)
            temporary.replace(archive)
        checked(archive,SOURCE_SHA)
        if not source.exists():
            source.mkdir()
            with tarfile.open(archive) as tar:
                for member in tar.getmembers():
                    components=Path(member.name).parts
                    if len(components)<2:continue
                    member.name=str(Path(*components[1:]))
                    tar.extract(member,source,filter='data')
        if not python.exists():
            run([str(args.base_python),'-m','venv','--system-site-packages',str(BASE/'env')])
        run([str(python),'-m','pip','install','--disable-pip-version-check','--no-input',*REQUIREMENTS])
        torch_version=run([str(python),'-c','import torch;print(torch.__version__)'],capture_output=True,text=True).stdout.strip()
        if torch_version != '2.6.0+cu124':
            run([str(python),'-m','pip','install','--disable-pip-version-check','--no-input',
                 '--index-url','https://download.pytorch.org/whl/cu124','torch==2.6.0+cu124'])
        run([str(python),'-m','pip','install','--disable-pip-version-check','--no-input','--no-deps',
             '--index-url','https://download.pytorch.org/whl/cu124',
             'torchvision==0.21.0+cu124','torchaudio==2.6.0+cu124'])
        run([str(python),'-m','pip','install','--disable-pip-version-check','--no-input','--no-deps',str(source)])
        model.parent.mkdir(exist_ok=True)
        if not model.exists():
            temporary=model.with_suffix('.part')
            # Public publisher-owned model; disable cookie persistence.
            code='import gdown,sys;gdown.download(id=sys.argv[1],output=sys.argv[2],use_cookies=False)'
            run([str(python),'-c',code,MODEL_ID,str(temporary)])
            checked(temporary,MODEL_SHA)
            temporary.replace(model)
    checked(archive,SOURCE_SHA)
    checked(model,MODEL_SHA)
    run([str(python),'-m','rockfish','inference','--help'],capture_output=True,text=True)
    code='''import json,torch,pod5,pysam,numpy,lightning,torchvision,torchaudio
from rockfish.model.inference import load_model
model,block=load_model(__import__('sys').argv[1],'cpu',None)
model.eval()
with torch.inference_mode():
 output=model(torch.zeros(2,62,block),torch.ones(2,31,dtype=torch.long),torch.tensor([62,62])).sigmoid()
print(json.dumps(dict(torch=torch.__version__,torch_path=torch.__file__,cuda_runtime=torch.version.cuda,cuda_available=torch.cuda.is_available(),torchvision=torchvision.__version__,torchaudio=torchaudio.__version__,pod5=pod5.__version__,pysam=pysam.__version__,numpy=numpy.__version__,lightning=lightning.__version__,model_block_size=block,model_parameters=sum(p.numel() for p in model.parameters()),synthetic_smoke_probabilities=output.tolist())))'''
    result=run([str(python),'-c',code,str(model)],capture_output=True,text=True)
    runtime=json.loads(result.stdout.strip().splitlines()[-1])
    run([str(python),str(ROOT/'Fig4/cpg_calling/scripts/rockfish_selftest.py')])
    for local in [False,True]:
        output=BASE/('requirements-installed-local.txt' if local else 'requirements-runtime-all.txt')
        command=[str(python),'-m','pip','freeze']+(['--local'] if local else [])
        output.write_text(run(command,capture_output=True,text=True).stdout)
    metadata={'verified_utc':dt.datetime.now(dt.timezone.utc).isoformat(),
      'source_url':source_url,'source_commit':COMMIT,'source_sha256':SOURCE_SHA,
      'model_url':f'https://drive.google.com/uc?id={MODEL_ID}','model_sha256':MODEL_SHA,
      'model_origin':'Official pinned Rockfish r10.4.1 data/download.py',
      'model_bytes':model.stat().st_size,'runtime':runtime,'commands':commands,
      'environment_policy':'Private venv with read-only base-environment inheritance; all package writes local',
      'scientific_scope':'Pretrained R10.4.1 5kHz binary 5mC CpG caller. No 5hmC separation.',
      'upstream_code_modifications':[]}
    (ROOT/'Fig4/cpg_calling/source_data/rockfish_setup.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(json.dumps(runtime,indent=2))


if __name__ == '__main__':main()
