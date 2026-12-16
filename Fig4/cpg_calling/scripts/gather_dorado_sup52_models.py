#!/usr/bin/env python3
"""Resolve and verify the exact SUP5.2/CpGv2 model pair without shared writes.

Existing verified shared models are preferred. If they are absent or invalid,
a verified workspace-local cache is used, downloading exact official models
there when needed. Every config/tensor is pinned by finalized calling receipts.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path,PurePosixPath
import shutil
import subprocess
import tempfile

PAPER=Path(__file__).resolve().parents[3]
BASE=PAPER/'Fig4/cpg_calling'
RAW=BASE/'raw_data/dorado_sup52'
MANIFEST=RAW/'model_manifest.json'
SHARED=PAPER.parent/'tools/dorado_models'
LOCAL=RAW/'models'
NAMES=('dna_r10.4.1_e8.2_400bps_sup@v5.2.0','dna_r10.4.1_e8.2_400bps_sup@v5.2.0_5mCG_5hmCG@v2')


def sha256(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(8*1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def identity(path):
    path=Path(path).resolve()
    return dict(path=str(path),bytes=path.stat().st_size,sha256=sha256(path))


def read_manifest():
    value=json.loads(MANIFEST.read_text())
    if tuple(model['name'] for model in value['models'])!=NAMES:raise ValueError('Unexpected pinned model pair')
    sources=[]
    for entry in value['source_receipts']:
        path=PAPER/entry['path_relative_to_paper']
        if not path.exists():
            sources.append(dict(path=str(path),status='receipt_not_bundled_pins_retained_in_manifest'))
            continue
        if path.stat().st_size!=entry['bytes'] or sha256(path)!=entry['sha256']:raise ValueError('Changed model-pin source receipt: '+str(path))
        current=json.loads(path.read_text())['inputs']['models'];lookup={}
        for item in current:
            parts=Path(item['path']).parts
            name=next((name for name in NAMES if name in parts),None)
            if name is None:continue
            relative=Path(*parts[parts.index(name)+1:]).as_posix()
            lookup[name,relative]=(item['bytes'],item['sha256'])
        expected={(model['name'],file['path']):(file['bytes'],file['sha256']) for model in value['models'] for file in model['files']}
        if lookup!=expected:raise ValueError('Manifest differs from finalized receipt model pins')
        sources.append(dict(**identity(path),status='verified'))
    return value,sources


def check_model(directory,model):
    root=Path(directory)/model['name']
    if not root.is_dir():raise FileNotFoundError('Missing model directory: '+str(root))
    files=[]
    for entry in model['files']:
        relative=PurePosixPath(entry['path'])
        if relative.is_absolute() or '..' in relative.parts:raise ValueError('Unsafe manifest path')
        path=root/str(relative)
        if not path.is_file():raise FileNotFoundError('Missing pinned model file: '+str(path))
        actual=identity(path)
        if actual['bytes']!=entry['bytes'] or actual['sha256']!=entry['sha256']:raise ValueError('Pinned model checksum mismatch: '+str(path))
        files.append(actual)
    actual_paths={path.relative_to(root).as_posix() for path in root.rglob('*') if path.is_file()}
    if actual_paths!={entry['path'] for entry in model['files']}:raise ValueError('Unexpected files in pinned model directory: '+str(root))
    return dict(name=model['name'],path=str(root.resolve()),files=files,file_count=len(files),total_bytes=sum(item['bytes'] for item in files))


def check_pair(directory,manifest):
    return [check_model(directory,model) for model in manifest['models']]


def ensure_local_models(directory,manifest,verify_only,dorado):
    directory=Path(directory).resolve();commands=[]
    if not directory.is_relative_to(PAPER.resolve()):
        # Explicit shared/external directories are always verified read-only.
        return check_pair(directory,manifest),commands
    for model in manifest['models']:
        target=directory/model['name']
        if target.exists():
            check_model(directory,model)  # Never overwrite existing changed files.
            continue
        if verify_only:raise FileNotFoundError('Missing model in verification-only mode: '+str(target))
        directory.mkdir(parents=True,exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.download-',dir=directory) as temporary:
            stage=Path(temporary)
            command=[str(dorado),'download','--model',model['name'],'--models-directory',str(stage)]
            result=subprocess.run(command,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,check=False)
            commands.append(dict(command=command,returncode=result.returncode,output=result.stdout))
            if result.returncode:raise RuntimeError('Official model download failed: '+result.stdout[-4000:])
            check_model(stage,model)
            if target.exists():raise FileExistsError('Model target appeared during staged download: '+str(target))
            os.replace(stage/model['name'],target)
    return check_pair(directory,manifest),commands


def resolve_models(models_directory=None,*,verify_only=False,dorado='dorado',write_receipt=True):
    """Return verified absolute base_model/modified_model paths for thin launchers.

    Explicit external paths are read-only. Automatic fallback downloads only
    inside Paper; inference, frozen caller scripts and shared models are untouched.
    """
    manifest,sources=read_manifest();shared_failure=None;commands=[]
    if models_directory is not None:
        directory=Path(models_directory).expanduser().resolve()
        models,commands=ensure_local_models(directory,manifest,verify_only,dorado)
        source='explicit_directory'
    else:
        try:
            models=check_pair(SHARED,manifest);directory=SHARED.resolve();source='verified_shared_directory'
        except (FileNotFoundError,ValueError) as exc:
            shared_failure=str(exc)
            directory=LOCAL.resolve();models,commands=ensure_local_models(directory,manifest,verify_only,dorado)
            source='verified_workspace_fallback'
    result=dict(status='verified',models_directory=str(directory),base_model=str(directory/NAMES[0]),modified_model=str(directory/NAMES[1]),
                source=source,operation='download_and_verify' if commands else 'verify_existing',shared_directory_written=False,
                shared_directory_unavailable_reason=shared_failure,manifest=identity(MANIFEST),helper=identity(__file__),source_receipts=sources,
                models=models,verified_files=sum(model['file_count'] for model in models),verified_total_bytes=sum(model['total_bytes'] for model in models),
                download_commands=commands,calling_configuration_changed=False)
    if write_receipt:
        receipt=BASE/'source_data/dorado_sup52_model_verification.json';receipt.parent.mkdir(parents=True,exist_ok=True)
        temp=receipt.with_suffix('.json.tmp');temp.write_text(json.dumps(result,indent=2)+'\n');temp.replace(receipt)
        result['verification_receipt']=str(receipt)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--models-directory',type=Path,help='Explicit verified directory; downloads allowed only inside Paper')
    parser.add_argument('--verify-only',action='store_true',help='Never download; accept an existing shared or local verified pair')
    parser.add_argument('--dorado',default='dorado',help='Official Dorado executable used only for missing model downloads')
    args=parser.parse_args()
    result=resolve_models(args.models_directory,verify_only=args.verify_only,dorado=args.dorado)
    keys=['status','source','operation','models_directory','base_model','modified_model','verified_files','verified_total_bytes','shared_directory_written','verification_receipt']
    print(json.dumps({key:result[key] for key in keys},indent=2))


if __name__=='__main__':main()
