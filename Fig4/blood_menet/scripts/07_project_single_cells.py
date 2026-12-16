#!/usr/bin/env python3
"""Prepare and project all published PBMC single cells as an external reference check.

Author-assigned methylation labels are retained for comparison, never used as
independent ground truth or patient labels in the expanded supervised training.
"""
import argparse, concurrent.futures, importlib.util, json, os, re, subprocess, sys
from pathlib import Path
import h5py
import numpy as np
import pysam
from expanded_common import *
sys.path.insert(0,str(ROOT/"scripts"))
from common import REFERENCE

def dyad_anchors(sequence, positions):
    p=np.asarray(positions,dtype=np.int64)-1
    sequence=np.frombuffer(sequence.encode() if isinstance(sequence,str) else sequence,dtype=np.uint8)
    bounds=(p>=1)&(p+1<len(sequence))
    safe=np.clip(p,1,len(sequence)-2)
    forward=bounds&(sequence[safe]==ord("C"))&(sequence[safe+1]==ord("G"))
    reverse=bounds&(sequence[safe]==ord("G"))&(sequence[safe-1]==ord("C"))
    return np.where(reverse,p-1,p),forward|reverse

def chunk(task):
    chunk_id,barcodes,raw,raw_sha,feature_stamp,code_stamp=task
    out=BASE/"cache/pbmc_chunks"/f"{chunk_id:04d}.npz"
    receipt=out.with_suffix(".json")
    identity=dict(barcodes=barcodes,raw_sha256=raw_sha,features=feature_stamp,code=code_stamp)
    if out.exists() and receipt.exists():
        old=json.loads(receipt.read_text())
        if old["inputs"]==identity and sha(out)==old["output"]["sha256"]:return str(out)
    regions=read_tsv(PAPER/"Supp3/inputs/menet_regions.tsv")
    bychrom={}
    with pysam.FastaFile(str(REFERENCE)) as fa:
        for chrom in {r["chrom"] for r in regions}:
            lookup=np.full((fa.get_reference_length(chrom)+999)//1000,-1,np.int32)
            for i,r in enumerate(regions):
                if r["chrom"]==chrom:lookup[int(r["start"])//1000]=i
            bychrom[chrom]=(lookup,fa.fetch(chrom).upper().encode())
    X=np.full((len(barcodes),len(regions)),np.nan,np.float32)
    sites=np.zeros(X.shape,np.int32)
    qc=[]
    with h5py.File(raw,"r") as handle:
        for j,barcode in enumerate(barcodes):
            sums=np.zeros(len(regions),np.float64)
            observed=np.zeros(len(regions),np.int32)
            candidate,matched=0,0
            for dataset in handle["CG"][barcode].values():
                data=dataset[:]
                if not {"chr","pos","c","t"}<=set(data.dtype.names or []):
                    raise ValueError("Unrecognized Amethyst count schema")
                if (data["c"]<0).any() or (data["t"]<0).any():raise ValueError("Negative count")
                for chrom,(lookup,sequence) in bychrom.items():
                    a=data[data["chr"]==chrom.encode()]
                    if not len(a):continue
                    pos=a["pos"].astype(np.int64)-1
                    bins=np.clip(pos//1000,0,len(lookup)-1)
                    keep=(pos>0)&(pos+1<len(sequence))&(lookup[bins]>=0)&((a["c"]+a["t"])>0)
                    a=a[keep]
                    if not len(a):continue
                    anchors,valid=dyad_anchors(sequence,a["pos"])
                    candidate+=len(a);matched+=int(valid.sum())
                    valid&=(anchors//1000==(anchors+1)//1000)
                    a=a[valid];anchors=anchors[valid]
                    if not len(a):continue
                    order=np.argsort(anchors,kind="stable");anchors=anchors[order];a=a[order]
                    unique,starts=np.unique(anchors,return_index=True)
                    m=np.add.reduceat(a["c"].astype(np.int64),starts)
                    n=m+np.add.reduceat(a["t"].astype(np.int64),starts)
                    features=lookup[unique//1000]
                    keep=features>=0
                    np.add.at(sums,features[keep],m[keep]/n[keep])
                    np.add.at(observed,features[keep],1)
            X[j]=np.divide(sums,observed,out=np.full(len(regions),np.nan),where=observed>0)
            sites[j]=observed
            qc.append(dict(barcode=barcode,candidate_CpG_rows=candidate,reference_matching_rows=matched,
                           covered_regions=int((observed>0).sum()),covered_CpGs=int(observed.sum())))
            if candidate and matched/candidate<.9:
                raise ValueError("Unexpected coordinate/reference disagreement for "+barcode)
    np.savez_compressed(out,X=X,sites=sites,barcodes=np.array(barcodes))
    write_json(receipt,dict(inputs=identity,output=stamp(out),qc=qc,completed_at=now()))
    print("PBMC chunk",chunk_id,"cells",len(barcodes),flush=True)
    return str(out)

def prepare(workers):
    out=BASE/"inputs/external_pbmc_cells.npz"
    receipt=BASE/"provenance/external_pbmc_preparation.json"
    meta=read_tsv(ROOT/"single_cell/inputs/amethyst_cells.tsv")
    barcodes=[r["barcode"] for r in meta]
    assert len(barcodes)==len(set(barcodes))==3138
    (BASE/"cache/pbmc_chunks").mkdir(parents=True,exist_ok=True)
    with catalog() as c:
        row=dict(c.execute("SELECT * FROM files WHERE accession='GSE303678' AND destination LIKE '%.h5'").fetchone())
        archive=dict(c.execute("SELECT * FROM archives WHERE url=?",(row["url"],)).fetchone())
    identity=dict(raw_sha256=row["sha256"],metadata=stamp(ROOT/"single_cell/inputs/amethyst_cells.tsv"),
                  features=stamp(PAPER/"Supp3/inputs/menet_regions.tsv"),script=stamp(__file__))
    if out.exists() and receipt.exists():
        old=json.loads(receipt.read_text())
        if old["inputs"]==identity and sha(out)==old["output"]["sha256"]:return out
    raw=BASE/"cache/amethyst_pbmc.h5"
    if not raw.exists():
        partial=raw.with_suffix(".h5.part")
        with partial.open("wb") as handle:
            subprocess.run(["7z","x","-so",archive["archive_path"],archive["member"]],stdout=handle,check=True)
        partial.replace(raw)
    if raw.stat().st_size!=row["bytes"] or sha(raw)!=row["sha256"]:
        raise ValueError("Restored single-cell file fails original SHA256")
    with h5py.File(raw,"r") as handle:
        if not set(barcodes)<=set(handle["CG"]):raise ValueError("Missing annotated barcode in raw data")
    tasks=[(i,barcodes[start:start+64],str(raw),row["sha256"],identity["features"]["sha256"],identity["script"]["sha256"])
           for i,start in enumerate(range(0,len(barcodes),64))]
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        files=list(pool.map(chunk,tasks))
    matrices=[];counts=[];ids=[];qc=[]
    for name in files:
        with np.load(name) as z:
            matrices.append(z["X"]);counts.append(z["sites"]);ids.extend(z["barcodes"].tolist())
        qc.extend(json.loads(Path(name).with_suffix(".json").read_text())["qc"])
    assert ids==barcodes
    np.savez_compressed(out,X=np.concatenate(matrices),sites=np.concatenate(counts),
        barcodes=np.array(ids),author_label=np.array([r["type"] for r in meta]))
    write_tsv(BASE/"source_data/external_pbmc_coverage.tsv",qc)
    producer=BASE/"provenance/preparation_code"/(identity["script"]["sha256"]+".py")
    producer.parent.mkdir(parents=True,exist_ok=True)
    producer.write_bytes(Path(__file__).read_bytes())
    if sha(producer)!=identity["script"]["sha256"]:
        raise ValueError("Preparation script changed during execution")
    write_json(receipt,dict(status="complete",completed_at=now(),inputs=identity,output=stamp(out),
        cells=len(ids),donors=1,donor="D340161",training_input=False,
        label_status="Published methylation-derived annotations; not independent cell-type ground truth",
        coordinate="One-based strand-specific cytosine positions normalized to reference-confirmed zero-based CpG dyads",
        aggregation="Within-cell strand counts combined at each dyad; unweighted mean of observed CpG fractions per 1-kb region",
        raw_archive_unchanged=True,scratch_raw_removed=True))
    raw.unlink()  # Only this experiment's verified temporary extraction, never the archived original.
    return out

def verified_prepared_input():
    """Reuse a frozen cache only with its exact data and producer provenance."""
    path=BASE/"inputs/external_pbmc_cells.npz"
    receipt=json.loads((BASE/"provenance/external_pbmc_preparation.json").read_text())
    if receipt.get("status")!="complete" or receipt.get("training_input") is not False:
        raise ValueError("External PBMC preparation is not complete")
    if stamp(path)!=receipt["output"]:
        raise ValueError("External PBMC cache checksum changed")
    for key in ("metadata","features"):
        item=receipt["inputs"][key]
        if stamp(item["path"])!=item:
            raise ValueError("External PBMC "+key+" changed")
    with catalog() as connection:
        row=connection.execute("SELECT sha256 FROM files WHERE accession='GSE303678' AND destination LIKE '%.h5'").fetchone()
    if row is None or row["sha256"]!=receipt["inputs"]["raw_sha256"]:
        raise ValueError("External PBMC original source identity changed")
    producer=receipt["inputs"]["script"]
    candidates=[Path(producer["path"]),BASE/"provenance/preparation_code"/(producer["sha256"]+".py")]
    if not any(p.is_file() and sha(p)==producer["sha256"] for p in candidates):
        raise ValueError("Original external PBMC preparation code is not preserved")
    return path

def load_projection_input(path):
    # NpzFile is lazy: repeated z["X"] access decompresses the entire matrix.
    # Load each array once before any model, cell, or cell-type loop.
    with np.load(path,allow_pickle=False) as z:
        X=z["X"]
        barcodes=z["barcodes"]
        labels=z["author_label"]
    if X.ndim!=2 or X.shape[0]!=len(barcodes) or len(barcodes)!=len(labels):
        raise ValueError("External PBMC arrays have incompatible shapes")
    if len(set(barcodes.tolist()))!=len(barcodes):
        raise ValueError("Duplicate external PBMC barcode")
    return X,barcodes,labels

def project(path,run,device):
    spec=importlib.util.spec_from_file_location("expanded_trainer",Path(__file__).with_name("06_train_expanded.py"))
    trainer=importlib.util.module_from_spec(spec);spec.loader.exec_module(trainer)
    import torch
    torch.set_num_threads(4)
    X,barcodes,labels=load_projection_input(path)
    outputs=[]
    model_receipts=[]
    for task in ("broad","fine"):
        folders=sorted((run/"models").glob(f"{task}_fold-1_seed*"))
        if len(folders)!=3:raise ValueError("Expected three completed final models: "+task)
        predictions=[]
        classes=None;ix=None
        for folder in folders:
            receipt=json.loads((folder/"training.json").read_text())
            if sha(folder/"weights.pt")!=receipt["weights"]["sha256"]:
                raise ValueError("Model weights changed: "+str(folder))
            with np.load(folder/"features.npz",allow_pickle=False) as features:
                current_ix=features["indices"]
                current_classes=features["classes"]
                imputation=features["imputation"]
            if ix is None:
                ix=current_ix;classes=current_classes
                selected=X[:,ix]
                observed=np.isfinite(selected)
                observed_regions=observed.sum(axis=1)
            elif not (np.array_equal(ix,current_ix) and np.array_equal(classes,current_classes)):
                raise ValueError("Ensemble feature or class order differs")
            model=trainer.new_model(len(ix),len(classes),device)
            model.load_state_dict(torch.load(folder/"weights.pt",map_location=device,weights_only=True))
            x=np.where(observed,selected,imputation).astype(np.float32)
            predictions.append(trainer.predict(model,x,device))
            model_receipts.append(stamp(folder/"training.json"))
            del model
        p=np.stack(predictions).mean(axis=0)
        rows=[]
        for i,barcode in enumerate(barcodes):
            for j,label in enumerate(classes):
                rows.append(dict(barcode=str(barcode),published_label=str(labels[i]),cell_type=str(label),
                    percent=100*float(p[i,j]),observed_regions=int(observed_regions[i]),
                    evidence="external one-donor reference projection; published labels not independent truth"))
        out=run/"source_data"/f"{task}_external_pbmc_projections.tsv"
        write_tsv(out,rows)
        outputs.append(stamp(out))
        print(task,"external PBMC projection complete:",len(barcodes),"cells,",len(classes),"classes",flush=True)
    write_json(run/"provenance/external_pbmc_projection.json",dict(completed_at=now(),
        input=stamp(path),preparation=stamp(BASE/"provenance/external_pbmc_preparation.json"),
        script=stamp(__file__),models=model_receipts,outputs=outputs,cells=len(barcodes),
        training_input=False,independent_accuracy_claim=False))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers",type=int,default=4)
    modes=p.add_mutually_exclusive_group()
    modes.add_argument("--prepare-only",action="store_true")
    modes.add_argument("--project-only",action="store_true",
        help="Reuse checksum-verified prepared cells and their preserved producer code")
    p.add_argument("--run-name",default="menet_v1")
    p.add_argument("--device",default="cuda:0")
    args=p.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*",args.run_name):p.error("Invalid run name")
    path=verified_prepared_input() if args.project_only else prepare(args.workers)
    if not args.prepare_only:project(path,BASE/"runs"/args.run_name,args.device)

if __name__=="__main__":main()
