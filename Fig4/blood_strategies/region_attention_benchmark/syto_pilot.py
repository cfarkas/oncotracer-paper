"""Fit Syto's published soft-label lookup and NNLS on the seven-type linked-read benchmark."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

HERE=Path(__file__).resolve().parent
FIG=HERE.parents[1]
sys.path.insert(0,str(FIG/"read_attention"))
import numpy as np
import pandas as pd
import train
import score
from prepare_patterns import INPUT,read_table

CONFIG=json.loads((HERE/"syto_protocol.json").read_text())
OUT=HERE/"molecular"


@lru_cache(maxsize=32768)
def signature(code):
    return tuple((i,int((code>>(16+i)) & 1)) for i in range(16) if (code>>i)&1)


def reads_frame(regions,codes):
    sigs=[signature(int(c)) for c in codes]
    return pd.DataFrame({"name":[f"r{x}" for x in regions],"cpg_sig":sigs,"pattern":[
        "".join("1" if (int(c)>>(16+j))&1 else "0" if (int(c)>>j)&1 else "." for j in range(16)) for c in codes],
        "read_start":0})


def pure(classes,donors,bank,rng):
    regions=[]; codes=[]; labels=[]
    for j,cell in enumerate(classes):
        keys=[k for k in bank if k[0]==cell and k[1] in donors]
        if len(keys)!=1: raise ValueError("Each inner arm requires one biological source per state")
        for r,values in enumerate(bank[keys[0]]):
            if not len(values):continue
            sel=rng.choice(values,min(48,len(values)),replace=False)
            regions.extend([r]*len(sel));codes.extend(sel);labels.extend([j]*len(sel))
    return np.asarray(regions),np.asarray(codes),np.asarray(labels)


def read_predictions(lookup,regions,codes,k):
    keys=np.column_stack([regions.reshape(-1),codes.reshape(-1)])
    unique,reverse=np.unique(keys,axis=0,return_inverse=True)
    read=lookup.predict(reads_frame(unique[:,0],unique[:,1]))
    p=read[[f"prediction_{n}" for n in range(k)]].to_numpy()
    if not np.isfinite(p).all() or not np.allclose(p.sum(1),1,atol=1e-5): raise ValueError("Invalid read probabilities")
    return p[reverse].reshape(*regions.shape,k)


def em(prob):
    # Balanced training class priors. Share responsibility for ambiguous reads.
    f=np.full((len(prob),prob.shape[-1]),1/prob.shape[-1])
    for _ in range(100):
        post=prob*f[:,None,:]
        new=(post/post.sum(2,keepdims=True).clip(1e-15)).mean(1)
        if np.max(abs(new-f))<1e-7:return new
        f=new
    return f/f.sum(1,keepdims=True)


def run(fold,src):
    from syto.classification.classifiers.lookup import LabelConfig,LookupClassifier
    from syto.deconvolution.least_squares_deconvolvers import NNLSDeconvolver
    from syto.calibration.linear_calibrator import LinearCalibrator
    classes,held,markers,ref,bank=train.panel(read_table(INPUT/"molecule_sources.tsv"),fold,"Blood")
    saved=np.load(FIG/"read_attention/predictions"/f"Blood_fold{fold}.npz")
    np.testing.assert_array_equal(markers,saved["regions"]);np.testing.assert_array_equal(classes,saved["classes"])
    k=len(classes);fitting={d for _,d in bank}-held
    pairs=[set(x) for x in train.FOLDS["Blood"] if set(x)!=held]
    if len(pairs)!=2 or set.union(*pairs)!=fitting:raise ValueError("Unexpected donor folds")
    base=18000+fold*173
    y,region,code=train.mixtures(classes,held,bank,240,base+2)
    np.testing.assert_array_equal(y,saved["truth"])
    primary=[];alternatives=[]
    for j,(fit,cal) in enumerate([pairs,pairs[::-1]]):
        rng=np.random.default_rng(83071+fold*100+j)
        rr,cc,labels=pure(classes,fit,bank,rng)
        lookup=LookupClassifier(LabelConfig(num_classes=k,label_mode="soft"))
        lookup.fit(reads_frame(rr,cc).assign(original_label=labels),compute_train_metrics=False)
        rr,cc,labels=pure(classes,cal,bank,rng)
        prob=read_predictions(lookup,rr,cc,k)
        reference=np.stack([prob[labels==i].mean(0) for i in range(k)])
        solver=NNLSDeconvolver().fit(reference,np.arange(k))
        yy,rr,cc=train.mixtures(classes,cal,bank,128,base+80+j)
        training=read_predictions(lookup,rr,cc,k)
        def deconv(x):
            return np.asarray(solver.predict(x.mean(1),return_only_norm_pred=True))
        calibrator=LinearCalibrator().fit(deconv(training),yy)
        actual=read_predictions(lookup,region,code,k)
        primary.append(calibrator.predict(deconv(actual),norm_method="clip-normalize"))
        alternatives.append(em(actual))
    result=dict(truth=y,classes=np.asarray(classes),syto_lookup=np.mean(primary,0),lookup_em=np.mean(alternatives,0),
                same_panel_NNLS=saved["same_panel_NNLS"],attention_combined=saved["attention_combined"].mean(0),
                fit_donors=np.array(sorted(fitting)),test_donors=np.array(sorted(held)))
    for m in ("syto_lookup","lookup_em","same_panel_NNLS","attention_combined"):
        score.metrics(y,result[m],classes)
    OUT.mkdir(exist_ok=True)
    target=OUT/f"fold{fold}.npz"
    with target.with_suffix(".partial").open("wb") as f:np.savez_compressed(f,**result)
    target.with_suffix(".partial").replace(target)
    print("Saved seven-type Syto predictions for fold",fold,flush=True)


def summarize():
    rows=[];parts=[]
    for i in (1,2,3):
        with np.load(OUT/f"fold{i}.npz") as a:parts.append(dict(a))
    methods=("syto_lookup","lookup_em","same_panel_NNLS","attention_combined")
    sets=[(f"outer_fold{i+1}",p) for i,p in enumerate(parts)]
    sets.append(("outer_pooled",{m:np.concatenate([p[m] for p in parts]) for m in (*methods,"truth")}))
    for name,p in sets:
        for m in methods:
            summary,_=score.metrics(p["truth"],p[m],parts[0]["classes"])
            rows.append(dict(panel="Blood · 7 types",partition=name,method=m,**summary))
    pd.DataFrame(rows).to_csv(OUT/"scores.tsv",sep="\t",index=False,float_format="%.12g")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source",type=Path);cli.add_argument("--fold",type=int,choices=(1,2,3))
    args=cli.parse_args()
    if args.fold:
        if args.source is None:cli.error("--source is required for fitting")
        repo=args.source.resolve()
        if subprocess.check_output(["git","-C",str(repo),"rev-parse","HEAD"],text=True).strip()!=CONFIG["commit"]:
            raise ValueError("Upstream Syto revision differs from the protocol")
        sys.path.insert(0,str(repo));run(args.fold,repo)
    else:summarize()
