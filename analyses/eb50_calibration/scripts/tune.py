"""Tune EB50 on the existing donor-separated inner calibrations, then evaluate locked parameters."""
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
PAPER=ROOT.parents[1]
sys.path.insert(0,str(PAPER/"Fig4/read_attention"))
import score
import blood_ensembles

OUT=ROOT/"source_data"
POLICY=json.loads((ROOT/"protocol.json").read_text())
ID=POLICY["candidate"]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def calibrate_component(p,t):
    p=np.asarray(p,dtype=float)
    if t==1:return p
    res=np.full_like(p,np.nan)
    ok=np.isfinite(p).all(1)
    arr=np.maximum(p[ok],0)**(1/t)
    res[ok]=arr/arr.sum(1,keepdims=True)
    return res


def consensus(ed,brm,t_ed,t_brm):
    components={"ED":calibrate_component(ed,t_ed),"BRM":calibrate_component(brm,t_brm)}
    return blood_ensembles.blend(components,{"ED":.5,"BRM":.5})


def fit_partition(part):
    source=blood_ensembles.CACHE/(part+".npz")
    receipt=json.loads(source.with_suffix(".json").read_text())
    if receipt["output"]["sha256"]!=digest(source) or set(receipt["calibration_groups"]) & set(receipt["excluded_groups"]):
        raise ValueError("Calibration identity or group boundary changed for "+part)
    with np.load(source) as z:
        rows=[]
        for t_ed,t_brm in itertools.product(POLICY["parameters"],repeat=2):
            pred=consensus(z["pred_encoder_decoder"],z["pred_BRM"],t_ed,t_brm)
            summary,_=score.metrics(z["y"],pred,z["classes"])
            rows.append(dict(partition=part,t_ed=t_ed,t_brm=t_brm,**summary))
    winner=min(rows,key=lambda r:(-round(r["macro_f1"],10),round(r["mean_TV_pp"],8),
                                abs(np.log(r["t_ed"]))+abs(np.log(r["t_brm"])),r["t_ed"],r["t_brm"]))
    return rows,dict(t_ed=winner["t_ed"],t_brm=winner["t_brm"],calibration_sha256=digest(source),
                     groups=len(receipt["calibration_groups"]),mixtures=receipt["mixtures"])


def evaluate(part,dataset,recipe):
    truth,classes,models=score.old_set(part,dataset)
    default=consensus(models["encoder_decoder"],models["BRM"],1,1)
    np.testing.assert_allclose(default,models[score.CONSENSUS],rtol=0,atol=2.e-12,equal_nan=True)
    tuned=consensus(models["encoder_decoder"],models["BRM"],recipe["t_ed"],recipe["t_brm"])
    return truth,classes,default,tuned,models[score.DEFAULT]


def summarize(dataset,values,rows,cells):
    y,classes,default,tuned,ed=values
    for m,p in [(score.CONSENSUS,default),(ID,tuned),(score.DEFAULT,ed)]:
        summary,per_type=score.metrics(y,p,classes)
        rows.append(dict(partition=dataset,method=m,**summary))
        cells.extend(dict(partition=dataset,method=m,**r) for r in per_type)
    np.savez_compressed(OUT/(dataset+".npz"),truth=y,classes=classes,EB50=default,tuned=tuned,ED=ed)


def dump(name,d):
    path=ROOT/"provenance"/name
    dest=path.with_suffix(".tmp")
    dest.write_text(json.dumps(d,indent=2)+"\n");dest.replace(path)


def main():
    rows=[];cells=[];grid=[];recipes={};parts=[*score.OUTER,"final"]
    for part in parts:
        choices,recipes[part]=fit_partition(part);grid.extend(choices)
    pd.DataFrame(grid).to_csv(OUT/"calibration_grid.tsv",sep="\t",index=False)
    dump("parameters.json",dict(protocol_sha256=digest(ROOT/"protocol.json"),recipes=recipes))
    allfold=[]
    for fold in score.OUTER:
        a=evaluate(fold,fold,recipes[fold]);allfold.append(a);summarize(fold,a,rows,cells)
    y,classes,b,t,ed=allfold[0]
    for x in allfold[1:]:np.testing.assert_array_equal(x[1],classes)
    pooled=(np.concatenate([x[0] for x in allfold]),classes,np.concatenate([x[2] for x in allfold]),np.concatenate([x[3] for x in allfold]),np.concatenate([x[4] for x in allfold]))
    summarize("outer_pooled",pooled,rows,cells)
    summarize(score.EXTERNAL,evaluate("final",score.EXTERNAL,recipes["final"]),rows,cells)
    clinical=pd.read_csv(PAPER/"Fig4/source_data/blood_model_update/patient_projections.tsv",sep="\t")
    def matrix(v):return clinical.pivot(index="sample",columns="cell_type",values=v)
    ed,brm=matrix("encoder_fraction"),matrix("bayesian_fraction")
    np.testing.assert_allclose(consensus(ed,brm,1,1),matrix("consensus_fraction"),atol=2.e-9)
    np.testing.assert_allclose(matrix("consensus_fraction"),matrix("selected_fraction"),atol=2.e-9)
    recipe=recipes["final"];patient=consensus(ed,brm,recipe["t_ed"],recipe["t_brm"])
    assessed=bool(np.isfinite(patient).all())
    base=pd.read_csv(PAPER/"Supp3/Supplementary_Table_Figure_S3.csv").query("panel==@score.FULL")
    controls=base[base.method.isin([*score.CONTROLS,score.DEFAULT,score.CONSENSUS])].to_dict("records")
    choice=score.selection(controls+[r for r in rows if r["method"]==ID],{ID:assessed})["candidates"][0]
    outer=[r for r in rows if r["partition"]=="outer_pooled"];ext=[r for r in rows if r["partition"]==score.EXTERNAL]
    coverage=all(x[1]["assessable"]>=x[0]["assessable"] for x in (outer,ext))
    decision=dict(candidate=ID,eligible=bool(choice["eligible"] and coverage),gates={**choice["gates"],"coverage":coverage},
                  patients=len(ed),parameters_sha256=digest(ROOT/"provenance/parameters.json"),reporting_only=score.UNSEEN)
    dump("selection.json",decision)
    # The six reporting donors enter only after writing the fitted parameters and development decision.
    summarize(score.UNSEEN,evaluate("final",score.UNSEEN,recipe),rows,cells)
    pd.DataFrame(rows).to_csv(OUT/"performance.tsv",sep="\t",index=False)
    pd.DataFrame(cells).to_csv(OUT/"by_cell.tsv",sep="\t",index=False)
    print("Final temperatures",recipe["t_ed"],recipe["t_brm"],"eligible",decision["eligible"])


if __name__=="__main__":main()
