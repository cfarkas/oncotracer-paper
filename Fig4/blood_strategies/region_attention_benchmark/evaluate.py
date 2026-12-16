"""Pair the frozen blood transformer with EB50 and the exact Figure 4C NNLS comparator."""
import argparse
import fcntl
import sys

from fit import HERE, FIG, PARTS, P, KEYS, build, core, np, observed, torch
sys.path.insert(0,str(FIG / "read_attention"))
import score
import pandas as pd

BLOOD = P["method"]
EB = score.CONSENSUS
NNLS = "NNLS_incumbent"
BV = "tuned_bulk_vae"
TUNE = FIG / "blood_strategies/adult_bulk_vae/tuning_20261208"
REPORT = HERE / "results"
SHOW = (EB,NNLS,BV,BLOOD)


def table(name, rows):
    dest = REPORT / name
    temp = dest.with_suffix(".partial")
    pd.DataFrame(rows).to_csv(temp, sep="\t",index=False,float_format="%.12g")
    temp.replace(dest)


def locked(part, device):
    panel = observed(part,"panel")
    models = []
    for seed in P["seeds"]:
        receipt = core.load_json(HERE / "models" / part / f"seed_{seed}.json")
        core.verify(receipt["weights"])
        model = build(panel)
        model.load_state_dict(torch.load(receipt["weights"]["path"],map_location="cpu",weights_only=True))
        np.testing.assert_allclose(model.atlas[:,panel["supported"]],panel["A"][:,panel["supported"]])
        models.append(model.eval().to(device))
    return panel,models


@torch.inference_mode()
def predict(models,data,device):
    seeds=[]
    for model in models:
        chunks=[]
        for start in range(0,len(data["mask"]),32):
            counts=[torch.as_tensor(data[k][start:start+32],device=device) for k in KEYS]
            chunks.append(model(*counts).cpu().numpy())
        seeds.append(np.concatenate(chunks))
    p=np.stack(seeds)
    return p.mean(0,dtype=np.float64),p


def clinical(panel,models,device):
    names,classes,old=score.clinical_predictions()
    np.testing.assert_array_equal(classes,panel["classes"])
    historical=observed("final","clinical")
    pred,_=predict(models,historical,device)
    sources=core.load_json(FIG.parent / "run_settings/ont_nov2026_pool/state/blood_application/applied.json")
    raw=[]
    for s in sources["samples"]:
        f=next(i for i in sources["measured_inputs"] if i["path"].split("/")[-2]==s)
        core.verify(f)
        with np.load(f["path"]) as z: raw.append({k:z[k] for k in ("sites","calls","methylated_calls")})
    arrays={k:np.stack([r[k] for r in raw]) for k in raw[0]}
    new=core.clinical_observations(arrays,panel["ix"])
    extra,_=predict(models,new,device)
    names=[*names,*sources["samples"]]
    matrix=np.vstack((pred,extra))
    if len(names)!=len(set(names)): raise ValueError("Repeated clinical library")
    # C renders black dots from comparison_fraction. The legacy column nnls_fraction can hold the selected bar.
    original=pd.read_csv(FIG/"source_data/blood_model_update/patient_projections.tsv",sep="\t")
    tuned=pd.read_csv(TUNE/"clinical_fractions.tsv",sep="\t")
    if set(names)!=set(original["sample"]) or original.duplicated(["sample","cell_type"]).any():
        raise ValueError("Original NNLS dots and the clinical inventory differ")
    rows=pd.DataFrame([(s,c,matrix[i,j]) for i,s in enumerate(names) for j,c in enumerate(classes)],
                      columns=["sample","cell_type",BLOOD])
    keep=["sample","cell_type","comparison_fraction","consensus_fraction","method","broad_lineage"]
    rows=rows.merge(original[keep].rename(columns={"comparison_fraction":NNLS,"consensus_fraction":EB}),
                    validate="one_to_one").merge(tuned[["sample","cell_type",BV]],validate="one_to_one")
    if len(rows)!=len(names)*len(classes) or not rows.method.isin([EB,"encoder_decoder"]).all(): raise ValueError("Incomplete current projection")
    # Verify the displayed NNLS trace against both primary archives.
    oldfile=FIG/"blood_strategies/run_20261128/publication/incumbent/patient_projections.tsv"
    newer=FIG.parent/"run_settings/ont_nov2026_pool/state/blood_application/original_nnls_application.tsv"
    dot=pd.concat([pd.read_csv(p,sep="\t")[["sample","cell_type","nnls_fraction"]] for p in (oldfile,newer)])
    check=rows.merge(dot,validate="one_to_one")
    if len(check)!=len(rows): raise ValueError("Unmatched black dot")
    np.testing.assert_allclose(check.nnls_fraction,check[NNLS],atol=1e-10)
    table("clinical_fractions.tsv",rows)
    def valid(v):
        return bool(np.isfinite(v).all() and (v>=-1e-8).all() and np.allclose(v.sum(1),1,atol=2e-5))
    return {m:valid(v) for m,v in old.items()},valid(matrix),len(names)


def measured(part,name,device,models,lockhash):
    d=observed(part,name)
    y,classes,ps=score.old_set(part,name)
    np.testing.assert_array_equal(y,d["y"])
    with np.load(score.blood_result(f"predictions/{part}__{name}__read.npz")) as z:
        for k in ("profiles","mask"): np.testing.assert_array_equal(d[k],z[k])
        np.testing.assert_array_equal(classes,z["classes"])
    with np.load(TUNE/"predictions"/(name+".npz")) as z:
        for k,v in (("classes",classes),("y",y),("mask",d["mask"])): np.testing.assert_array_equal(v,z[k])
        np.testing.assert_allclose(ps[EB],z[EB],atol=2e-7)
        ps[BV]=z[BV]
    ps[BLOOD],seeded=predict(models,d,device)
    path=REPORT/(name+".npz")
    with path.with_suffix(".partial").open("wb") as output:
        np.savez_compressed(output,y=y,classes=classes,mask=d["mask"],seed_predictions=seeded,model_lock_sha256=lockhash,
                            **{m:ps[m] for m in SHOW})
    path.with_suffix(".partial").replace(path)
    return y,classes,ps


def summarize(name,result):
    y,classes,pred=result
    summaries=[]; cell_rows=[]; paired=[]
    covered=np.logical_and.reduce([np.isfinite(pred[m]).all(1) for m in SHOW])
    for m,x in pred.items():
        summary,types=score.metrics(y,x,classes)
        keys=dict(method=m,partition=name,panel=score.FULL)
        summaries.append(dict(**keys,**summary))
        if m in SHOW:
            cell_rows.extend(dict(**keys,**r) for r in types)
            if covered.any():
                match,_=score.metrics(y[covered],x[covered],classes)
                paired.append(dict(**keys,**match))
    return summaries,cell_rows,paired


def run(device):
    REPORT.mkdir(exist_ok=True)
    lock=HERE/"model_lock.json"
    data=core.load_json(lock)
    for item in data["receipts"]+data["partition_receipts"]: core.verify(item)
    for part in ("protocol.json","fit.py","region_transformer.py"):
        source=HERE/part if part!="region_transformer.py" else HERE.parent/"scripts"/part
        if core.sha256(source)!=data["signature"][part]: raise ValueError("Locked training files changed")
    key=core.sha256(lock)
    decisionfile=REPORT/"decision.json"
    selected=core.load_json(FIG/"read_attention/source_data/decision.json")
    if not decisionfile.exists():
        panel,final=locked("final",device)
        oldclinical,usable,n=clinical(panel,final,device)
        outer=[];scores=[];cells=[];pairs=[]
        for name in (*score.OUTER,score.EXTERNAL):
            part=name if name in score.OUTER else "final"
            models=locked(part,device)[1] if name in score.OUTER else final
            result=measured(part,name,device,models,key)
            if name in score.OUTER: outer.append(result)
            a,b,c=summarize(name,result); scores+=a;cells+=b;pairs+=c
        pooled=(np.concatenate([v[0] for v in outer]),outer[0][1],
                 {m:np.concatenate([v[2][m] for v in outer]) for m in outer[0][2]})
        a,b,c=summarize("outer_pooled",pooled);scores+=a;cells+=b;pairs+=c
        prior=score.selection(scores,oldclinical)
        if prior["blood"]!=selected["blood"] or prior["candidates"]!=selected["candidates"]:
            raise ValueError("Published selection could not be replicated")
        rows=pd.DataFrame(scores).set_index(["method","partition"])
        coverage={name:bool(rows.loc[(BLOOD,name),"assessable"]>=rows.loc[(EB,name),"assessable"])
                  for name in ("outer_pooled",score.EXTERNAL)}
        clinical_ok={**oldclinical,BLOOD:usable,BV:True}
        decision=score.selection(scores,clinical_ok)
        cand=next(c for c in decision["candidates"] if c["method"]==BLOOD)
        if not all(coverage.values()):
            clinical_ok.pop(BLOOD)
            decision=score.selection(scores,clinical_ok)
        table("development_scores.tsv",scores);table("development_cells.tsv",cells);table("development_paired.tsv",pairs)
        core.write_json(decisionfile,dict(selected=decision["blood"],incumbent=EB,candidate=BLOOD,
                 qualifies=bool(cand["eligible"] and all(coverage.values())),gates=cand["gates"],coverage=coverage,
                 clinical_samples=n,held_back=score.UNSEEN,lock=core.stamp(lock),
                 clinical=core.stamp(REPORT/"clinical_fractions.tsv"),score=core.stamp(REPORT/"development_scores.tsv"),
                 evaluator=core.stamp(__file__)))
    choice=core.load_json(decisionfile)
    for k in ("lock","clinical","score","evaluator"):core.verify(choice[k])
    path=REPORT/(score.UNSEEN+".npz")
    if path.is_file():
        with np.load(path) as z:
            if str(z["model_lock_sha256"])!=key: raise ValueError("Historical test predictions from different weights")
            held=z["y"],z["classes"],{m:z[m] for m in SHOW}
    else:
        held=measured("final",score.UNSEEN,device,locked("final",device)[1],key)
        held=held[0],held[1],{m:held[2][m] for m in SHOW}
    a,b,c=summarize(score.UNSEEN,held)
    for new,old,tail in (("scores.tsv","development_scores.tsv",a),("cells.tsv","development_cells.tsv",b),
                         ("common_assessable.tsv","development_paired.tsv",c)):
        past=pd.read_csv(REPORT/old,sep="\t"); past=past[past.method.isin(SHOW)]
        table(new,pd.concat([past,pd.DataFrame(tail)],ignore_index=True))
    print("Chosen blood method:",choice["selected"],"clinical samples:",choice["clinical_samples"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",default="cuda" if torch.cuda.is_available() else "cpu")
    args=parser.parse_args();torch.set_num_threads(2)
    with (HERE/"model_lock.json").open() as lock:
        fcntl.flock(lock,fcntl.LOCK_EX);run(torch.device(args.device))
