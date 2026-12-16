"""Read the locked 17-state challenger and the separate seven-type Syto pilot."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

from score import FULL, OUTER, EXTERNAL, UNSEEN, metrics

METHOD = "blood_region_transformer"
TUNED = "tuned_bulk_vae"


def experiment(paper):
    return Path(paper)/"Fig4/blood_strategies/region_attention_benchmark"


def append_benchmarks(paper, summary, cells):
    root=experiment(paper)
    choice=json.loads((root/"results/decision.json").read_text())
    if not choice["lock"]["sha256"]: raise ValueError("Missing blood model lock")
    pooled=[]; extra=[]; detail=[]
    for part in [*OUTER,EXTERNAL,UNSEEN,"outer_pooled"]:
        if part=="outer_pooled":
            data={k:np.concatenate([d[k] for d in pooled],axis=1 if k=="seed_predictions" else 0)
                  for k in ("y",METHOD,TUNED,"seed_predictions")}
        else:
            with np.load(root/"results"/(part+".npz")) as z:
                data={k:z[k] for k in ("y",METHOD,TUNED,"seed_predictions")}
                classes=z["classes"]
                if str(z["model_lock_sha256"])!=choice["lock"]["sha256"]:
                    raise ValueError("Challenger predictions belong to different weights")
            if part in OUTER:pooled.append(data)
        for m in (METHOD,TUNED):
            row, types=metrics(data["y"],data[m],classes)
            seeds=[metrics(data["y"],p,classes)[0] for p in data["seed_predictions"]] if m==METHOD else [row]
            extra.append(with_seeds(row,seeds,FULL,part,m))
            detail.extend(dict(panel=FULL,partition=part,method=m,**r) for r in types)

    pilot=[]
    for i in (1,2,3):
        with np.load(root/"molecular"/f"fold{i}.npz") as z:
            pilot.append(dict(z))
    parts=[(f"outer_fold{i+1}",x) for i,x in enumerate(pilot)]
    parts.append(("outer_pooled",{k:np.concatenate([x[k] for x in pilot]) for k in ("truth","syto_lookup","lookup_em")}))
    for part,d in parts:
        for m in ("syto_lookup","lookup_em"):
            row, types=metrics(d["truth"],d[m],pilot[0]["classes"])
            extra.append(with_seeds(row,[row],"Blood · 7 types",part,m))
            detail.extend(dict(panel="Blood · 7 types",partition=part,method=m,**r) for r in types)
    return (pd.concat([summary,pd.DataFrame(extra).reindex(columns=summary.columns)],ignore_index=True),
            pd.concat([cells,pd.DataFrame(detail).reindex(columns=cells.columns)],ignore_index=True))


def with_seeds(row,seeds,panel,part,method):
    item=dict(panel=panel,partition=part,method=method,**row,seed_runs=len(seeds))
    for field in ("macro_f1","mean_TV_pp"):
        vals=[d[field] for d in seeds]
        item[field+"_seed_min"]=min(vals)
        item[field+"_seed_max"]=max(vals)
    return item


def training_trace(paper,part):
    root=experiment(paper)
    seeds=json.loads((root/"protocol.json").read_text())["seeds"]
    return np.mean([json.loads((root/"models"/part/f"seed_{s}.json").read_text())["training_loss"] for s in seeds],axis=0)
