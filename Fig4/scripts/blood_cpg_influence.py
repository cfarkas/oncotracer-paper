"""Measure the influence of individual shared CpGs on the peripheral-blood monocyte contrast."""
import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
import csv
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

FIG = Path(__file__).resolve().parents[1]
PAPER = FIG.parent
sys.path.insert(0, str(PAPER / "run_settings/ont_nov2026_pool"))
import predict_blood as inference

fit, core = inference.fit, inference.core
READS = FIG / "blood_menet/refined_20261121/cache/reads"
REGIONS = FIG / "blood_menet/refined_20261121/inputs/candidate_regions.tsv"
FAI = PAPER / "oncotracer_outputs/Illumina_Fresh/reference/references/samurai_hg38/genome.fa.fai"
REFGENE = Path("LocalDisk66e19dbc80814b23/annovar/humandb/hg38_refGene.txt")
TABLE = FIG / "source_data/peripheral_blood_cpg_influence.tsv"
RECEIPT = FIG / "provenance/peripheral_blood_cpg_influence.json"
MIN_DONORS_PER_GROUP = 2


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def observations(path, lookup, nfeatures):
    with np.load(path, allow_pickle=False) as data:
        flags = data["flags"]
        confident = ((flags >> 2) & 1).astype(bool)
        called = data["cpg_idx"][confident]
        modified = (flags[confident] >> 3) & 1
        features = data["cpg_feature"]
        coords = data["cpg_coordinate"]
    counts = np.bincount(called, minlength=len(coords))
    methylated = np.bincount(called, weights=modified, minlength=len(coords)).astype(np.int64)
    present = np.flatnonzero((features >= 0) & (counts > 0))
    present = present[lookup[features[present]] >= 0]
    region = lookup[features[present]]
    values = {k: np.bincount(region, weights=w, minlength=nfeatures).astype(np.int64)
              for k,w in [("sites", None), ("calls", counts[present]), ("methylated_calls", methylated[present])]}
    sites = {int(coord): (int(f),int(n),int(m)) for coord,f,n,m in
             zip(coords[present], region, counts[present], methylated[present])}
    if len(sites) != len(present):
        raise ValueError("Duplicate cytosine in a donor's marker panel")
    return values,sites


def annotations(eligible):
    contigs = [line.split("\t", 1)[0] for line in FAI.read_text().splitlines()]
    by_chr = defaultdict(list)
    for coord in sorted(eligible):
        by_chr[contigs[coord >> 32]].append(coord & 0xffffffff)
    genes = defaultdict(set)
    with REFGENE.open() as stream:
        for row in csv.reader(stream, delimiter="\t"):
            chrom = row[2]
            if chrom not in by_chr:
                continue
            positions = by_chr[chrom]
            start, end = bisect_left(positions,int(row[4])), bisect_left(positions,int(row[5]))
            for pos in positions[start:end]:
                genes[chrom,pos].add(row[12])
    return {c: (contigs[c >> 32], (c & 0xffffffff)+1,
                ",".join(sorted(genes[contigs[c >> 32],c & 0xffffffff]))) for c in eligible}


def prepare_model(ix, targets):
    ref = core.load_references()
    classes = core.class_list(ref)
    train,_ = core.outer_partition(ref,-1)
    stats = core.ReferenceStats(ref,classes,train)
    panel = core.Panel("frozen_markers",ix,stats,ix)
    base = fit.OLD / "models/final"
    model = inference.encoder(base/"encoder_decoder.pt",ix,classes)
    model,panel = inference.selected_pair(model,panel,stats,ix,classes,base)
    recipe = core.load_json(base/"tuning.json")["BRM"]
    return model,panel,recipe,[classes.index(cell) for cell in targets]


def replay(values, modifications, ix, model, panel, recipe, columns):
    estimates = []
    for offset in range(0,len(modifications),32):
        batch = modifications[offset:offset+32]
        inputs = {k:np.repeat(v[None,:],len(batch),axis=0) for k,v in values.items()}
        for i,site in enumerate(batch):
            if site is not None:
                region,calls,methylated = site
                inputs["sites"][i,region] -= 1
                inputs["calls"][i,region] -= calls
                inputs["methylated_calls"][i,region] -= methylated
        data = core.clinical_observations(inputs,np.arange(len(ix)))
        data["universe"] = ix
        ed,brm = fit.predict(model,data,panel,recipe)
        fractions = fit.score.blood_consensus({"encoder_decoder":ed,"BRM":brm["pred"]})
        estimates.extend(100*fractions[:,columns])
    if not np.isfinite(estimates).all():
        raise ValueError("A deletion produced an unevaluable composition")
    return np.asarray(estimates)


def init_worker(observations, ix, args):
    # The reference panel and molecule counts are read-only and shared after fork.
    global worker_data
    worker_data = observations, ix, args


def delete_sites(job):
    sample, sites = job
    observations, ix, args = worker_data
    return replay(observations[sample][0], sites, ix, *args)


def run(path, case_group, targets):
    table = TABLE if case_group=="leukemia" else TABLE.with_name("all_vs_controls_cpg_influence.tsv")
    receipt = RECEIPT if case_group=="leukemia" else RECEIPT.with_name("all_vs_controls_cpg_influence.json")
    case_column = case_group.lower()+"_donors"
    records=pd.read_csv(path,sep="\t")
    expected=records[records.cell_type.isin(targets)].pivot(index=["sample","group"],columns="cell_type",values="percent").sort_index()[targets]
    donors=expected.index.to_frame(index=False)
    if donors["sample"].duplicated().any() or set(donors.group)!={case_group,"control"} or not np.isfinite(expected).all().all():
        raise ValueError("CpG deletion needs one complete frozen estimate for each target and donor")
    selected=core.load_json(FIG/"read_attention/source_data/decision.json")["blood"]
    if selected!=fit.score.CONSENSUS: raise ValueError("CpG deletion requires the selected consensus")
    panel_file=fit.OBS/"final/panel.npz";base=fit.OLD/"models/final"
    inputs=[Path(__file__),Path(inference.__file__),Path(fit.__file__),Path(core.__file__),Path(inference.bench.__file__),
            Path(inference.neural.__file__),Path(fit.score.__file__),Path(fit.score.ensembles.__file__),Path(inference.reference_refit.__file__),
            FIG/"read_attention/cohort_policy.json",panel_file,core.REFERENCES,base/"tuning.json",inference.reference_refit.result_path(base/"encoder_decoder.pt"),REGIONS,FAI,REFGENE]
    selection=inference.reference_refit.decision()
    if selection:
        inputs.append(inference.reference_refit.DECISION)
        if selection["adopted"]: inputs.append(Path(selection["calibration_directory"]).parent/"models/final/bayesian_reference.npz")
    inputs.extend(READS/s/"molecule_CpG_counts.npz" for s in donors["sample"])
    signature=dict(inputs={str(p):sha(p) for p in inputs},case_group=case_group,targets=targets,
                   donors=[[s,g,*np.round(v,7).tolist()] for (s,g),v in zip(expected.index,expected.to_numpy())],
                   minimum_covered_donors_per_group=MIN_DONORS_PER_GROUP,method=selected)
    key=hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()
    if receipt.exists() and table.exists():
        saved=json.loads(receipt.read_text())
        if saved.get("signature")==key and saved.get("table_sha256")==sha(table): return
    with np.load(panel_file) as data: ix=data["ix"]
    regions=pd.read_csv(REGIONS,sep="\t",usecols=["chrom","start","end"])
    lookup=np.full(len(regions),-1,dtype=np.int64);lookup[ix]=np.arange(len(ix))
    observed={s:observations(READS/s/"molecule_CpG_counts.npz",lookup,len(ix)) for s in donors["sample"]}
    coverage={g:Counter() for g in ("control",case_group)}
    for sample,group in donors.itertuples(index=False,name=None): coverage[group].update(observed[sample][1].keys())
    eligible=sorted(c for c,n in coverage["control"].items() if n>=MIN_DONORS_PER_GROUP and coverage[case_group][c]>=MIN_DONORS_PER_GROUP)
    if not eligible: raise ValueError("No CpGs meet the coverage criterion in both groups")
    labels=annotations(eligible);torch.set_num_threads(1);inference.bench.WORKERS=1
    args=prepare_model(ix,targets);changes={g:np.zeros((len(eligible),len(targets))) for g in coverage}
    baseline={c:{} for c in targets}
    workers = min(len(os.sched_getaffinity(0)), int(os.environ.get("FIG4_CPG_WORKERS", "24")))
    with mp.get_context("fork").Pool(workers, init_worker, (observed, ix, args)) as pool:
        for (sample,group),actual in expected.iterrows():
            values,sites=observed[sample]; present=[(j,sites[c]) for j,c in enumerate(eligible) if c in sites]
            modifications=[None,*sorted({site for _,site in present})]
            jobs = [(sample, modifications[i:i+16]) for i in range(0,len(modifications),16)]
            estimates = np.vstack(pool.map(delete_sites, jobs, chunksize=1))
            np.testing.assert_allclose(estimates[0],actual.to_numpy(),atol=3e-5,rtol=0,err_msg="Baseline mismatch for "+sample)
            for col,c in enumerate(targets): baseline[c][sample]=float(estimates[0,col])
            delta=dict(zip(modifications,estimates[0]-estimates))
            for j,site in present:
                chrom,pos,_=labels[eligible[j]];region=regions.iloc[ix[site[0]]]
                if chrom!=region.chrom or not region.start<=pos-1<region.end: raise ValueError("CpG and regional coordinates disagree")
                changes[group][j]+=delta[site]
            print(sample,len(present),"covered eligible CpGs",flush=True)
    size=donors.groupby("group").size();means=expected.groupby(level="group").mean();full=means.loc[case_group]-means.loc["control"]
    signed=changes[case_group]/size[case_group]-changes["control"]/size["control"]
    rows=[]
    for col,cell in enumerate(targets):
        for j,c in enumerate(eligible):
            chrom,pos,genes=labels[c];effect=signed[j,col]
            rows.append(dict(**({"cell_type":cell} if case_group=="ALL" else {}),chrom=chrom,position_hg38_1based=pos,genes=genes,
                        control_donors=coverage["control"][c],**{case_column:coverage[case_group][c]},full_difference_pp=full[cell],
                        omitted_difference_pp=full[cell]-effect,influence_pp=effect,absolute_influence_pp=abs(effect)))
    frame=pd.DataFrame(rows).sort_values(["absolute_influence_pp","chrom","position_hg38_1based"],ascending=[False,True,True])
    tmp=table.with_suffix(".writing.tsv");frame.to_csv(tmp,sep="\t",index=False,float_format="%.12g");tmp.replace(table)
    genic=sum(bool(labels[c][2]) for c in eligible)
    result=dict(signature=key,**signature,table_sha256=sha(table),baseline_pct_by_cell_type=baseline,baseline_monocyte_pct=baseline.get("Monocyte",{}),
                eligible_cpgs=len(eligible),gene_overlapping_cpgs=genic,common_cpgs_at_least_one_per_group=len(coverage["control"].keys()&coverage[case_group].keys()),
                annotation="GRCh38 RefGene transcript-body overlap on either strand",
                influence=f"Full minus leave-one-CpG-out {case_group}-minus-control reference DNA difference, in percentage points")
    tmp=receipt.with_suffix(".writing.json");tmp.write_text(json.dumps(result,indent=2)+"\n");tmp.replace(receipt)
    print(len(eligible),"eligible sites;",genic,"genic sites;",len(targets),"target fractions",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("donors",type=Path)
    parser.add_argument("--case-group",choices=("leukemia","ALL"),default="leukemia")
    parser.add_argument("--targets",nargs="+",default=["Monocyte"])
    args=parser.parse_args();run(args.donors,args.case_group,args.targets)
