"""Link Figure 4 marker calls to the same autosomal molecule indices as the genomic data."""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd
import pysam

from blast_sites import FIG, OUT, FASTA, ROUTES

BASE=FIG.parent/"Fig4/blood_menet/refined_20261121"
CACHE=FIG/"work/depth"
PANEL=FIG.parent/"Fig4/blood_strategies/adult_bulk_vae/run_20261201/observations/final/panel.npz"
CHROMS={f"chr{i}" for i in range(1,23)}

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def profiles(read,site,state):
    # Keep molecule boundaries, including the multiplicity of identical read profiles.
    molecules=defaultdict(list)
    for rid,cp,mod in zip(read,site,state):
        molecules[rid].append(2*int(cp)+int(mod))
    return Counter(tuple(sorted(v)) for v in molecules.values())

def link(job):
    sid,bam=job
    folder=CACHE/sid
    original=BASE/"cache/reads"/sid
    receipt=json.loads((original/"extraction.json").read_text())
    assert Path(bam).resolve()==Path(receipt["inputs"]["bam"]["path"]).resolve()
    old=original/"molecule_CpG_counts.npz"
    stamp=folder/"linked.json"
    output=folder/"eb50.npz"
    signature=dict(decoder=digest(folder/"complete.json"),original=digest(old),linker=digest(__file__),panel=digest(PANEL))
    if output.exists() and stamp.exists() and json.loads(stamp.read_text())==signature:
        return
    with np.load(old) as z:
        wanted=np.isin(z["cpg_feature"],np.load(PANEL)["ix"])
        keep=((z["flags"]&4)>0)&wanted[z["cpg_idx"]]
        site=z["cpg_idx"][keep]
        coord=z["cpg_coordinate"]
        expected=profiles(z["read_idx"][keep],site,(z["flags"][keep]&8)>0)
        features=z["cpg_feature"]
    selected={int(coord[k]):k for k in np.unique(site)}
    bed=folder/"markers.bed"
    with pysam.FastaFile(FASTA) as fa, bed.open("w") as out:
        ref={c:i for i,c in enumerate(fa.references)}
        for key in sorted(selected):
            pos=key&0xffffffff
            print(fa.references[key>>32],pos,pos+2,sep="\t",file=out)
    # Replay the original h-to-m conversion on the indexed alignments. No
    # read name or sequence leaves this process.
    commands=[["samtools","view","-b","-q","20","-F","3844","-M","-L",str(bed),bam],
              ["modkit","adjust-mods","--convert","h","m","--threads","2","--suppress-progress","-","-"],
              ["modkit","extract","full","--reference",FASTA,"--cpg","--include-bed",str(bed),
               "--mapped-only","--threads","2","--suppress-progress","-","-"]]
    records={}
    with (folder/"link.log").open("w") as log:
        pipe=[]
        for j,cmd in enumerate(commands):
            pipe.append(subprocess.Popen(cmd,stdin=pipe[-1].stdout if j else None,stdout=subprocess.PIPE,
                                        stderr=log,text=(j==2)))
            if j:pipe[j-1].stdout.close()
        for r in csv.DictReader(pipe[-1].stdout,delimiter="\t"):
            if r["mod_code"]!="m" or r["canonical_base"]!="C" or r["modified_primary_base"]!="C": continue
            if r["ref_mod_strand"] not in ("+","-") or int(r["base_qual"])<20: continue
            pos=int(r["ref_position"])-(r["ref_mod_strand"]=="-")
            key=(ref[r["chrom"]]<<32)|pos
            if key not in selected:continue
            p=float(r["mod_qual"])
            if p>=.8 or p<=1-.8:
                records.setdefault((r["read_id"],selected[key]),p>=.8)
        if [x.wait() for x in pipe]!=[0,0,0]:raise RuntimeError("Check "+str(folder/"link.log"))
    ids={k[0]:-1 for k in records}
    i=0
    with pysam.AlignmentFile(bam,"rb",threads=3) as source:
        for a in source:
            if a.flag&3844 or a.mapping_quality<20 or a.reference_name not in CHROMS:continue
            key=a.query_name
            if key in ids:
                if ids[key]!=-1:raise ValueError("Multiple primary alignments of a marker read")
                ids[key]=i
            i+=1
    n=sum(1 for _ in (folder/"reads.tsv").open())
    assert i==n and min(ids.values())>=0
    read=np.array([ids[key] for key,k in records],dtype=np.int32)
    site=np.array([k for key,k in records],dtype=np.int32)
    state=np.array(list(records.values()))
    assert profiles(read,site,state)==expected, (sid,len(state),sum(expected.values()))
    np.savez_compressed(output,read=read,site=site,modified=state,feature=features[site])
    stamp.write_text(json.dumps(signature,indent=2)+"\n")
    bed.unlink()
    print(sid,len(ids),"linked reads",len(state),"calls",flush=True)

if __name__=="__main__":
    blood=pd.read_table(OUT/"clinical.tsv").query("domain=='blood'")
    jobs=pd.read_table(ROUTES).merge(blood[["sample"]],on="sample")
    assert len(jobs)==16 and jobs["sample"].is_unique
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(link,jobs[["sample","analysis_modbam"]].itertuples(index=False,name=None)))
