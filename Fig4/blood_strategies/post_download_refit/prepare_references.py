"""Refresh the paper's donor-audited reference registry from verified collection files."""
import argparse
import gzip
import re
import shutil
import sys
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import pysam
from pyliftover import LiftOver

HERE = Path(__file__).resolve().parent
FIG = HERE.parents[1]
sys.path.insert(0, str(FIG/"blood_menet/scripts"))
import incremental_references as registry
import menet_reference_import as importer
from refined_common import stamp, verify, write_json, now
from numpy.lib.format import open_memmap

PUBLISHED = FIG/"blood_strategies/run_20261128"
FASTA = FIG.parent/"oncotracer_outputs/Illumina_Fresh/reference/references/samurai_hg38/genome.fa"
ASSEMBLY = FIG/"inputs/references"
CHRCODE = {f"chr{i}":i for i in range(1,23)}
SCALE = 1_000_000_000


def index_cpgs(run, features):
    path = run/"reviewed_sources/hg19_panel_cpgs.npz"
    panels = sorted((PUBLISHED/"models").glob("*/encoder_decoder_panel.npz"))
    inputs = [stamp(f) for f in [*panels, ASSEMBLY/"hg19ToHg38.over.chain.gz",
                                   ASSEMBLY/"hg38ToHg19.over.chain.gz", Path(str(FASTA)+".fai"), Path(__file__)]]
    receipt = path.with_suffix(".json")
    if receipt.exists():
        import json
        old = json.loads(receipt.read_text())
        if old["inputs"] != inputs:
            raise ValueError("Source or panel changed since the coordinate index was prepared.")
        verify(old["output"])
    else:
        kept = set()
        for p in panels:
            with np.load(p) as z: kept.update(map(int,z["ix"]))
        backward = LiftOver(str(ASSEMBLY/"hg38ToHg19.over.chain.gz"))
        forward = LiftOver(str(ASSEMBLY/"hg19ToHg38.over.chain.gz"))
        keys, regions = [], []
        with pysam.FastaFile(str(FASTA)) as fasta:
            for i in sorted(kept):
                chrom, start, end = re.fullmatch(r"(chr\w+):(\d+)-(\d+)",features[i]).groups()
                if chrom not in CHRCODE:
                    continue
                start=int(start)
                seq=fasta.fetch(chrom,start,int(end)+1).upper()
                for hit in re.finditer("CG",seq):
                    pos=start+hit.start()
                    a,b=[backward.convert_coordinate(chrom,pos+j) for j in (0,1)]
                    if len(a)!=1 or len(b)!=1:
                        continue
                    c,x,strand,_=a[0]
                    if c!=chrom or b[0][0]!=c or b[0][2]!=strand or abs(x-b[0][1])!=1:
                        continue
                    rev=[forward.convert_coordinate(c,h[0][1]) for h in (a,b)]
                    if any(len(h)!=1 or h[0][:2]!=(chrom,pos+j) for j,h in enumerate(rev)):
                        continue
                    keys.append(CHRCODE[c]*SCALE+min(x,b[0][1]))
                    regions.append(i)
        order=np.argsort(keys)
        keys=np.asarray(keys,np.int64)[order]
        regions=np.asarray(regions,np.int32)[order]
        unique=np.r_[True,keys[1:]!=keys[:-1]] & np.r_[keys[1:]!=keys[:-1],True]
        np.savez_compressed(path,keys=keys[unique],regions=regions[unique])
        write_json(receipt,dict(inputs=inputs,output=stamp(path),reference=str(FASTA),
                                reciprocal_hg38_CpGs=int(unique.sum()),panel_regions=len(kept)))
    with np.load(path) as z:return z["keys"],z["regions"]


def locate(chrom, start, index):
    keys,regions=index
    code=chrom.astype(str).str.replace(r"^chr","",regex=True).map({str(i):i for i in range(1,23)}).fillna(0)
    query=code.to_numpy(dtype=np.int64)*SCALE+np.asarray(start,dtype=np.int64)
    ix=np.searchsorted(keys,query)
    valid=ix<len(keys)
    valid[valid]=keys[ix[valid]]==query[valid]
    return valid,regions[ix[valid]]


def table(stream, **opts):
    return pd.read_csv(stream,sep="\t",chunksize=125000,**opts)


def add_sites(totals,counts,row,indices,depth,ratio):
    usable=(depth>=3)&np.isfinite(ratio)&(ratio>=0)&(ratio<=1)
    ind=indices[usable]
    np.add.at(totals[row],ind,ratio[usable])
    np.add.at(counts[row],ind,1)


def library_groups(study):
    _,records=importer.geo(importer.metadata_path(study))
    selected=[]
    for sid,record in records.items():
        title=record["title"][0]
        if study=="GSE286948":
            match=re.search(r"\(Blood (?:CCR8\+|CD45RA\+) Treg, Blood donor (\d+)\)",title)
            if not match:continue
            label="Regulatory T cell"; donor=match[1]
            column=record["description"][0].removeprefix("Library name: ")
        else:
            match=re.fullmatch(r"(TN|TCM|TEM|TSCM) subject\s*#(\d+)",record["characteristics_ch1"][0].split(": ",1)[1],re.I)
            if not match:raise ValueError("Unmapped CD8 subset in "+sid)
            label="Naive CD8 T cell" if match[1].upper()=="TN" else "Memory CD8 T cell"
            donor=match[2];column=sid
        selected.append(dict(id=sid,group=study+":"+donor,fine=label,column=column))
    if len(selected)!={"GSE286948":6,"GSE98837":8}[study]:
        raise ValueError("Unexpected healthy blood profiles in "+study)
    return selected


def prepare_study(run, study, catalog, features, parent, index, registry_folder):
    import json
    target=registry_folder/(study+".json")
    if target.exists():
        item=json.loads(target.read_text())
        verify(item["matrix"])
        return
    source=[r for r in catalog if r["study"]==study and r["collection"]=="normal_blood" and r["status"] in registry.COMPLETE]
    if len(source)!=(2 if study=="GSE286948" else 1):
        raise ValueError("Missing verified source for "+study)
    directory=run/"reviewed_sources"/study
    directory.mkdir(parents=True,exist_ok=True)
    paths=[importer.resolve_payload(r,directory) for r in source]
    if any(p is None for p in paths):raise ValueError("Missing stored file for "+study)
    rows=library_groups(study)
    totals=np.zeros((len(rows),len(features)),np.float64); counts=np.zeros(totals.shape,np.int32)
    if study=="GSE286948":
        depthfile,= [p for p in paths if "all_read_counts" in p.name]
        methfile,= [p for p in paths if "methylated_read_counts" in p.name]
        columns=["seqnames","start","end",*[r["column"] for r in rows]]
        with table(depthfile,usecols=columns,dtype={"seqnames":str}) as d, table(methfile,usecols=columns,dtype={"seqnames":str}) as m:
            for dep,meth in zip(d,m,strict=True):
                if not dep[columns[:3]].equals(meth[columns[:3]]) or not (dep.end==dep.start+1).all():
                    raise ValueError("Unpaired methylation/coverage dyads in "+study)
                keep,region=locate(dep.seqnames,dep.start-1,index)
                for j,row in enumerate(rows):
                    n=dep.loc[keep,row["column"]].to_numpy(float); k=meth.loc[keep,row["column"]].to_numpy(float)
                    if np.any((k>n)|(k<0)):raise ValueError("Invalid methylated counts")
                    add_sites(totals,counts,j,region,n,np.divide(k,n,out=np.full_like(n,np.nan),where=n>0))
    else:
        ids={r["id"]:j for j,r in enumerate(rows)}
        seen=set()
        with tarfile.open(paths[0]) as tar:
            for mem in tar:
                sid=mem.name.split("_")[0]
                if sid not in ids:continue
                if sid in seen:raise ValueError("Repeated CD8 donor/subset file")
                seen.add(sid)
                with gzip.open(tar.extractfile(mem),"rt") as stream:
                    for part in table(stream,header=None,names=["chr","left","right","methylated","depth","ratio"],dtype={"chr":str}):
                        if not (part.right==part.left+1).all():raise ValueError("Expected one-base BED sites")
                        keep,region=locate(part.chr,part.left,index)
                        add_sites(totals,counts,ids[sid],region,part.depth.to_numpy()[keep],part.ratio.to_numpy()[keep])
        if seen!=set(ids):raise ValueError("Missing CD8 subset file")
    grouped={}
    for i,r in enumerate(rows):grouped.setdefault((r["group"],r["fine"]),[]).append(i)
    output=[]; measured=[]; metadata=[]
    for (group,label),where in grouped.items():
        # Subsets from the same published replicate receive equal weight at each observed region.
        n=counts[where]; b=np.divide(totals[where],n,out=np.full(n.shape,np.nan),where=n>0)
        support=np.isfinite(b).sum(0)
        beta=np.divide(np.nansum(b,axis=0),support,out=np.full(len(features),np.nan),where=support>0)
        output.append(beta.astype(np.float32))
        # Region-level support of a constituent preparation, avoiding duplicate CpGs across subsets.
        measured.append(n.max(0).astype(np.float32))
        metadata.append(dict(id="+".join(rows[i]["id"] for i in where), study=study, group=group,fine=label,broad=parent[label],
                             fold=-2,role="auxiliary_fine_reference",kind="sorted_peripheral_blood_WGBS"))
    if min((v>0).sum() for v in measured)<1: raise ValueError("Empty mapped profile")
    matrix=directory/"references.npz"
    np.savez_compressed(matrix,features=features,beta=output,observations=measured,
                        **{k:np.array([r[k] for r in metadata]) for k in registry.FIELDS})
    evidence=directory/"curation.json"
    write_json(evidence,dict(study=study,metadata=stamp(importer.metadata_path(study)),samples=rows,profiles=metadata,
              observed_regions=[int((n>0).sum()) for n in measured],minimum_CpG_depth=3,
              source="https://pubmed.ncbi.nlm.nih.gov/"+("40670618" if study=="GSE286948" else "28490440")+"/",
              mapping="Measured CpGs on the published fold panels with unique reciprocal hg19/hg38 dyads.",
              study_role="Training only. Published donor or replicate numbers stay grouped within study."))
    write_json(target,dict(schema_version=1,status="ready",domain="blood",assembly="hg38",matrix=stamp(matrix),
               publication_family_studies=[study],sources=[dict(url=r["url"],sha256=r["sha256"]) for r in source],
               review=dict(reviewer="Study-specific sorted blood metadata and reciprocal site mapping", date=now(),
                           evidence=[stamp(evidence),stamp(run/"reviewed_sources/hg19_panel_cpgs.json")],
                           **{k:True for k in registry.CHECKS})))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path);parser.add_argument("--bundles-only",action="store_true")
    args=parser.parse_args();run=args.run.resolve()
    reg=run/"reference_registry";reg.mkdir(parents=True,exist_ok=True)
    (run/"reviewed_sources").mkdir(exist_ok=True)
    importer.prepare_known_downloads()
    for file in registry.REGISTRY.glob("*.json"):shutil.copy2(file,reg/file.name)
    catalog=registry.catalog()
    with np.load(registry.SEED/"inputs/references.npz") as z:
        features=z["features"];parents={str(f):str(b) for f,b in zip(z["fine"],z["broad"]) if f}
    index=index_cpgs(run,features)
    for study in ("GSE286948","GSE98837"):
        print("Mapping sorted donor references from",study,flush=True)
        prepare_study(run,study,catalog,features,parents,index,reg)
    if not args.bundles_only:
        registry.prepare(run,registry=reg)


if __name__=="__main__":
    main()
