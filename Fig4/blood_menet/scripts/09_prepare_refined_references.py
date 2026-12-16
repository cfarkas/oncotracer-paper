#!/usr/bin/env python3
"""Prepare expanded blood references, independent tests and a larger marker universe."""
import argparse, collections, concurrent.futures, gzip, importlib.util, json, os, shutil, sys
from pathlib import Path
import numpy as np
import pandas as pd
import pysam
from pyliftover import LiftOver
from refined_common import *

def metadata(acc):
 path=BASE/"cache"/f"{acc}_metadata.json"
 if path.exists():return json.loads(path.read_text())
 rows=[];current=None
 with gzip.open(ROOT/"blood_menet/metadata"/f"{acc}_family.soft.gz","rt",errors="replace") as f:
  for line in f:
   if line.startswith("^SAMPLE"):
    if current is not None:rows.append(current)
    current={"sample":line.strip().partition(" = ")[2]}
   elif current is not None and line.startswith("!Sample_") and " = " in line:
    key,_,value=line.rstrip("\r\n").partition(" = ")
    current.setdefault(key[8:],[]).append(value)
 if current is not None:rows.append(current)
 write_json(path,rows)
 return rows

def curate():
 records=read_tsv(PREVIOUS/"inputs/reference_profiles.tsv")
 for row in records:row.update(role="train",origin="expanded_v1",donor=row["donor"],fold=int(row["fold"]))
 exclusions=[]
 for study in ["GSE35069","GSE49667","GSE63409"]:
  for item in metadata(study):
   fields=characteristics(item);source=" ".join(item.get("source_name_ch1",[]))
   broad=fine="";role="train";donor=fields.get("donor id",fields.get("subject id",""))
   if study=="GSE35069":
    mapping={"Granulocytes":("Granulocyte",""),"CD4+ T cells":("CD4 T cell",""),
      "CD8+ T cells":("CD8 T cell",""),"CD14+ Monocytes":("Monocyte","Monocyte"),
      "CD19+ B cells":("B cell",""),"CD56+ NK cells":("NK cell","NK cell"),
      "Neutrophils":("Granulocyte","Neutrophil"),"Eosinophils":("Granulocyte","Eosinophil")}
    broad,fine=mapping.get(source,("",""));role="external_sorted_test"
   elif study=="GSE49667":
    broad,fine={"naive":("CD4 T cell","Naive CD4 T cell"),
       "rTreg":("CD4 T cell","Regulatory T cell")}.get(source,("",""))
   else:
    phenotype=fields.get("phenotype","").split(" (")[0]
    if fields.get("subject status","")=="normal":
     fine={"HSC":"HSC/MPP","MPP":"HSC/MPP","L-MPP":"Lymphoid progenitor",
       "CMP":"Myeloid progenitor","GMP":"Myeloid progenitor","MEP":"Myeloid progenitor"}.get(phenotype,"")
     broad="Progenitor" if fine else ""
    else:
     broad="AML reference population";fine=phenotype;role="leukemia_challenge"
   if not broad:
    exclusions.append(dict(study=study,sample=item["sample"],reason="Mixed, stimulated, or phenotype outside the prespecified taxonomy",source_name=source))
    continue
   sourcefile=(BASE/"raw_data/GSE63409_series_matrix.txt.gz") if study=="GSE63409" else ROOT/"blood_menet/metadata"/f"{study}_family.soft.gz"
   records.append(dict(id=item["sample"],study=study,kind="geo_processed_array",source=str(sourcefile),sha256="",
      matrix_row=-1,broad=broad,fine=fine,donor=donor,group=study+":"+donor if donor else study+":unresolved_donors",
      donor_status="GEO subject/donor identifier" if donor else "Entire study excluded from fitting",
      fold=-2 if role!="train" else 2,label_evidence=json.dumps(dict(source=source,characteristics=fields),ensure_ascii=False),
      purity="Published sorted population; exact purity not supplied",source_sample=" ".join(item.get("title",[])),
      units="mean observed array beta per region; observations are probes, not read counts",role=role,origin="new_reference"))
 write_tsv(BASE/"inputs/reference_profiles.tsv",records)
 write_tsv(BASE/"source_data/reference_exclusions.tsv",exclusions)
 return records

def candidate_regions():
 path=BASE/"inputs/candidate_regions.tsv";out=BASE/"cache/probe_coordinates.npz";receipt=out.with_suffix(".json")
 coords=PREVIOUS/"cache/epic_coordinates_hg19.tsv"
 chain=ROOT/"inputs/references/hg19ToHg38.over.chain.gz"
 inputs=dict(coordinates=stamp(coords),chain=stamp(chain),published_regions=stamp(PAPER/"Supp3/inputs/menet_regions.tsv"))
 if receipt.exists() and out.exists() and path.exists():
  old=json.loads(receipt.read_text())
  if old["inputs"]==inputs:
   verify(old["output"]);verify(old["regions"])
   z=load_npz(out);return read_tsv(path),dict(zip(z["probe"].tolist(),z["feature"].tolist()))
 print("Mapping full array probe universe to reference-confirmed hg38 CpGs",flush=True)
 frame=pd.read_csv(coords,sep="\t");lift=LiftOver(str(chain));mapped=[]
 lengths,offsets,_=structure()
 with pysam.FastaFile(str(REFERENCE)) as fa:
  for chrom,g in frame.groupby("chr",sort=False):
   if chrom not in CHROMS:continue
   sequence=fa.fetch(chrom).upper()
   for row in g.itertuples(index=False):
    matches=lift.convert_coordinate(chrom,int(row.pos)-1)
    if len(matches or [])!=1:continue
    ch,pos,strand,_=matches[0];pos=int(pos)
    if ch!=chrom:continue
    anchor=pos if sequence[pos:pos+2]=="CG" else pos-1 if pos>0 and sequence[pos-1:pos+1]=="CG" else -1
    if anchor<0 or anchor//1000!=(anchor+1)//1000:continue
    mapped.append((str(row.probe),ch,anchor))
 bins={(r["chrom"],int(r["start"])) for r in read_tsv(PAPER/"Supp3/inputs/menet_regions.tsv")}
 bins.update((chrom,(pos//1000)*1000) for _,chrom,pos in mapped)
 ordered=sorted(bins,key=lambda x:(CHROMS.index(x[0]),x[1]))
 rows=[dict(feature_id=f"{c}:{s}-{s+1000}",chrom=c,start=s,end=s+1000,global_bin=offsets[c]+s//1000) for c,s in ordered]
 write_tsv(path,rows);lookup={item:i for i,item in enumerate(ordered)}
 probe=np.array([x[0] for x in mapped]);feature=np.array([lookup[(c,p//1000*1000)] for _,c,p in mapped],np.int32)
 np.savez_compressed(out,probe=probe,feature=feature,chrom=np.array([x[1] for x in mapped]),anchor=np.array([x[2] for x in mapped],np.int64))
 write_json(receipt,dict(inputs=inputs,output=stamp(out),regions=stamp(path),mapped_probes=len(mapped),candidate_regions=len(rows)))
 return rows,dict(zip(probe.tolist(),feature.tolist()))

def soft_arrays(study,records,regions,mapping):
 out=BASE/"cache"/f"{study}_arrays.npz";rec=out.with_suffix(".json")
 source=ROOT/"blood_menet/metadata"/f"{study}_family.soft.gz"
 chosen={r["id"]:i for i,r in enumerate(records)}
 identity=dict(source=stamp(source),regions=stamp(BASE/"inputs/candidate_regions.tsv"),ids=list(chosen),script=sha(__file__))
 if rec.exists() and out.exists():
  old=json.loads(rec.read_text())
  if old["inputs"]==identity:verify(old["output"]);return out
 sums=np.zeros((len(records),len(regions)),np.float64);n=np.zeros(sums.shape,np.int32)
 current=None;active=False;header=None;qc=collections.Counter()
 with gzip.open(source,"rt",errors="strict") as handle:
  for line in handle:
   if line.startswith("^SAMPLE"):
    current=chosen.get(line.strip().partition(" = ")[2]);active=False
   elif line.startswith("!sample_table_begin"):active=current is not None;header=None
   elif line.startswith("!sample_table_end"):active=False
   elif active:
    fields=line.rstrip("\r\n").split("\t")
    if header is None:
     header=fields
     if "ID_REF" not in header or "VALUE" not in header:raise ValueError("Unknown GEO sample table schema")
     continue
    if len(fields)!=len(header):raise ValueError("Malformed GEO array table")
    fid=mapping.get(fields[header.index("ID_REF")])
    if fid is None:continue
    try:value=float(fields[header.index("VALUE")]);p=float(fields[header.index("Detection Pval")])
    except (ValueError,IndexError):continue
    if not np.isfinite(value) or not np.isfinite(p) or p>=.05:continue
    if not 0<=value<=1:raise ValueError("GEO VALUE is not a methylation beta")
    sums[current,fid]+=value;n[current,fid]+=1;qc["accepted_probes"]+=1
 beta=np.divide(sums,n,out=np.full(sums.shape,np.nan),where=n>0).astype(np.float32)
 np.savez_compressed(out,beta=beta,observations=n,ids=np.array(list(chosen)))
 write_json(rec,dict(inputs=identity,output=stamp(out),qc=dict(qc),detection_p_threshold=.05,probes_are_not_reads=True))
 print("Prepared",study,len(records),"profiles",flush=True);return out

def matrix_arrays(records,regions,mapping):
 out=BASE/"cache/GSE63409_arrays.npz";rec=out.with_suffix(".json");source=BASE/"raw_data/GSE63409_series_matrix.txt.gz"
 if not source.exists():raise FileNotFoundError("GSE63409 processed matrix is still missing: "+str(source))
 identity=dict(source=stamp(source),regions=stamp(BASE/"inputs/candidate_regions.tsv"),ids=[r["id"] for r in records],script=sha(__file__))
 if out.exists() and rec.exists():
  old=json.loads(rec.read_text())
  if old["inputs"]==identity:verify(old["output"]);return out
 ids=[r["id"] for r in records];sums=np.zeros((len(ids),len(regions)),np.float64);n=np.zeros(sums.shape,np.int32)
 with gzip.open(source,"rt") as f:
  for line in f:
   if line.startswith("!series_matrix_table_begin"):break
  header=next(f).rstrip().replace('"',"").split("\t")
  columns=[header.index(sid) for sid in ids]
  for line in f:
   if line.startswith("!series_matrix_table_end"):break
   fields=line.rstrip("\r\n").replace('"',"").split("\t");fid=mapping.get(fields[0])
   if fid is None:continue
   values=np.array([float(fields[i]) if fields[i].lower() not in ["","null","na","nan"] else np.nan for i in columns])
   valid=np.isfinite(values)
   if np.any(valid&((values<0)|(values>1))):raise ValueError("Invalid GSE63409 beta")
   sums[valid,fid]+=values[valid];n[valid,fid]+=1
 beta=np.divide(sums,n,out=np.full(sums.shape,np.nan),where=n>0).astype(np.float32)
 np.savez_compressed(out,beta=beta,observations=n,ids=np.array(ids))
 write_json(rec,dict(inputs=identity,output=stamp(out),detection_p_values_available=False,
  limitation="Deposited minfi beta values; detection p not in processed matrix. Kept as a separate study and sensitivity stratum."))
 print("Prepared GSE63409",len(ids),"sorted profiles",flush=True);return out

def farlik(records,regions):
 out=BASE/"cache/farlik_donors.npz";receipt=out.with_suffix(".json")
 raws=read_tsv(ROOT/"blood_menet/inputs/reference_profiles.tsv")
 identity=dict(profile_table=stamp(ROOT/"blood_menet/inputs/reference_profiles.tsv"),regions=stamp(BASE/"inputs/candidate_regions.tsv"),
  old_preparation=stamp(ROOT/"blood_menet/provenance/preparation.json"))
 if out.exists() and receipt.exists():
  old=json.loads(receipt.read_text())
  if old["inputs"]==identity:verify(old["output"]);return out
 ix=np.array([int(r["global_bin"]) for r in regions]);groups=[(r["donor"],r["source_sample"]) for r in records]
 M=np.zeros((len(records),len(ix)),np.float64);N=np.zeros_like(M);sources=[]
 for k,row in enumerate(raws):
  p=Path(row["counts"]);rr=json.loads(p.with_suffix(".json").read_text())
  verify(rr["output"])
  if rr["inputs"]["bin_bp"]!=1000 or "hg38 one-based forward-C" not in rr["inputs"]["coordinate"]:raise ValueError("Incompatible cached coordinates")
  original=rr["inputs"]["script"]
  if sha(original["path"])!=original["sha256"]:raise ValueError("Original genome-bin producer is not preserved")
  if Path(rr["inputs"]["raw"]["path"]).resolve()!=Path(row["source"]).resolve():raise ValueError("Reference source differs")
  i=groups.index((row["donor"],row["cell_type"]))
  with np.load(p) as z:M[i]+=z["M"][ix];N[i]+=z["N"][ix]
  sources.append(stamp(p.with_suffix(".json")))
 beta=np.divide(M,N,out=np.full(M.shape,np.nan),where=N>=2).astype(np.float32)
 # Exact agreement on all previously admitted bins protects index and donor identity.
 old=load_npz(ROOT/"blood_menet/inputs/reference_donors.npz")
 lookup={r["feature_id"]:i for i,r in enumerate(regions)}
 oi=np.array([lookup[x] for x in old["features"]])
 for i,row in enumerate(records):
  j=int(row["matrix_row"])
  if not np.array_equal(beta[i,oi],old["beta"][j],equal_nan=True):raise ValueError("Expanded Farlik bins fail frozen input parity")
 np.savez_compressed(out,beta=beta,observations=N.astype(np.float32),ids=np.array([r["id"] for r in records]))
 write_json(receipt,dict(inputs=identity,output=stamp(out),original_feature_parity=True,sources=sources))
 print("Expanded Farlik donors",len(records),flush=True);return out

def bigwig_profile(task):
 row,regions=task
 out=BASE/"cache"/(row["id"]+"_genome.npz");rec=out.with_suffix(".json")
 identity=dict(raw_sha256=row["sha256"],regions=stamp(BASE/"inputs/candidate_regions.tsv"),script=sha(__file__))
 if out.exists() and rec.exists():
  old=json.loads(rec.read_text())
  if old["inputs"]==identity:verify(old["output"]);return str(out)
 spec=importlib.util.spec_from_file_location("expanded_prepare_adapter",Path(__file__).with_name("05_prepare_expanded.py"))
 module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 bw=module.load_bigwig()
 source=Path(row["source"])
 if sha(source)!=row["sha256"]:raise ValueError("WGBS source checksum differs")
 sums=np.zeros(len(regions),np.float64);n=np.zeros(len(regions),np.int32)
 lengths,_,_=structure()
 by={}
 for i,r in enumerate(regions):by.setdefault(r["chrom"],[]).append((int(r["start"])//1000,i))
 with bw.open(str(source)) as f:
  if f.chroms().get("chr1")!=248956422:raise ValueError("Expected hg38 WGBS")
  for chrom,pairs in by.items():
   lookup=np.full((lengths[chrom]+999)//1000,-1,np.int32)
   a=np.array(pairs);lookup[a[:,0]]=a[:,1]
   for start in range(0,lengths[chrom],10_000_000):
    intervals=f.intervals(chrom,start,min(start+10_000_000,lengths[chrom]))
    if not intervals:continue
    positions=np.fromiter((x[0] for x in intervals),np.int64,len(intervals))
    ends=np.fromiter((x[1] for x in intervals),np.int64,len(intervals))
    beta=np.fromiter((x[2] for x in intervals),np.float64,len(intervals))
    valid=(positions>=start)&np.isfinite(beta)&(beta>=0)&(beta<=1)&(ends-positions==2)&(positions//1000==(ends-1)//1000)
    if np.any(np.isfinite(beta)&(beta!=-1)&((beta<0)|(beta>1))):raise ValueError("Invalid WGBS beta")
    indices=lookup[positions[valid]//1000];values=beta[valid];keep=indices>=0
    sums+=np.bincount(indices[keep],weights=values[keep],minlength=len(regions))
    n+=np.bincount(indices[keep],minlength=len(regions)).astype(np.int32)
 beta=np.divide(sums,n,out=np.full(sums.shape,np.nan),where=n>0).astype(np.float32)
 np.savez_compressed(out,beta=beta,observations=n)
 write_json(rec,dict(inputs=identity,output=stamp(out),minus_one_is_missing=True))
 print("Expanded WGBS",row["id"],int((n>0).sum()),flush=True);return str(out)

def salas(records,regions,mapping):
 # Reuse the audited sample names; expand region mapping, preserve probe-p filtering.
 out=BASE/"cache/salas_expanded.npz";receipt=out.with_suffix(".json");source=Path(records[0]["source"])
 identity=dict(source_sha256=records[0]["sha256"],regions=stamp(BASE/"inputs/candidate_regions.tsv"),ids=[r["id"] for r in records],script=sha(__file__))
 if out.exists() and receipt.exists():
  old=json.loads(receipt.read_text())
  if old["inputs"]==identity:verify(old["output"]);return out
 if sha(source)!=records[0]["sha256"]:raise ValueError("Changed Salas array input")
 sums=np.zeros((len(records),len(regions)),np.float64);n=np.zeros(sums.shape,np.int32)
 cols=["ID_REF"]+[col for r in records for col in [r["source_sample"],r["source_sample"]+" Detection Pval"]]
 for frame in pd.read_csv(source,sep="\t",usecols=cols,chunksize=20000):
  ii=frame.ID_REF.map(mapping);keep=ii.notna();target=ii[keep].to_numpy(int)
  for i,row in enumerate(records):
   value=frame.loc[keep,row["source_sample"]].to_numpy(float);pval=frame.loc[keep,row["source_sample"]+" Detection Pval"].to_numpy(float)
   valid=np.isfinite(value)&(value>=0)&(value<=1)&np.isfinite(pval)&(pval<.05)
   np.add.at(sums[i],target[valid],value[valid]);np.add.at(n[i],target[valid],1)
 beta=np.divide(sums,n,out=np.full(sums.shape,np.nan),where=n>0).astype(np.float32)
 np.savez_compressed(out,beta=beta,observations=n,ids=np.array([r["id"] for r in records]))
 write_json(receipt,dict(inputs=identity,output=stamp(out),detection_p_threshold=.05));return out

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument("--workers",type=int,default=4);p.add_argument("--without-marrow-matrix",action="store_true");a=p.parse_args()
 status("preparing_refined_references")
 records=curate();regions,mapping=candidate_regions()
 (BASE/"cache").mkdir(exist_ok=True)
 matrices={}
 for study in ["GSE35069","GSE49667"]:
  subset=[r for r in records if r["study"]==study];path=soft_arrays(study,subset,regions,mapping);z=load_npz(path)
  for i,sid in enumerate(z["ids"]):matrices[str(sid)]=(z["beta"][i],z["observations"][i])
 if not a.without_marrow_matrix:
  subset=[r for r in records if r["study"]=="GSE63409"];path=matrix_arrays(subset,regions,mapping);z=load_npz(path)
  for i,sid in enumerate(z["ids"]):matrices[str(sid)]=(z["beta"][i],z["observations"][i])
 else:records=[r for r in records if r["study"]!="GSE63409"]
 for kind,func in [("frozen_farlik",lambda rr:farlik(rr,regions)),("salas_array",lambda rr:salas(rr,regions,mapping))]:
  subset=[r for r in records if r["kind"]==kind];z=load_npz(func(subset))
  for i,sid in enumerate(z["ids"]):matrices[str(sid)]=(z["beta"][i],z["observations"][i])
 subset=[r for r in records if r["kind"]=="loyfer_bigwig"]
 with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as pool:
  outputs=list(pool.map(bigwig_profile,[(r,regions) for r in subset]))
 for row,out in zip(subset,outputs):
  z=load_npz(out);matrices[row["id"]]=(z["beta"],z["observations"])
 # Replicates of the same donor/state are pooled to avoid overweighting.
 grouped=collections.defaultdict(list)
 for row in records:
  key=(row["study"],row["donor"] or row["id"],row["broad"],row["fine"],row["role"])
  grouped[key].append(row)
 final=[];beta=[];observations=[]
 for key,items in grouped.items():
  B=np.stack([matrices[r["id"]][0] for r in items]);O=np.stack([matrices[r["id"]][1] for r in items])
  den=np.isfinite(B).sum(axis=0);value=np.divide(np.nansum(B,axis=0),den,out=np.full(len(regions),np.nan),where=den>0)
  beta.append(value.astype(np.float32));observations.append(O.sum(axis=0).astype(np.float32))
  row=dict(items[0]);row["id"]=";".join(r["id"] for r in items);row["source_profiles"]=len(items);final.append(row)
 write_tsv(BASE/"inputs/reference_profiles.tsv",final)
 np.savez_compressed(BASE/"inputs/references.npz",beta=np.stack(beta),observations=np.stack(observations),
  **{k:np.array([r[k] for r in final]) for k in ["id","broad","fine","study","group","fold","role","kind"]},
  features=np.array([r["feature_id"] for r in regions]))
 counts=collections.Counter((r["study"],r["role"]) for r in final)
 write_tsv(BASE/"source_data/reference_admission.tsv",[dict(study=k[0],role=k[1],profiles=v) for k,v in sorted(counts.items())])
 write_json(BASE/"provenance/references.json",dict(completed_at=now(),status="complete",script=stamp(__file__),common=stamp(Path(__file__).with_name("refined_common.py")),
  policy=stamp(BASE/"inputs/policy.json"),profiles=len(final),candidate_regions=len(regions),
  new_regions_outside_MEnet=len(regions)-70339,source_receipts=[stamp(f) for f in sorted((BASE/"cache").glob("*.json"))],
  outputs=[stamp(BASE/"inputs"/f) for f in ["references.npz","reference_profiles.tsv","candidate_regions.tsv"]]))
 status("references_complete",profiles=len(final),regions=len(regions));print("Completed refined reference preparation",len(final),len(regions),flush=True)

if __name__=="__main__":main()
