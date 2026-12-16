"""Measure native CpG features from each completed pooled SUP library."""
import csv
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from prepare_inputs import OUT, PAPER, RAW, SAMPLES, clinical, save, stamp

FIG=PAPER/"Fig4"
SUPP=PAPER/"Supp3"
FEATURES=OUT/"features"


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    result=importlib.util.module_from_spec(spec)
    sys.modules[name]=result
    spec.loader.exec_module(result)
    return result


def inventory(sid):
    r=clinical()[sid]
    bam=RAW/sid/"modified_bam"/(sid+"_combined.mod.sorted.bam")
    st=bam.stat()
    sys.path.insert(0,str(PAPER/'Fig1/scripts/lib'))
    from paper_data import DX
    diagnosis=DX[r['workbook_specimen']] if r['domain']=='CNS' else 'Non-oncological control' if r['status']=='normal' else r['diagnosis']
    return dict(library_id="ONT:"+sid,sample=sid,domain=r["domain"],
        analysis_role="control" if r["status"]=="normal" else "tumor",
        specimen_compartment="CNS tissue" if r["domain"]=="CNS" else r["specimen"],
        clinical_diagnosis=diagnosis,
        domain_note="Investigator-confirmed November cohort and specimen",
        bam=str(bam),bam_bytes=st.st_size,bam_mtime_ns=st.st_mtime_ns,original_modbam=str(bam),
        analysis_modbam=str(bam),analysis_caller="pooled_SUPv5.2_CpGv2",
        recall_applied=False,original_bam_bytes=st.st_size,original_bam_mtime_ns=st.st_mtime_ns)


def measure(sid):
    r=inventory(sid)
    call=OUT/"basecalls"/sid/"completed.json";info=json.loads(call.read_text())
    if info["sample"]!=sid or info["outputs"][0]["path"]!=r["bam"] or info["outputs"][0]["bytes"]!=r["bam_bytes"]:
        raise ValueError("BAM differs from the completed pooled callset")
    target=FEATURES/sid
    target.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(FIG/"scripts"))
    gen=module("pool_figure4_extract",FIG/"scripts/02_extract.py")
    depth=module("pool_figure4_depth",FIG/"scripts/05_prepare_depths.py")
    evidence=[call]
    if r["domain"]=="CNS":
        gen.extract(r)
        evidence.append(FIG/"cache"/sid/"extraction.json")
        cns=module("pool_fine_cns",FIG/"cns_fine/analyze.py")
        cns.extraction.BENCH=cns.HERE
        markers=cns.read_tsv(cns.ATLAS)
        bed=''.join(f"{row['chrom']}\t{row['start']}\t{row['end']}\n" for row in markers)
        if (cns.HERE/'inputs/array_markers.bed').read_text()!=bed:
            raise ValueError("Zhou marker order differs from the published CNS atlas")
        coords={(row['chrom'],int(row['start'])):i for i,row in enumerate(markers)}
        *_,receipt=cns.observations('Zhou38',r,{},coords)
        evidence.append(receipt)
    else:
        sys.path.insert(0,str(FIG/"blood_menet/scripts"))
        blood=module("pool_fine_blood_extract",FIG/"blood_menet/scripts/10_prepare_refined_reads.py")
        regions=blood.read_tsv(blood.BASE/"inputs/candidate_regions.tsv")
        blood.extract((r,regions,blood.BASE/"inputs/read_targets.bed"))
        cache=blood.BASE/"cache/reads"/sid
        with np.load(cache/"molecule_CpG_counts.npz") as z:
            x,n,c,m=blood.aggregate_reads(z,len(regions))
        np.savez_compressed(target/"blood_features.npz",sites=n,calls=c,methylated_calls=m,X=x)
        evidence += [cache/"extraction.json",target/"blood_features.npz"]
    (FIG/"cache"/sid).mkdir(exist_ok=True)
    depths=depth.measure(r)
    sys.path.insert(0,str(SUPP/"scripts"))
    menet=module("pool_regional_extract",SUPP/"scripts/01_extract.py")
    features=menet.read_tsv(SUPP/"inputs/menet_regions.tsv")
    qc=menet.extract(r,features,menet.read_tsv(FIG/"inputs/pan39.tsv"),SUPP/"inputs/extract_regions.bed")
    cache=SUPP/"cache"/sid
    with np.load(cache/"molecule_CpG_counts.npz") as z:
        X,counts=menet.feature_vector(z,len(features))
    np.savez_compressed(target/"observed_regions.npz",X=X.reshape(1,-1))
    evidence.extend([cache/"extraction.json",Path(depths["depth_receipt"]),target/"observed_regions.npz"])
    save(target/"measured.json",dict(sample=sid,library=r,depth=depths,regional_qc=qc,
                                     evidence=[stamp(p) for p in evidence]))


def main():
    if len(sys.argv)>1:
        if sys.argv[1] not in SAMPLES:raise ValueError("Unknown specimen")
        measure(sys.argv[1])
        return
    while True:
        pending=[]
        for s in SAMPLES:
            record=FEATURES/s/"measured.json"
            if record.is_file():continue
            if (OUT/"basecalls"/s/"completed.json").is_file():
                subprocess.run([sys.executable,__file__,s],check=True)
            else:pending.append(s)
        if not pending:break
        time.sleep(45)
    save(FEATURES/"all_eight.json",dict(results=[stamp(FEATURES/s/"measured.json") for s in SAMPLES]))


if __name__=="__main__":
    main()
