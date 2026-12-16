"""Review the same predefined coding bases in all eligible BAMs, regardless of disease label."""
from concurrent.futures import ThreadPoolExecutor
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import json
import sys

import pandas as pd
import pysam

PAPER = Path(__file__).resolve().parents[2]
OUT = PAPER / "analyses/single_layer_diagnosis"
sys.path.insert(0, str(PAPER/"Supp2/scripts"))
from supp2 import pileup, template_bases, POLICY


def coding_positions(annotation, genes):
    # Coordinates in RefGene are zero-based, half-open. Overlapping transcripts count once.
    targets = defaultdict(lambda: defaultdict(set))
    with Path(annotation).open() as handle:
        for line in handle:
            row = line.rstrip().split("\t")
            if len(row)<16 or row[12] not in genes or row[2] not in {f"chr{i}" for i in range(1,23)}:
                continue
            left, right = int(row[6]), int(row[7])
            for start, stop in zip(row[9].rstrip(",").split(","), row[10].rstrip(",").split(",")):
                for pos in range(max(int(start),left), min(int(stop),right)):
                    targets[row[2]][pos].add(row[12])
    assert set.union(*(set.union(*d.values()) for d in targets.values())) == set(genes)
    return targets


def blocks(positions):
    # Batch nearby coding intervals for indexed I/O; only target bases are inspected.
    points = sorted(positions)
    left = right = points[0]
    for point in points[1:]:
        if point-right>12000:
            yield left,right+1
            left=point
        right=point
    yield left,right+1


def inspect(row, targets, fasta):
    counts = Counter()
    variants = []
    with pysam.AlignmentFile(row.bam,"rb") as bam, pysam.FastaFile(fasta) as ref:
        for chrom, positions in targets.items():
            if chrom not in bam.references:
                raise ValueError(f"{row.library_id}: missing {chrom}")
            for start,end in blocks(positions):
                seq = ref.fetch(chrom,start,end).upper()
                for col in pileup(bam, chrom,start,end):
                    pos = col.reference_pos
                    if pos not in positions or col.nsegments<3:
                        continue
                    if col.nsegments>=POLICY["max_pileup_depth"]:
                        raise ValueError(f"Saturated pileup in {row.library_id}: {chrom}:{pos+1}")
                    obs=Counter(base for base in template_bases(col).values() if base[0]!="conflict")
                    depth=sum(obs.values())
                    if depth<3:
                        continue
                    counts["coding_bp_dp3"]+=1
                    if depth>=10:
                        counts["coding_bp_dp10"]+=1
                    if depth>=5:
                        counts["coding_bp_dp5"]+=1
                    refbase=seq[pos-start]
                    for alt in "ACGT":
                        if alt==refbase or refbase not in "ACGT":
                            continue
                        forward,reverse=obs[alt,False],obs[alt,True]
                        if min(forward,reverse)<1:
                            continue
                        stringent=depth>=10 and forward+reverse>=3
                        variants.append(dict(library_id=row.library_id,chrom=chrom,position_1based=pos+1,ref=refbase,alt=alt,
                            genes=";".join(sorted(positions[pos])),templates=depth,alt_forward=forward,alt_reverse=reverse,
                            stringent=int(stringent)))
                        counts["alternates_dp3_alt2_two_strands"]+=1
                        if stringent:
                            counts["alternates_dp10_alt3_two_strands"]+=1
    total=sum(len(d) for d in targets.values())
    keys=["coding_bp_dp3","coding_bp_dp5","coding_bp_dp10","alternates_dp3_alt2_two_strands","alternates_dp10_alt3_two_strands"]
    return (dict(library_id=row.library_id,target_bp=total,**{k:counts[k] for k in keys}), variants)


def write_tsv(data,path,columns=None):
    frame=pd.DataFrame(data,columns=columns)
    tmp=path.with_suffix(".tsv.tmp")
    frame.to_csv(tmp,sep="\t",index=False)
    tmp.replace(path)


def main():
    cfg=json.loads((PAPER/"Fig2/inputs/config.json").read_text())
    targets=coding_positions(cfg["annotation"],cfg["genes"])
    inv=pd.read_csv(PAPER/"Fig2/source_data/library_inventory.tsv",sep="\t")
    pairs=pd.read_table(PAPER/"Fig2/source_data/cross_platform_concordance.tsv").illumina_library.unique()
    eligible=inv.clinical_diagnosis.str.contains("acute (?:lymphoblastic|myeloid) leukemia",case=False,regex=True) | inv.analysis_role.eq("control")
    libs=inv.loc[(inv.collection.eq("ONT") & eligible) | inv.library_id.isin(pairs)].sort_values("library_id")
    assert len(libs)==23 and 'ONT:LocalLocal2a9e7f04d339fba9' in set(libs.library_id) and libs.library_id.is_unique
    OUT.mkdir(exist_ok=True)
    def run(row):
        result=inspect(row,targets,cfg["reference"])
        print(row.library_id,result[0]["coding_bp_dp10"],flush=True)
        return result
    with ThreadPoolExecutor(max_workers=3) as pool:
        scans=list(pool.map(run,libs.itertuples(index=False)))
    write_tsv([s for s,_ in scans],OUT/"sequence_coverage.tsv")
    write_tsv([v for _,calls in scans for v in calls],OUT/"sequence_alternates.tsv",
              ["library_id","chrom","position_1based","ref","alt","genes","templates","alt_forward","alt_reverse","stringent"])
    def identity(name):
        p=Path(name);stat=p.stat()
        return {"path":str(p),"bytes":stat.st_size,"mtime_ns":stat.st_mtime_ns}
    inputs=[]
    for r in libs.itertuples():
        with pysam.AlignmentFile(r.bam,"rb") as aln:
            assert aln.has_index()
        inputs.append(identity(r.bam))
    receipt={"genes":cfg["genes"],"target_bp":sum(len(d) for d in targets.values()),"libraries":inputs,
             "annotation":identity(cfg["annotation"]),"reference":identity(cfg["reference"]),
             "scan_script_sha256":sha256(Path(__file__).read_bytes()).hexdigest(),
             "definition":"Autosomal RefGene CDS union from the 29 Figure 2 genes. Independent templates, MAPQ >=30 and base quality >=20; alternate allele on both strands. Standard: DP>=10, ALT>=3. Relaxed analytical check: DP>=3, ALT>=2. Uncovered sites are unmeasured. Variants are not assigned somatic origin. Complements the audit of genome-wide caller results and the independent fusion screen."}
    t=OUT/"sequence_receipt.json.tmp";t.write_text(json.dumps(receipt,indent=2)+"\n");t.replace(OUT/"sequence_receipt.json")


if __name__=="__main__":
    main()

