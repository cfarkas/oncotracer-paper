"""Summarize verified CpG calls from the original modBAMs independently of sequence projections."""
import csv
import gzip
import json
import os
from pathlib import Path
import tempfile
import time
import numpy as np

from inventory import ROOT, OUT, require, table, save

CALLS = ROOT/"Fig5/work/regulatory"
DEPTH = ROOT/"Fig5/work/depth"
DT = np.dtype([("read","<u4"), ("pos","<u4"), ("chr","u1"), ("m","u1"), ("h","u1"), ("padding","u1")])


def make(row, sample, genome):
    name = row["library"]
    dest = OUT/"methylation"/(name+".cpg1kb.tsv.gz")
    src = ROOT/row["alignment"]
    meta = json.loads((CALLS/(sample+".json")).read_text())
    require(meta["source"]==[src.name, src.stat().st_size, src.stat().st_mtime_ns], "Stale CpG source")
    require(meta["genome"]==[genome.name, genome.stat().st_size, genome.stat().st_mtime_ns], "Stale reference")
    a = np.memmap(CALLS/(sample+".bin"), dtype=DT, mode="r")
    # Require agreement with the independent per-read index before dropping read identity.
    original = np.loadtxt(DEPTH/sample/"reads.tsv",dtype="i4",ndmin=2)
    require(np.array_equal(original[a["read"],0],a["chr"]), "Read mapping changed")
    m, h = a["m"], a["h"]
    codes = np.select([m>=205, h>=205, m.astype("i2")+h<=50],[2,3,1],0).astype("u1")
    for j, k in enumerate((2,3,1)):
        require(np.array_equal(np.bincount(a["read"][codes==k],minlength=len(original)),original[:,j+2]),
                "State count mismatch")
    with Path(str(genome)+".fai").open() as f:
        lengths={r[0]:int(r[1]) for r in csv.reader(f,delimiter="\t")}
    count=0
    kept=0
    with tempfile.TemporaryDirectory(dir=dest.parent) as td:
        temp=Path(td)/"track.gz"
        with gzip.open(temp,"wt",compresslevel=3) as f:
            f.write("chrom\tstart\tend\tcanonical\t5mC\t5hmC\n")
            for c in range(1,23):
                chrom="chr"+str(c)
                idx=np.flatnonzero((a["chr"]==c)&(codes!=0))
                if not len(idx):
                    continue
                bins=a["pos"][idx]//1000
                z=np.bincount(bins*3+codes[idx]-1,minlength=((lengths[chrom]+999)//1000)*3).reshape(-1,3)
                # Single observations at low depth are noisy. Keep a separate suppression count.
                use=np.flatnonzero(z.sum(1)>=5)
                kept+=int(z[use].sum())
                count+=len(use)
                for i in use:
                    v=z[i]
                    f.write(f"{chrom}\t{i*1000}\t{min(lengths[chrom],i*1000+1000)}\t{v[0]}\t{v[1]}\t{v[2]}\n")
        with gzip.open(temp,"rt") as f:
            require(sum(1 for _ in f)==count+1,"Invalid archive")
        temp.replace(dest)
    return dict(library=name, called=int((codes!=0).sum()), kept=kept, bins=count, release="hold")


def main():
    os.umask(0o077)
    (OUT/"methylation").mkdir(mode=0o700,exist_ok=True)
    ref=Path((OUT/"reference.txt").read_text().strip())
    names={r["library"]:r["library_id"].split(":",1)[1] for r in table(OUT/"key.tsv")}
    result=[]
    for r in table(OUT/"alignments.tsv"):
        if r["platform"]=="ONT":
            result.append(make(r,names[r["library"]],ref))
            print(time.strftime("%F %T"),len(result),"tracks verified",flush=True)
    require(len(result)==27,"Expected 27 ONT libraries")
    save(OUT/"track_counts.tsv",result)


if __name__=="__main__":
    main()
