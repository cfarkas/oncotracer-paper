"""Extract donor-labelled, intact GRCh38 methylation patterns from indexed GEO files."""
import csv
import gzip
import hashlib
import io
import json
import os
import struct
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import openpyxl
import pysam

HERE = Path(__file__).resolve().parent
FIG = HERE.parent
INPUT = HERE / "inputs"
CACHE = INPUT / "patterns"
LOYFER = FIG / "raw_data/blood_methylomes_1TB/GSE186458"
WIDTH = 16
BLOOD = {"B cells": "B cells", "T helper(CD4+) cells": "CD4 T", "T cytotoxic (CD8+) cells": "CD8 T",
         "Monocytes": "Monocytes", "NK": "NK", "Granulocytes": "Granulocytes",
         "Erythrocyte progenitors": "Erythroid progenitors"}
CNS = {"Neuronal": "Neurons", "Oligodendrocytes": "Oligodendrocytes"}


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def write_table(path, rows):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def read_table(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f, delimiter="\t"))


def archive_range(url, a=None, b=None):
    with tempfile.TemporaryDirectory(prefix="fig4-read-range-") as tmp:
        dest = Path(tmp) / "bytes"
        args = ["curl", "-fsSL", "--connect-timeout", "12", "--max-time", "65", "--retry", "2",
                "--max-filesize", str(20000000 if a is None else b-a+1), "--output", str(dest), "-w", "%{http_code}"]
        if a is not None:
            args.extend(["--range", f"{a}-{b}"])
        code = subprocess.check_output([*args, url], text=True).strip()
        data = dest.read_bytes()
        if (a is not None and (code != "206" or len(data) != b-a+1)) or (a is None and code != "200"):
            raise ValueError((url, a, b, code, len(data)))
        return data


def index_bins(binary):
    inp = io.BytesIO(gzip.decompress(binary))
    def get(fmt):
        return struct.unpack(fmt, inp.read(struct.calcsize(fmt)))
    if inp.read(4) != b"CSI\x01":
        raise ValueError("Invalid CSI index")
    shift, depth, size = get("<iii")
    aux = inp.read(size)
    fmt, seq_col, start_col, end_col = struct.unpack_from("<4i", aux)
    if (fmt, seq_col, start_col, end_col) != (0, 1, 2, 2) or shift != 12:
        raise ValueError("Unexpected PAT index schema")
    names = aux[28:].rstrip(b"\x00").decode().split("\x00")
    nref, = get("<i")
    assert nref == len(names)
    records = {}
    for chrom in names:
        nbin, = get("<i")
        bins = {}
        for _ in range(nbin):
            key, offset, count = get("<IQi")
            chunks = [get("<QQ") for _ in range(count)]
            bins[key] = chunks
        records[chrom] = bins
    return records, ((1 << (3*depth))-1)//7


def source_rows():
    geo = gzip.open(INPUT / "GSE186458_family.soft.gz", "rt").read()
    published = {}
    workbook = openpyxl.load_workbook(INPUT / "Loyfer_supplementary_tables.xlsx", read_only=True, data_only=True)
    for row in workbook["Table S1"].iter_rows(min_row=4, values_only=True):
        if row[0]:
            published[row[0]] = row
    rows = []
    for section in geo.split("^SAMPLE = ")[1:]:
        lines = section.splitlines()
        title = next(s.split(" = ", 1)[1] for s in lines if s.startswith("!Sample_title"))
        if title not in published:
            continue
        record = published[title]
        tissue, cell, donor = record[2], record[3], str(record[11])
        target = CNS.get(cell) if tissue == "Brain" else BLOOD.get(cell) if tissue in ("Blood","Bone marrow") else None
        if not target or donor in ("None", "NA", ""):
            continue
        url = next(s.split(" = ",1)[1].replace("ftp://","https://") for s in lines
                   if s.startswith("!Sample_supplementary_file") and s.endswith(".hg38.pat.gz"))
        domain = "CNS" if tissue=="Brain" else "Blood"
        rows.append(dict(sample=lines[0], title=title, tissue=domain, cell=target, donor=donor,
                         age=record[8], chemistry="combined bisulfite CpG", url=url))
    return rows


def windows():
    """Choose an index tile near one third of the chromosome length without consulting methylation."""
    out = INPUT / "windows.tsv"
    block = LOYFER / "GSE186458_blocks.s207.hg38.bed.gz"
    idx = CACHE / "atlas_blocks.tbi"
    idx.write_bytes(gzip.decompress((block.parent/(block.name+".tbi.gz")).read_bytes()))
    ref = json.loads((FIG / "cpg_calling/inputs/hg38_lr_hq.json").read_text())["inputs"]["reference"]["path"]
    result = []
    with pysam.TabixFile(str(block), index=str(idx)) as tab, pysam.FastaFile(ref) as genome:
        for i in range(1,13):
            chrom = "chr" + str(i)
            mid = genome.get_reference_length(chrom) // 3
            row = next(tab.fetch(chrom, mid, genome.get_reference_length(chrom))).split()
            ordinal = int(row[3])
            begin = ((ordinal-1)//4096)*4096+1
            # Record positions for the 256 neighbouring 16-CpG model windows.
            center = int(row[1]) - 1  # The published block coordinates use one-based cytosines.
            extent = 1200000
            while True:
                lo = max(0, center-extent)
                seq = genome.fetch(chrom,lo,center+extent).upper().encode()
                bases = np.frombuffer(seq, dtype="S1")
                coords = np.flatnonzero((bases[:-1]==b"C") & (bases[1:]==b"G")) + lo
                anchor = np.searchsorted(coords, center)
                if anchor >= len(coords) or coords[anchor]!=center:
                    raise ValueError(("Mismatch with hg38 CpG index",row))
                first = anchor + begin - ordinal
                if first >= 0 and first+4096 <= len(coords):
                    break
                extent *= 2
            for j in range(0,4096,WIDTH):
                result.append(dict(region=len(result), chrom=chrom, first_cpg=begin+j,
                                   start=int(coords[first+j]),end=int(coords[first+j+WIDTH-1])+1))
    write_table(out,result)
    return result


def bgzf_range(data, start, c0, c1):
    """Slice a CSI virtual interval. Each decompressed block checks its gzip CRC."""
    at = (c0>>16)-start
    end_block = (c1>>16)-start
    blocks=[]
    while at < end_block or (at==end_block and c1 & 65535):
        if data[at:at+4]!=b"\x1f\x8b\x08\x04":
            raise ValueError("Invalid BGZF boundary")
        length = struct.unpack_from("<H",data,at+16)[0]+1
        plain = gzip.decompress(data[at:at+length])
        left = (c0 & 65535) if at == (c0>>16)-start else 0
        right = (c1 & 65535) if at == end_block else len(plain)
        blocks.append(plain[left:right])
        at += length
    return b"".join(blocks)


def extract(job):
    meta, tiles, recipe = job
    gsm, url = meta["sample"], meta["url"]
    save = CACHE / (gsm+".npz")
    log = CACHE / (gsm+".json")
    if log.exists() and save.exists():
        prior = json.loads(log.read_text())
        if prior["recipe"]==recipe and prior["sha256"]==sha(save):
            return
    ixfile = CACHE / (gsm+".csi")
    if not ixfile.exists():
        ixfile.write_bytes(archive_range(url+".csi"))
    index, base = index_bins(ixfile.read_bytes())
    local = LOYFER / url.split("/")[-1]
    tuples=[]
    events=[]
    for chrom, start, first_region in tiles:
        segments = index[chrom].get(base + ((start-1)>>12),[])
        if not segments:
            continue
        for c0,c1 in segments:
            a, b = c0>>16, (c1>>16)+65535
            if local.is_file():
                with local.open("rb") as f:
                    f.seek(a)
                    block = f.read(b-a+1)
            else:
                block = archive_range(url,a,b)
            lines = bgzf_range(block,a,c0,c1)
            events.append([chrom,a,b,hashlib.sha256(block).hexdigest()])
            for line in lines.splitlines():
                words = line.split(b"\t")
                pos = int(words[1])-start
                if not (0 <= pos < 4096) or words[0].decode()!=chrom:
                    continue
                offset = pos % WIDTH
                pattern = words[2][:WIDTH-offset].upper()
                coded = sum((1 << (offset+k)) for k,v in enumerate(pattern) if v in (67,84))
                if not coded:
                    continue
                m = sum((1 << (offset+k)) for k,v in enumerate(pattern) if v==67)
                tuples.append((first_region+pos//WIDTH,coded,m,int(words[3])))
    arr=np.asarray(tuples,np.int64)
    if arr.ndim!=2 or len(arr)<100:raise ValueError(("Insufficient molecule patterns",gsm))
    # Bound storage uniformly across abundant windows without changing PAT multiplicity.
    rng=np.random.default_rng(int(gsm[3:]))
    pieces=[]
    for group in np.split(arr,np.flatnonzero(np.diff(arr[:,0]))+1):
        counts=group[:,3]
        if counts.sum()>100:
            counts=rng.multivariate_hypergeometric(counts,100)
        pieces.append(np.repeat(group[:,:3],counts,axis=0))
    sample=np.concatenate(pieces).astype(np.uint16)
    tmp=save.with_suffix(".partial")
    with tmp.open("wb") as f:np.savez_compressed(f,reads=sample)
    tmp.replace(save)
    write_json(log,dict(sample=gsm,recipe=recipe,url=url,index_sha256=sha(ixfile),read_windows=events,
                        source_molecules=int(arr[:,3].sum()),stored_molecules=len(sample),sha256=sha(save)))
    print(gsm,meta["tissue"],meta["cell"],len(sample),flush=True)


def main():
    CACHE.mkdir(parents=True,exist_ok=True)
    sources=source_rows()
    write_table(INPUT/"molecule_sources.tsv",sources)
    panel=windows()
    tiles=[(r["chrom"],r["first_cpg"],r["region"]) for r in panel[::256]]
    recipe=[sha(Path(__file__)),sha(INPUT/"windows.tsv"),sha(HERE/"protocol.json")]
    with ProcessPoolExecutor(max_workers=6) as pool:
        list(pool.map(extract,[(s,tiles,recipe) for s in sources]))
    print("Prepared",len(sources),"donor-labelled methylation pattern files",flush=True)


if __name__=="__main__":
    main()
