"""Download indexed CpG counts from sorted ONT cortical nuclei (GSE339321)."""
import gzip
import hashlib
import io
import re
import struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from prepare_patterns import HERE, INPUT, archive_range, bgzf_range, read_table, sha, write_json, write_table

DEST=INPUT/'native_sites'


def leaf_chunks(index):
    data=gzip.decompress(gzip.decompress(index))
    inp=io.BytesIO(data)
    def get(fmt):
        return struct.unpack(fmt,inp.read(struct.calcsize(fmt)))
    if inp.read(4)!=b'TBI\x01':
        raise ValueError('Invalid Tabix index')
    nref,fmt,*rest,namesize=get('<8i')
    names=inp.read(namesize).rstrip(b'\0').decode().split('\0')
    assert nref==len(names) and fmt==65536
    bins={}
    for chrom in names:
        current={}
        for i in range(get('<i')[0]):
            key,n=get('<Ii')
            current[key]=[get('<QQ') for _ in range(n)]
        inp.seek(8*get('<i')[0],1)
        bins[chrom]=current
    return bins


def metadata():
    rows=[]
    with gzip.open(INPUT/'GSE339321_family.soft.gz','rt') as f:
        records=f.read().split('^SAMPLE = ')[1:]
    for record in records:
        gsm=record.splitlines()[0].strip()
        donor=re.search(r'; donor=(\d+);',record).group(1)
        cell=re.search(r'!Sample_characteristics_ch1 = cell type: ([^\n]+)',record).group(1).strip()
        url=re.search(r'!Sample_supplementary_file_1 = (\S+\.bed\.gz)',record).group(1).replace('ftp://','https://')
        rows.append(dict(sample=gsm,donor=donor,cell=cell,url=url))
    return rows


def extract(job):
    sample, windows=job
    gsm=sample['sample']
    path=DEST/(gsm+'.npz')
    idx=DEST/(gsm+'.tbi.gz')
    if not idx.exists(): idx.write_bytes(archive_range(sample['url']+'.tbi.gz'))
    bins=leaf_chunks(idx.read_bytes())
    observations=[]; events=[]
    for chrom, start in windows:
        key=4681+(start>>14)
        by_position={}
        for c0,c1 in bins[chrom].get(key,[]):
            a,b=c0>>16,(c1>>16)+65535
            block=archive_range(sample['url'],a,b)
            events.append([chrom,a,b,hashlib.sha256(block).hexdigest()])
            for line in bgzf_range(block,a,c0,c1).splitlines():
                row=line.split(b'\t')
                if row[0].decode()!=chrom or row[5]!=b'+' or row[3] not in (b'h,CG,0',b'm,CG,0'):
                    continue
                pos=int(row[1])
                if not start<=pos<start+16384: continue
                triple=by_position.setdefault(pos,{})
                triple[row[3][:1]]=(int(row[9]),int(row[11]),int(row[12]))
        for pos, pair in by_position.items():
            if set(pair)!={b'm',b'h'}: continue
            n,m,c=pair[b'm']; nh,h,ch=pair[b'h']
            if n!=nh or c!=ch or m+h+c!=n: raise ValueError((gsm,chrom,pos,pair))
            if n: observations.append((int(chrom[3:]),pos,n,m,h))
    if len(observations)<100: raise ValueError((gsm,len(observations)))
    with path.open('wb') as out:np.savez_compressed(out, counts=np.array(sorted(observations),np.int32))
    write_json(DEST/(gsm+'.json'),dict(**sample,sha256=sha(path),index_sha256=sha(idx),
               windows=windows,ranges=events,sites=len(observations),status='measured CpG site counts'))
    print(gsm,sample['cell'],sample['donor'],len(observations),flush=True)


def main():
    DEST.mkdir(exist_ok=True)
    rows=metadata()
    write_table(INPUT/'native_site_sources.tsv',rows)
    windows=[(r['chrom'],(int(r['start'])>>14)<<14) for r in read_table(INPUT/'windows.tsv')[128::256]]
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(extract,[(r,windows) for r in rows]))
    print('All',len(rows),'native site profiles completed',flush=True)


if __name__=='__main__':main()
