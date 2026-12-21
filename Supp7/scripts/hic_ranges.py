"""Extract 50 kb cis contacts from E-MTAB-13122 without downloading entire .hic files.

Only the Juicer v8, hg19, autosomal subset in this archive is supported.
Read the in-file zoom index first, then the blocks along the main diagonal.
Record every HTTP byte range, so a rebuild can validate its public inputs.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
import re
import struct
import time
import zlib

import numpy as np
import requests

from study_paths import RAW8, FIG, WORK

URL = 'https://ftp.ebi.ac.uk/biostudies/fire/E-MTAB-/122/E-MTAB-13122/Files/'
CACHE = RAW8 / 'hic_amltall'
RESULT = WORK / 'hic_amltall'
BIN = 50_000
BAND = 24  # offsets 0..24 bins, up to 1.2 Mb
CHROMS = (21, 9, 5, 11, 4) + tuple(i for i in range(1,23) if i not in (21,9,5,11,4))


def sources():
    s = (RAW8/'blood/biostudies.json').read_text()
    names = re.findall(r'"path"\s*:\s*"(HiC_(?:TALL|AML_ctrl)_\d+\.hic)",\s*"size"\s*:\s*(\d+)',s)
    assert len(names)==9
    return {n:int(size) for n,size in names}


class Reader:
    def __init__(self, data):
        self.data, self.pos = data, 0

    def take(self, fmt):
        fmt = '<'+fmt
        val = struct.unpack_from(fmt, self.data, self.pos)
        self.pos += struct.calcsize(fmt)
        return val[0] if len(val)==1 else val

    def name(self):
        end = self.data.index(b'\0', self.pos)
        value = self.data[self.pos:end].decode('ascii')
        self.pos = end+1
        return value


class Map:
    def __init__(self, name, size, remote=None):
        self.name = name
        self.url = remote or URL+name
        self.size = size
        if size is None:
            self.size = geo_size(self.url)
        self.base = CACHE/name[:-4]
        self.base.mkdir(parents=True,exist_ok=True)
        self.session = requests.Session()
        header=Reader(self.part(0,4096))
        assert header.name()=='HIC' and header.take('i')==8
        pointer=header.take('q')
        assert header.name()=='hg19'
        for _ in range(header.take('i')):
            header.name()
            header.name()
        self.chrom = {header.name().removeprefix('chr'): header.take('i')
                      for _ in range(header.take('i'))}
        index=Reader(self.part(pointer,16384))
        index.take('i')
        self.index={}
        for _ in range(index.take('i')):
            key = index.name()
            self.index[key]=index.take('qi')

    def part(self,start,length):
        end=start+length-1
        assert 0<=start<=end<self.size and 0<length<100_000_000
        path=self.base/f'{start}-{end}.bin'
        if path.exists():
            assert path.stat().st_size==length
            return path.read_bytes()
        for attempt in range(5):
            try:
                with self.session.get(self.url,headers={'Range':f'bytes={start}-{end}',
                     'Accept-Encoding':'identity'},timeout=(12,80),stream=True) as r:
                    r.raise_for_status()
                    if r.status_code!=206 or r.headers.get('Content-Range')!=f'bytes {start}-{end}/{self.size}':
                        raise ValueError(f'Unexpected range for {self.name} {start}-{end}')
                    content=r.content
                    assert len(content)==length
                tmp=path.with_suffix('.partial')
                tmp.write_bytes(content)
                tmp.replace(path)
                return content
            except (requests.RequestException, ValueError, AssertionError):
                if attempt==4:
                    raise
                time.sleep(2**attempt)

    def blocks(self,c):
        idx = list(self.chrom).index(str(c))
        start,length = self.index[f'{idx}_{idx}']
        # The coarser zooms precede the large high-resolution index.
        head=Reader(self.part(start,min(65536,length)))
        assert head.take('ii')==(idx,idx)
        for _ in range(head.take('i')):
            unit=head.name()
            *_,res,width,ncols,n=head.take('i4f4i')
            if unit=='BP' and res==BIN:
                blocks=[]
                for _ in range(n):
                    k,pos,size=head.take('iqi')
                    row,col=divmod(k,ncols)
                    if abs(row-col)*width<=width+BAND:
                        blocks.append((pos,pos+size))
                return sorted(blocks)
            head.pos+=n*16
        raise ValueError(f'No {BIN} bp bins in {self.name}')

    def band(self,c):
        blocks=self.blocks(c)
        n=self.chrom[str(c)]//BIN+1
        values=np.zeros((n,BAND+1),dtype='i4')
        # Read nearby blocks in one range, skipping distant off-diagonal blocks.
        chunks=[]
        for start,stop in blocks:
            if not chunks or start>chunks[-1][-1][1]+100_000:
                chunks.append([])
            chunks[-1].append((start,stop))
        for chunk in chunks:
            lo=chunk[0][0]
            raw=self.part(lo,chunk[-1][1]-lo)
            for start,stop in chunk:
                decode(zlib.decompress(raw[start-lo:stop-lo]),values)
        assert values.sum()>0
        return values


def decode(data,out):
    r=Reader(data)
    n,x,y,floating,kind=r.take('iiiBB')
    dtype='<f4' if floating else '<i2'
    if kind==1:
        record=np.dtype([('col','<i2'),('value',dtype)])
        count=0
        for _ in range(r.take('h')):
            dy,k=r.take('hh')
            a=np.frombuffer(data,record,k,r.pos)
            r.pos+=k*record.itemsize
            count+=k
            j=y+dy
            if j<x or j>x+32767+BAND:
                continue
            cols=x+a['col'].astype('i4')
            keep=(cols<=j)&(cols>=j-BAND)
            out[cols[keep],j-cols[keep]]=a['value'][keep]
        assert count==n
    elif kind==2:
        m,width=r.take('ih')
        a=np.frombuffer(data,dtype,m,r.pos)
        r.pos+=a.nbytes
        valid=np.isfinite(a) if floating else a!=-32768
        assert valid.sum()==n
        j,i=np.divmod(np.flatnonzero(valid),width)
        i+=x
        delta=j+y-i
        keep=(delta>=0)&(delta<=BAND)
        out[i[keep],delta[keep]]=a[valid][keep]
    else:
        raise ValueError(kind)
    assert r.pos==len(data)


def geo_size(url):
    cache = CACHE/(url.rsplit('/',1)[-1]+'.size')
    if not cache.exists():
        for attempt in range(4):
            try:
                with requests.get(url,headers={'Range':'bytes=0-127'},stream=True,timeout=30) as r:
                    r.raise_for_status()
                    assert r.status_code==206 and r.content[:4]==b'HIC\0'
                    cache.write_text(str(int(r.headers['Content-Range'].split('/')[-1])))
                    break
            except requests.RequestException:
                if attempt==3:
                    raise
                time.sleep(2**attempt)
    return int(cache.read_text())


def bcell_maps(series):
    """Use only diagnostic B-ALL in GSE222679. Omit cell lines in GSE243299."""
    path=RAW8/(series+'_family.soft.gz')
    if not path.exists():
        r=requests.get(f'https://ftp.ncbi.nlm.nih.gov/geo/series/{series[:-3]}nnn/{series}/soft/{path.name}', timeout=60)
        r.raise_for_status()
        path.write_bytes(r.content)
    result=[]
    for s in gzip.open(path,'rt').read().split('^SAMPLE = ')[1:]:
        if series=='GSE222679':
            keep=': Diagnosis\n' in s and ': B-ALL\n' in s
        else:
            keep=': Primary B-ALL\n' in s or ': Healthy BM\n' in s
        if not keep:
            continue
        urls=[l.split('= ')[-1].replace('ftp:','https:') for l in s.splitlines()
              if l.startswith('!Sample_supplementary_file') and l.endswith('.hic')]
        if not urls:
            continue
        url,=urls
        assert url.startswith('https://ftp.ncbi.nlm.nih.gov/geo/samples/')
        name=url.rsplit('/',1)[-1]
        assert re.fullmatch(r'GSM\d+_[\w-]+\.hic',name)
        group='Healthy BM' if ': Healthy BM\n' in s else 'B-ALL'
        result.append((name,None,url,series,group))
    assert len(result)==(12 if series=='GSE222679' else 31),len(result)
    return result


def extract(item):
    name,size,*args=item
    url,series,group=args or (URL+name,'E-MTAB-13122','T-ALL' if 'TALL' in name else 'AML')
    m=Map(name,size,url)
    dest=RESULT/(name[:-4]+'.npz')
    arrays={}
    for c in CHROMS:
        arrays[str(c)]=m.band(c)
        if c in [21,4,22]:
            print(name, len(arrays), 'chromosomes',flush=True)
    np.savez_compressed(dest,**arrays)
    manifest={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(m.base.glob('*.bin'))}
    return dict(url=url,bytes=m.size,sha256=manifest) if not args else dict(url=url,bytes=m.size,sha256=manifest,series=series,group=group)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--probe',action='store_true')
    parser.add_argument('--geo',choices=['GSE222679','GSE243299'])
    args=parser.parse_args()
    RESULT.mkdir(exist_ok=True,parents=True)
    if args.probe:
        m=Map(*bcell_maps(args.geo)[0][:3]) if args.geo else Map(*next(iter(sources().items())))
        for c in (21,1):
            blocks=m.blocks(c)
            print(c,len(blocks),sum(b-a for a,b in blocks),flush=True)
            print(m.band(c).sum(0))
    else:
        with ThreadPoolExecutor(max_workers=5) as pool:
            report=list(pool.map(extract,bcell_maps(args.geo) if args.geo else sources().items()))
        path=FIG/'provenance'/('hic_ranges'+('_'+args.geo if args.geo else '')+'.json')
        if path.exists():
            assert json.loads(path.read_text())==report
        else:
            path.write_text(json.dumps(report,indent=2)+'\n')
