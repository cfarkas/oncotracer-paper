"""Bring the study and external cohorts onto the same 200-bp CTCF windows."""
import gzip
import subprocess
import tarfile
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from features import FIG, WORK, OUT8, LOCI, SAMPLES, coords, positions, states, inside, nearest, domain_map, save

ROOT=FIG.parent
PUBLIC=ROOT/'Fig7/raw_data'
CACHE=ROOT/'Fig7/work/public/work'
EXTERNAL=ROOT/'analyses/external_methylomes/results'
TARGETS={'RUNX1':34_640_000,'PDGFRA':54_280_000}
CACHE8=WORK/'external'
CACHE8.mkdir(parents=True,exist_ok=True)


def region_ids(locus,z):
    # Use the domain endpoint closest to the upstream TSS. Only compare with
    # confidently internal positions within the same displayed 2.8-Mb interval.
    ref,_,chrom,start,end=LOCI[locus]
    t,_,endpoints=domain_map(ref)
    key=coords(chrom,TARGETS[locus])
    assert key in endpoints
    within=(z>=coords(chrom,start))&(z<coords(chrom,end))
    ids=np.full(len(z),-1,'i4')
    ids[within&(abs(z-key)<=20_000)]=0
    ids[within&inside(z,t)&(abs(z-endpoints[nearest(z,endpoints)])>=100_000)]=1
    return ids


def save_counts(code,counts):
    np.savez_compressed(CACHE8/(code+'.npz'),counts=counts)


def grch38_indices(a):
    grid=np.load(CACHE/'coordinate_grid.npy',mmap_mode='r')
    mid=coords(a.chr,a.mid)
    cut=(mid[1:]+mid[:-1]-1)//2
    retained=[]
    for i in range(0,len(grid),1_500_000):
        segment=grid[i:i+1_500_000]
        z=coords(segment[:,0],segment[:,1])
        idx=cut.searchsorted(z)
        d=z-mid[idx]
        hit=(d>=-100)&(d<100)
        local=np.zeros(len(z),bool)
        for locus,(_,_,c,lo,hi) in LOCI.items():
            local |= (z>=coords(c,lo))&(z<coords(c,hi))
        use=np.flatnonzero(hit|local)
        retained.append(np.column_stack([use+i,np.where(hit[use],idx[use],-1)]))
    index,slot=np.concatenate(retained).T
    c,p,old=grid[index].T
    z=coords(c,p)
    reg={l:region_ids(l,z) for l in LOCI}
    return index,slot,c,p,old,reg


def our_regions():
    for row in SAMPLES.to_dict('records'):
        sid=row['sample']
        locus='PDGFRA' if row['group']=='CNS' else 'RUNX1'
        _,_,c,lo,hi=LOCI[locus]
        d=positions(sid)
        r=d[(d['chr']==c)&(d['pos']>=lo)&(d['pos']<hi)]
        mark=states(r)
        reg=region_ids(locus,coords(c,r['pos']))
        y=np.array([[np.sum((reg==j)&(mark>0)),np.sum((reg==j)&(mark==2)),np.sum((reg==j)&(mark==3))]
                    for j in (0,1)])
        np.save(CACHE8/(sid+'.npy'),y)


def epi2me(a):
    """Take one early batch per public tumor, using the same study modification decoder."""
    from tf_common import CALL
    sheet=pd.read_csv(PUBLIC/'ONT_2026.11/Barcoded_WGS_barcodes.csv').set_index('sample')
    center=coords(a.chr,a.mid)
    cuts=(center[1:]+center[:-1]-1)//2
    records=[]
    for unit,diagnosis in [('6RC','Oligodendroglioma'),('FLU','Astrocytoma'),('CAF','Meningioma')]:
        barcode=int(sheet.loc[unit,'MultiOmic_4plex_REP1'])
        raw=np.memmap(CACHE/'ont'/f'REP1_barcode{barcode:02d}.bin',mode='r',dtype=CALL)
        calls=states(raw)
        q=calls>0
        z=coords(raw['chr'][q],raw['pos'][q])
        k=cuts.searchsorted(z)
        delta=z-center[k]
        target=(delta>=-100)&(delta<100)
        near=(z>=coords(4,52900000)) & (z<coords(4,55700000))
        loc=region_ids('PDGFRA',z[near])
        out=np.zeros((len(a)+2,3),dtype='i8')
        for col,st in enumerate([1,2,3]):
            hit=calls[q]==st
            out[:-2,col]=np.bincount(k[target & hit],minlength=len(a))
            for j in [0,1]:out[len(a)+j,col]=(hit[near] & (loc==j)).sum()
        out[:,0]=out.sum(1)
        save_counts(unit,out)
        records.append(dict(study='EPI2ME',code=unit,cohort='CNS',tissue='CNS tumor',group=diagnosis,
                            assay='dual',eligible=int(q.sum()),overlap=int(target.sum()),omitted_grouped=0))
    return records


def bedmethyl(index,slot,old,region,n):
    qc=pd.read_table(EXTERNAL/'mapping.tsv')
    clinical=pd.read_table(EXTERNAL/'cohort.tsv').set_index('sample')
    records=[]
    for row in qc.itertuples():
        study=row.study
        code=row.sample
        if study=='GSE280090':
            m=clinical.loc[code]
            tissue=m.material
            group=m.lineage
            kind='dual'
        else:
            assert study=='GSE304784'
            tissue='PBMC'
            group='Older adults'
            kind='single'
        raw=np.memmap(CACHE/f'{code}.counts',dtype='<u2',mode='r').reshape(-1,3)
        assert raw.shape[0]==27660298
        assert int(raw[:,0].sum())==row.mapped_calls
        values=raw[index].astype('i8')
        assert (values[:,0]>=values[:,1]+values[:,2]).all()
        if kind=='single':assert not values[:,2].any()
        sums=np.zeros((n+2,3),'i8')
        for j in range(3):
            ok=slot>=0
            sums[:n,j]=np.bincount(slot[ok],weights=values[ok,j],minlength=n)
            for k in (0,1):sums[n+k,j]=values[region==k,j].sum()
        save_counts(code,sums)
        records.append(dict(study=study,code=code,cohort='Blood / marrow',tissue=tissue,
                            group=group,assay=kind,eligible=row.positive_rows,overlap=int((values[:,0]>0).sum()),
                            omitted_grouped=0))
    print('Verified both public blood sources',len(records),flush=True)
    return records


def cns(c,old,slot,region,n):
    # Shared cytosines have intact, unambiguous hg38-to-hg19 dyad coordinates.
    use=(old>=0)&((slot>=0)|(region>=0))
    table=np.stack([c,old,slot,np.where(region>=0,n+region,-1)],1)[use]
    table=table[np.lexsort((table[:,1],table[:,0]))]
    assert (np.diff(coords(table[:,0],table[:,1]))>0).all()
    lookup=CACHE8/'cortex.idx'
    table.astype('<i4').tofile(lookup)
    exe=CACHE8/'cns_counts'
    subprocess.run(['g++','-O3','-std=c++17',str(FIG/'scripts/public_cns.cpp'),'-lz','-o',str(exe)],check=True)
    gz=PUBLIC/'GSE280038/GSE280038_RAW.tar'
    jobs=[]
    with tarfile.open(gz) as tar:
        for m in tar:
            if m.name.endswith('.methylation_calls_frequency.tsv.gz'):
                jobs.append(('GSE280038',m.name.split('_')[0],m.offset_data,m.size,'Medulloblastoma'))
    records=gzip.open(PUBLIC/'registry/GSE289246.soft.gz','rt').read().split('^SAMPLE = ')[1:]
    for s in records:
        code=s.splitlines()[0]
        fp=list((PUBLIC/'GSE289246').glob(code+'_*.bed.gz'))
        if fp and 'tumor type: Glioblastoma, IDH-wildtype' in s and 'instrument_model = MinION' in s:
            assert len(fp)==1 and 'Assembly: hg19' in s
            jobs.append(('GSE289246',code,fp[0],None,'Glioblastoma'))
    assert len(jobs)==166

    def run(job):
        study,code,offset,size,group=job
        with tempfile.TemporaryDirectory() as tmp:
            src=offset
            if size is not None:
                src=Path(tmp)/'freq.gz'
                with gz.open('rb') as f:
                    f.seek(offset)
                    src.write_bytes(f.read(size))
            dst=Path(tmp)/'calls'
            args=[str(exe),str(lookup),str(src),study,str(n),str(dst)]
            valid,used,skip=map(int,subprocess.check_output(args,text=True).split())
            assert valid>0 and used>0
            v=np.fromfile(dst,dtype='i8').reshape(n+2,2)
            assert (v[:,1]<=v[:,0]).all()
            save_counts(code,v)
            result=dict(study=study,code=code,cohort='CNS',tissue='CNS tumor',group=group,
                        assay='single',eligible=valid,overlap=used,omitted_grouped=skip)
            return result
    rows=[]
    with ThreadPoolExecutor(6) as pool:
        for i,r in enumerate(pool.map(run,jobs)):
            rows.append(r)
            if i%20==0:print('CNS',i+1,len(jobs),flush=True)
    return rows


if __name__=='__main__':
    a=pd.read_table(OUT8/'motifs.tsv.gz')
    a=a[a.eligible].reset_index(drop=True)
    our_regions()
    index,slot,c,p,old,reg=grch38_indices(a)
    print('Indexed',len(index),'CpG dyads',flush=True)
    blood=bedmethyl(index,slot,old,reg['RUNX1'],len(a))
    brain=cns(c,old,slot,reg['PDGFRA'],len(a))
    save(pd.DataFrame(blood+brain+epi2me(a)),'public_inputs')
