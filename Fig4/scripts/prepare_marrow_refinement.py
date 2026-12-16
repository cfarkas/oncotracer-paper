"""Genome-wide adult reference discovery, with study-local donor holdouts."""
import argparse,concurrent.futures,collections
import pandas as pd
import pysam
from refinement_common import *

def structure():
 fa=pysam.FastaFile(str(REFERENCE));sizes={c:fa.get_reference_length(c) for c in ['chr'+str(i) for i in range(1,23)]};fa.close()
 offsets={};n=0
 for c,length in sizes.items():offsets[c]=n;n+=(length+999)//1000
 return sizes,offsets,n

def cache_one(rec):
 sizes,offsets,n=structure();dest=BASE/'cache/genome_bins'/(rec['id']+'.npz');out=dest.with_suffix('.json');dest.parent.mkdir(exist_ok=True)
 raw=RAW/rec['path'];inputs=dict(raw=stamp(raw),script=stamp(__file__),bin_bp=1000,coordinate='hg38 one-based forward-C to zero-based; dyad within bin')
 if out.exists() and dest.exists() and load_json(out)['inputs']==inputs and sha(dest)==load_json(out)['output']['sha256']:return
 M=np.zeros(n,dtype=np.int64);N=M.copy();L=read_tsv(ROOT/'inputs/pan39.tsv');LM=np.zeros(len(L),dtype=np.int64);LN=LM.copy();byc={c:[(int(r['start']),int(r['end']),i) for i,r in enumerate(L) if r['chrom']==c] for c in sizes};byc={c:np.array(v,dtype=int) for c,v in byc.items()}
 fa=pysam.FastaFile(str(REFERENCE));seq={};qc=collections.Counter()
 for f in pd.read_csv(raw,sep='\t',header=None,names=['chrom','pos','m','n'],dtype={'chrom':str,'pos':'int64','m':'int64','n':'int64'},chunksize=500000):
  if ((f.m<0)|(f.n<f.m)).any():raise ValueError('Invalid source counts')
  for c,g in f.groupby('chrom',sort=False):
   if c not in sizes:continue
   if c not in seq:seq[c]=np.frombuffer(fa.fetch(c).upper().encode(),dtype=np.uint8)
   pos=g.pos.to_numpy()-1;m=g.m.to_numpy();tot=g.n.to_numpy();valid=(pos>=0)&(pos+1<sizes[c]);safe=np.clip(pos,0,sizes[c]-2)
   valid&=(seq[c][safe]==67)&(seq[c][safe+1]==71);qc['non_reference_CG_excluded']+=int((~valid).sum());qc['reference_CG_rows']+=int(valid.sum())
   p=pos[valid];m=m[valid];tot=tot[valid];good=p%1000<999;ix=offsets[c]+p[good]//1000
   np.add.at(M,ix,m[good]);np.add.at(N,ix,tot[good])
   b=byc[c];k=np.searchsorted(b[:,0],p,side='right')-1;valid=(k>=0)&(p+2<=b[np.maximum(k,0),1]);target=b[k[valid],2]
   np.add.at(LM,target,m[valid]);np.add.at(LN,target,tot[valid])
 fa.close();np.savez_compressed(dest,M=M,N=N,LM=LM,LN=LN)
 write_json(out,dict(inputs=inputs,output=stamp(dest),qc=dict(qc),completed_at=now()));print('Genome reference',rec['id'],rec['label'],int((N>0).sum()),flush=True)

def main():
 p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=12);a=p.parse_args();records=adult_records();train,test,labels=reference_split(records)
 with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers) as pool:list(pool.map(cache_one,records))
 sizes,offsets,n=structure();M=np.zeros((n,len(labels)),dtype=np.int64);N=M.copy();LM=np.zeros((7650,len(labels)),dtype=np.int64);LN=LM.copy()
 for i in train:
  r=records[i];z=np.load(BASE/'cache/genome_bins'/(r['id']+'.npz'));j=labels.index(r['label']);M[:,j]+=z['M'];N[:,j]+=z['N'];LM[:,j]+=z['LM'];LN[:,j]+=z['LN']
 A=np.divide(M,N,out=np.full(M.shape,np.nan),where=N>0);valid=(N>=POLICY['minimum_training_calls_per_class_region']).all(axis=1)&np.isfinite(A).all(axis=1);chosen=set();contrasts=[]
 for i in range(len(labels)):
  for j in range(i+1,len(labels)):
   d=np.abs(A[:,i]-A[:,j]);ids=np.flatnonzero(valid&(d>=.2));order=ids[np.argsort(-d[ids],kind='stable')][:POLICY['regions_per_cell_pair']];chosen.update(map(int,order));contrasts.append(dict(child1=labels[i],child2=labels[j],qualifying_regions=len(ids),selected_regions=len(order)))
 ix=np.array(sorted(chosen));chrs=np.empty(n,dtype=object);starts=np.zeros(n,dtype=np.int64)
 for c,off in offsets.items():length=(sizes[c]+999)//1000;chrs[off:off+length]=c;starts[off:off+length]=np.arange(length)*1000
 rows=[dict(marker_id=f'{chrs[i]}:{starts[i]}-{starts[i]+1000}',chrom=chrs[i],start=int(starts[i]),end=min(int(starts[i]+1000),sizes[chrs[i]]),**dict(zip(labels,map(float,A[i])))) for i in ix]
 write_tsv(BASE/'inputs/adult_genome_regions.tsv',rows);write_tsv(BASE/'source_data/genome_marker_contrasts.tsv',contrasts)
 np.savez_compressed(BASE/'inputs/adult_genome_reference.npz',A=A[ix],M=M[ix],N=N[ix],global_bin=ix,labels=np.array(labels))
 # A separate mixed-study background sensitivity panel includes nucleated erythroid.
 loy=read_tsv(ROOT/'inputs/pan39.tsv');B=np.divide(LM,LN,out=np.full(LM.shape,np.nan),where=LN>0);good=np.isfinite(B).all(axis=1)&(LN>=20).all(axis=1)
 mix=[]
 for i in np.flatnonzero(good):mix.append(dict(marker_id=loy[i]['marker_id'],chrom=loy[i]['chrom'],start=loy[i]['start'],end=loy[i]['end'],**dict(zip(labels,map(float,B[i]))),Erythroid=float(loy[i]['erythrocyte_progenitor'])))
 write_tsv(BASE/'inputs/adult_erythroid_regions.tsv',mix)
 splits=[dict(id=r['id'],label=r['label'],tissue=r['tissue'],cell_number=r['cell_number'],study_local_donor=r['donor'],split='train' if i in set(train) else 'holdout') for i,r in enumerate(records)]
 write_tsv(BASE/'source_data/adult_reference_split.tsv',splits)
 # Select every genuine CpG in the new windows; no per-region beta duplication.
 fa=pysam.FastaFile(str(REFERENCE));points=set()
 for r in rows+mix:
  c=r['chrom'];s=int(r['start']);e=int(r['end']);sequence=fa.fetch(c,s,e).upper();points.update((c,s+i) for i in range(len(sequence)-1) if sequence[i:i+2]=='CG')
 fa.close();ordered=sorted(points,key=lambda x:(int(x[0][3:]),x[1]));(BASE/'inputs/array_markers.bed').write_text(''.join(f'{c}\t{s}\t{s+2}\n' for c,s in ordered))
 write_json(BASE/'provenance/reference_discovery.json',dict(completed_at=now(),script=stamp(__file__),policy=stamp(BASE/'inputs/policy.json'),profiles=len(records),single_cells=sum(r['cell_number']==1 for r in records),training=len(train),heldout=len(test),classes=labels,complete_training_bins=int(valid.sum()),selected_regions=len(rows),hybrid_regions=len(mix),candidate_CpGs=len(points),source_stamps=[stamp(BASE/'cache/genome_bins'/(r['id']+'.json')) for r in records],patient_labels_used=False,adult_only=True,external_erythroid_caveat='Loyfer column in Farlik background; mixed-study sensitivity panel, not an independent reference vote or validated purity atlas.',outputs=[stamp(BASE/'inputs'/x) for x in ['adult_genome_regions.tsv','adult_genome_reference.npz','adult_erythroid_regions.tsv','array_markers.bed']]))
 print('Discovered',len(rows),'genome-wide regions;',len(mix),'erythroid-complete sensitivity regions;',len(points),'CpGs',flush=True)
if __name__=='__main__':main()
