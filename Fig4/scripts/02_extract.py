"""Stream native modBAMs into molecule-by-marker counts, without copying BAMs."""
import bisect, collections, concurrent.futures, csv, subprocess
import numpy as np
import pysam
from common import *

def normalized_cpg(row):
    if row['mod_code']!='m' or row['canonical_base']!='C' or row['modified_primary_base']!='C':return None
    p=int(row['ref_position']);strand=row['ref_mod_strand']
    if p<0 or strand not in ['+','-']:return None
    return row['chrom'],p-(strand=='-')

def confidence_counts(p):
    if not 0<=p<=1:raise ValueError('Invalid modification probability')
    return [v for threshold in POLICY['thresholds'] for v in (int(p>=threshold or p<=1-threshold),int(p>=threshold))]

class MarkerIndex:
    def __init__(self,rows):
        self.by_chrom={}
        for i,r in enumerate(rows):self.by_chrom.setdefault(r['chrom'],[]).append((int(r['start']),int(r['end']),i))
        self.starts={c:[r[0] for r in v] for c,v in self.by_chrom.items()}
    def hit(self,chrom,pos):
        if chrom not in self.by_chrom:return None
        j=bisect.bisect_right(self.starts[chrom],pos)-1
        if j<0:return None
        s,e,i=self.by_chrom[chrom][j]
        return i if s<=pos and pos+2<=e else None

def extract(sample):
    name=sample['sample'];folder=ROOT/'cache'/name;folder.mkdir(exist_ok=True)
    bed=ROOT/'inputs'/f"{sample['domain']}.bed";models=models_for(sample)
    fingerprint=digest(dict(bam=stamp(sample['bam'],False),bai=stamp(sample['bam']+'.bai'),bed=sha(bed),
        atlases={m:sha(ROOT/'inputs'/f'{m}.tsv') for m in models},policy=POLICY,
        code=sha(__file__),reference=stamp(REFERENCE,False),modkit=subprocess.check_output(['modkit','--version'],text=True).strip()))
    receipt=folder/'extraction.json'
    if receipt.exists():
        old=load_json(receipt)
        if old.get('fingerprint')==fingerprint and all(Path(p['path']).exists() and sha(p['path'])==p['sha256'] for p in old['outputs']):
            print(name,'verified extraction reused',flush=True);return old
    ref=pysam.FastaFile(str(REFERENCE));indexes={m:MarkerIndex(atlas(m)[0]) for m in models}
    counts={m:{} for m in models};read_ids={};seen=set();qc=collections.Counter();commands=[
        ['samtools','view','-b','-q',str(POLICY['mapq']),'-F',str(POLICY['exclude_flags']),'-M','-L',str(bed),sample['bam']],
        ['modkit','adjust-mods','--convert','h','m','--threads','4','--suppress-progress','-','-'],
        ['modkit','extract','full','--reference',str(REFERENCE),'--cpg','--include-bed',str(bed),'--mapped-only','--threads','4','--suppress-progress','-','-']]
    handles=[(ROOT/'logs'/f'{name}.{stage}.log').open('w') for stage in ['samtools','adjust','extract']];procs=[]
    print(name,'extracting original ONT CpGs',flush=True)
    try:
        procs.append(subprocess.Popen(commands[0],stdout=subprocess.PIPE,stderr=handles[0]))
        procs.append(subprocess.Popen(commands[1],stdin=procs[0].stdout,stdout=subprocess.PIPE,stderr=handles[1]));procs[0].stdout.close()
        procs.append(subprocess.Popen(commands[2],stdin=procs[1].stdout,stdout=subprocess.PIPE,stderr=handles[2],text=True));procs[1].stdout.close()
        for row in csv.DictReader(procs[2].stdout,delimiter='\t'):
            qc['extracted_rows']+=1;coord=normalized_cpg(row)
            if coord is None:qc['other_base_or_modification']+=1;continue
            if int(row['base_qual'])<POLICY['baseq']:qc['low_base_quality']+=1;continue
            chrom,pos=coord
            if ref.fetch(chrom,pos,pos+2).upper()!='CG':raise ValueError('Non-reference CpG reached extraction')
            key=(row['read_id'],chrom,pos)
            if key in seen:qc['duplicate_read_CpG_removed']+=1;continue
            seen.add(key);qc['unique_reference_CpG_calls']+=1
            qc['implicit_canonical_calls']+=row['inferred'].lower()=='true'
            probability=float(row['mod_qual']);vals=confidence_counts(probability)
            if not vals[0]:qc['ambiguous_at_all_thresholds']+=1;continue
            read=read_ids.setdefault(row['read_id'],len(read_ids))
            for model,idx in indexes.items():
                marker=idx.hit(chrom,pos)
                if marker is None:continue
                pair=(read,marker)
                if pair not in counts[model]:counts[model][pair]=vals.copy()
                else:counts[model][pair]=[x+y for x,y in zip(counts[model][pair],vals)]
        codes=[p.wait() for p in procs]
        if any(codes):raise RuntimeError(f'Extraction command failure {name}: {codes}; see logs')
    except BaseException:
        for p in procs:
            if p.poll() is None:p.terminate()
        for p in procs:p.wait()
        raise
    finally:
        for h in handles:h.close()
        ref.close()
    outputs=[];summary=[]
    for model,items in counts.items():
        keys=list(items);values=np.array([items[k] for k in keys],dtype=np.int32).reshape((-1,6))
        dest=folder/f'{model}.npz'
        np.savez_compressed(dest,read_idx=np.array([k[0] for k in keys],dtype=np.int32),marker_idx=np.array([k[1] for k in keys],dtype=np.int32),
            n70=values[:,0],m70=values[:,1],n80=values[:,2],m80=values[:,3],n90=values[:,4],m90=values[:,5])
        outputs.append(stamp(dest));good=values[:,2]>0
        summary.append(dict(model=model,reads=len(set(keys[i][0] for i in np.flatnonzero(good))),markers=len(set(keys[i][1] for i in np.flatnonzero(good))),calls=int(values[:,2].sum()),methylated=int(values[:,3].sum())))
    result=dict(fingerprint=fingerprint,sample=name,library_id=sample['library_id'],completed_at=now(),commands=commands,
        bam_identity=stamp(sample['bam'],False),qc=dict(qc),models=summary,outputs=outputs)
    write_json(receipt,result);print(name,summary,flush=True);return result

def main():
    inventory=read_tsv(ROOT/'source_data/library_inventory.tsv')
    order=sorted(inventory,key=lambda r:int(r['bam_bytes']))
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:results=list(pool.map(extract,order))
    write_json(ROOT/'provenance/extraction.json',dict(completed_at=now(),policy=POLICY,receipts=[stamp(ROOT/'cache'/r['sample']/'extraction.json') for r in results]))
    rows=[]
    for r in results:
        for m in r['models']:rows.append(dict(library_id=r['library_id'],sample=r['sample'],**m))
    write_tsv(ROOT/'source_data/marker_coverage.tsv',rows)
if __name__=='__main__':main()
