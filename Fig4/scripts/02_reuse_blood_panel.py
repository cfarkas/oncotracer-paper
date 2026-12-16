"""Reuse verified pan-atlas counts when a specimen gains a confirmed blood domain.

Blood markers are an exact subset of the already extracted pan39 regions. The
raw extraction interval union must be identical; otherwise normal extraction
runs. No new methylation observations are inferred or manufactured.
"""
import copy,subprocess
import numpy as np
from common import *

def fingerprint(sample,bed,names):
    return digest(dict(bam=stamp(sample['bam'],False),bai=stamp(sample['bam']+'.bai'),bed=sha(bed),
        atlases={m:sha(ROOT/'inputs'/f'{m}.tsv') for m in names},policy=POLICY,
        code=sha(ROOT/'scripts/02_extract.py'),reference=stamp(REFERENCE,False),
        modkit=subprocess.check_output(['modkit','--version'],text=True).strip()))

def main():
    for sample in read_tsv(ROOT/'source_data/library_inventory.tsv'):
        folder=ROOT/'cache'/sample['sample'];rp=folder/'extraction.json'
        if sample['domain']!='blood' or not rp.exists():continue
        old=load_json(rp)
        if {r['model'] for r in old['models']}!={'pan39'}:continue
        command=old['commands'][0];oldbed=Path(command[command.index('-L')+1]);newbed=ROOT/'inputs/blood.bed'
        if sha(oldbed)!=sha(newbed) or old['fingerprint']!=fingerprint(sample,oldbed,['pan39']):continue
        if not all(sha(r['path'])==r['sha256'] for r in old['outputs']):raise ValueError('Parent extraction checksum changed')
        parent,pcells,_=atlas('pan39');child,ccells,_=atlas('blood6');parent_map={r['marker_id']:i for i,r in enumerate(parent)}
        mapping=np.full(len(parent),-1,dtype=np.int32)
        for i,r in enumerate(child):
            j=parent_map[r['marker_id']];p=parent[j]
            if any(r[k]!=p[k] for k in ['chrom','start','end']+ccells):raise ValueError('Blood marker is not an exact subset of the parent atlas')
            mapping[j]=i
        z=np.load(folder/'pan39.npz');mask=mapping[z['marker_idx']]>=0;new={k:z[k][mask] for k in z.files};new['marker_idx']=mapping[new['marker_idx']]
        for threshold in [70,80,90]:
            for label in ['n','m']:
                key=label+str(threshold)
                assert int(new[key].sum())==int(z[key][mask].sum())
        np.savez_compressed(folder/'blood6.npz',**new)
        good=new['n80']>0
        summary=dict(model='blood6',reads=len(np.unique(new['read_idx'][good])),markers=len(np.unique(new['marker_idx'][good])),calls=int(new['n80'].sum()),methylated=int(new['m80'].sum()))
        report=ROOT/'provenance'/f"{sample['sample']}_blood_panel_reuse.json"
        write_json(report,dict(completed_at=now(),script=stamp(__file__),source_receipt=old,identical_extraction_BED_sha256=sha(newbed),
            exact_subset_markers=len(child),all_threshold_counts_preserved=True,summary=summary,output=stamp(folder/'blood6.npz')))
        new_receipt=copy.deepcopy(old);new_receipt['fingerprint']=fingerprint(sample,newbed,['blood6','pan39'])
        new_receipt['models']=[summary]+old['models'];new_receipt['outputs']=[stamp(folder/'blood6.npz')]+old['outputs']
        new_receipt['scope_update_at']=now();new_receipt['scope_update_provenance']=stamp(report)
        write_json(rp,new_receipt)
        print(sample['sample'],'blood6 counts reused from identical cached reference-CpG regions:',summary,flush=True)
if __name__=='__main__':main()
