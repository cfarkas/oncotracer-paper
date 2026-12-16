"""Freeze coded inputs and convert reference coordinates with CpG/roundtrip checks."""
import collections, subprocess
import numpy as np
import pysam
from pyliftover import LiftOver
from common import *

def brain_coordinate(lo,back,ref,chrom,pos1):
    """Map both bases of a 1-based hg19 CpG, requiring unique reciprocal mappings."""
    old=pos1-1;a=lo.convert_coordinate(chrom,old);b=lo.convert_coordinate(chrom,old+1)
    if len(a)!=1 or len(b)!=1:return None,'nonunique_or_unmapped'
    x,y=a[0],b[0]
    if x[0]!=y[0] or x[2]!=y[2] or y[1]-x[1]!=(1 if x[2]=='+' else -1):return None,'noncontiguous'
    start=min(x[1],y[1])
    if x[0] not in ref.references or ref.fetch(x[0],start,start+2).upper()!='CG':return None,'not_reference_CpG'
    for source,target in [(old,x),(old+1,y)]:
        rev=back.convert_coordinate(target[0],target[1])
        if len(rev)!=1 or rev[0][:3]!=(chrom,source,target[2]):return None,'nonreciprocal'
    return (x[0],start,start+2),'accepted'

def nonoverlapping(rows):
    kept=[];end={};excluded=[]
    for r in sorted(rows,key=lambda r:(int(r['chrom'][3:]),int(r['start']),int(r['end']),r['marker_id'])):
        if int(r['start'])<end.get(r['chrom'],-1):excluded.append(r['marker_id']);continue
        kept.append(r);end[r['chrom']]=int(r['end'])
    return kept,excluded

def reference_domain(metadata,model):
    compartment=metadata.get('specimen_compartment','').lower()
    if any(x in compartment for x in ['bone marrow','peripheral blood','pbmc','cfdna']):return 'blood'
    if compartment=='cns tissue' or model=='Sturgeon':return 'CNS'
    if metadata.get('sample') in ['LocalStudyba5a4ba21eee0c65','LocalStudy65df3fbdd81bd81a']:return 'blood'
    return 'unresolved'

def prepare():
    refdir=ROOT/'inputs/references';sources=load_json(refdir/'sources.json')
    for r in sources:
        p=refdir/r['name']
        if not p.exists():subprocess.run(['curl','-fL','--retry','2','-o',str(p),r['url']],check=True)
        if sha(p)!=r['sha256']:raise ValueError('Reference checksum mismatch: '+r['name'])
    selection_fp=digest([sha(ROOT/'scripts/01_export_brain_references.R'),[r for r in sources if r['name'].endswith('.rda')]])
    receipt=ROOT/'provenance/brain_selection.json';targets=[ROOT/'inputs'/f'brain_{name}_selected.hg19.tsv' for name in ['lee','tian']]
    if not receipt.exists() or load_json(receipt).get('fingerprint')!=selection_fp or not all(p.exists() for p in targets):
        subprocess.run(['/usr/bin/Rscript',str(ROOT/'scripts/01_export_brain_references.R'),str(refdir),str(ROOT/'inputs')],check=True)
        write_json(receipt,dict(fingerprint=selection_fp,outputs=[stamp(p) for p in targets]))
    else:
        for r in load_json(receipt)['outputs']:
            if sha(r['path'])!=r['sha256']:raise ValueError('Changed selected brain reference')
    ref=pysam.FastaFile(str(REFERENCE));lo=LiftOver(str(refdir/'hg19ToHg38.over.chain.gz'));back=LiftOver(str(refdir/'hg38ToHg19.over.chain.gz'))
    manifest={};coordinate_audit=[]
    for name in ['tian','lee']:
        rows=[];counts=collections.Counter()
        for r in read_tsv(ROOT/'inputs'/f'brain_{name}_selected.hg19.tsv'):
            chrom,pos=r['target_id'].split(':');chrom='chr'+chrom.removeprefix('chr')
            if chrom not in ['chr'+str(i) for i in range(1,23)]:counts['nonautosomal']+=1;continue
            mapped,reason=brain_coordinate(lo,back,ref,chrom,int(pos));counts[reason]+=1
            coordinate_audit.append(dict(atlas='brain_'+name,source_id=r['target_id'],status=reason,target='' if mapped is None else f'{mapped[0]}:{mapped[1]+1}'))
            if mapped:rows.append(dict(marker_id=r['target_id'],chrom=mapped[0],start=mapped[1],end=mapped[2],marker_for=r['marker_for'],**{c:float(r[c]) for c in BRAIN}))
        rows,overlap=nonoverlapping(rows)
        if counts['accepted']/sum(counts.values())<.95:raise ValueError('Brain coordinate acceptance below 95%')
        write_tsv(ROOT/'inputs'/f'brain_{name}.tsv',rows)
        manifest['brain_'+name]=dict(cell_types=BRAIN,markers=len(rows),coordinate_counts=dict(counts),overlapping_removed=len(overlap),
            input_build='hg19, 1-based cytosine',output_build='GRCh38 BED, 0-based half-open',
            method='Both CpG bases uniquely lifted, contiguous, reference-CG checked, reciprocally mapped',
            source='scMD '+name+' seven normal brain cell types; not the scMD ensemble estimator')
    source=read_tsv(refdir/'nanomix_39Bisulfite.tsv');pan=[];counts=collections.Counter();cts=[k for k in source[0] if k not in ['chr','start','end']]
    for i,r in enumerate(source):
        c='chr'+r['chr'].removeprefix('chr');start=int(r['start'])-1;end=int(r['end'])
        if c not in ['chr'+str(j) for j in range(1,23)]:counts['nonautosomal']+=1;continue
        if ref.fetch(c,start,start+2).upper()!='CG' or ref.fetch(c,end-2,end).upper()!='CG':counts['invalid_reference_endpoint']+=1;continue
        values=np.array([float(r[k]) if r[k] not in ['NA','NaN',''] else float('nan') for k in cts])
        if not np.isfinite(values).all() or np.any((values<0)|(values>1)):counts['invalid_beta']+=1;continue
        counts['accepted']+=1;pan.append(dict(marker_id=f'Loyfer_{i+1}',chrom=c,start=start,end=end,marker_for='atlas39',**dict(zip(cts,values))))
    pan,overlap=nonoverlapping(pan);blood=[]
    for r in pan:
        if np.ptp([r[c] for c in BLOOD])>=.3:blood.append({k:r[k] for k in ['marker_id','chrom','start','end','marker_for']+BLOOD})
    for name,rows,cells in [('pan39',pan,cts),('blood6',blood,BLOOD)]:
        write_tsv(ROOT/'inputs'/f'{name}.tsv',rows)
        manifest[name]=dict(cell_types=cells,markers=len(rows),coordinate_counts=dict(counts),overlapping_removed=len(overlap),
            input_build='GRCh38-compatible 1-based inclusive CpG blocks; both endpoints checked against study reference',
            output_build='GRCh38 BED, 0-based half-open',source='Loyfer normal-cell atlas, Nanomix distribution',
            selection='six blood lineages with beta range >=0.30' if name=='blood6' else 'all reference cell types')
    write_json(ROOT/'inputs/atlas_manifest.json',manifest);write_tsv(ROOT/'source_data/coordinate_audit.tsv',coordinate_audit)
    meta={r['library_id']:r for r in read_tsv(PAPER/'Fig1/source_data/library_metadata.tsv')}
    completed={r['library_id']:r for r in read_tsv(PAPER/'Fig1/source_data/methylation_status.tsv') if r['status']=='completed'}
    confirmations={r['library_id']:r for r in read_tsv(PAPER/'metadata/specimen_compartment_confirmations.tsv')}
    inventory=[]
    for key,m in meta.items():
        if key not in completed:continue
        r=completed[key];domain=reference_domain(m,r['model']);bam=Path(r['original_modbam'])
        if not bam.is_file() or not Path(str(bam)+'.bai').exists():raise ValueError('Missing original indexed modBAM: '+str(bam))
        inventory.append(dict(library_id=key,sample=m['sample'],domain=domain,analysis_role=m['analysis_role'],
            specimen_compartment=m['specimen_compartment'],clinical_diagnosis=m['clinical_diagnosis'],
            domain_note=('User-confirmed '+confirmations[key]['specimen_compartment']+' on '+confirmations[key]['confirmation_date']) if key in confirmations else 'Recorded diagnosis used; specimen compartment unrecorded' if m['sample']=='LocalStudya2d6a6a8276176f8' else 'Blood/PBMC comparator context; compartment unrecorded' if m['sample'] in ['LocalStudyba5a4ba21eee0c65','LocalStudy65df3fbdd81bd81a'] else 'Clinical domain unresolved' if domain=='unresolved' else 'Recorded specimen/diagnosis',
            bam=str(bam),bam_bytes=bam.stat().st_size,bam_mtime_ns=bam.stat().st_mtime_ns))
    assert len(inventory)==19 and len(set(r['library_id'] for r in inventory))==19
    write_tsv(ROOT/'source_data/library_inventory.tsv',inventory);available={r['sample'] for r in inventory}
    write_tsv(ROOT/'source_data/LocalStudy50e53f19b747ad4e_006_availability.tsv',[dict(sample=f'ONCO-{i:03}',ONT_modbam_available=f'ONCO-{i:03}' in available,
        included_in_deconvolution=f'ONCO-{i:03}' in available,reason='Native ONT modBAM available' if f'ONCO-{i:03}' in available else 'Only fresh Illumina library recorded; no ONT methylation input') for i in range(1,7)])
    for domain in ['blood','CNS','unresolved']:
        regions=[]
        for name in models_for({'domain':domain}):regions.extend((r['chrom'],int(r['start']),int(r['end'])) for r in read_tsv(ROOT/'inputs'/f'{name}.tsv'))
        merged=[]
        for c,s,e in sorted(set(regions),key=lambda x:(int(x[0][3:]),x[1],x[2])):
            if merged and merged[-1][0]==c and s<=merged[-1][2]:merged[-1]=(c,merged[-1][1],max(e,merged[-1][2]))
            else:merged.append((c,s,e))
        (ROOT/'inputs'/f'{domain}.bed').write_text(''.join(f'{c}\t{s}\t{e}\n' for c,s,e in merged))
    write_json(ROOT/'inputs/policy.json',POLICY)
    write_json(ROOT/'provenance/input_preparation.json',dict(completed_at=now(),script=stamp(__file__),policy=POLICY,
        metadata_sources=[stamp(PAPER/'Fig1/source_data'/f) for f in ['library_metadata.tsv','methylation_status.tsv']]+[stamp(PAPER/'metadata/specimen_compartment_confirmations.tsv')],
        reference=stamp(REFERENCE,False),reference_fai=stamp(str(REFERENCE)+'.fai'),references=sources,atlases=manifest,
        independent_flow_or_histology_cell_counts_available=False,LocalStudy8568ff4197173d34='No ONT modBAM in registry or raw_data/ONT'))
    print('Prepared 19 ONT libraries; blood6:',len(blood),'markers; brain:',manifest['brain_tian']['markers'],flush=True)
if __name__=='__main__':prepare()
