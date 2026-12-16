"""Normalize reference coordinates and preserve reference-study dependencies."""
import collections,subprocess
import numpy as np,pysam
from pyliftover import LiftOver
from benchmark_common import *

def map_probe(row,forward,reverse,fa):
 chrom=row['chr'];p=int(row['pos'])-1
 if chrom not in {'chr'+str(i) for i in range(1,23)}:return None,'nonautosomal'
 a=forward.convert_coordinate(chrom,p)
 if len(a)!=1:return None,'nonunique_liftover'
 c,q,strand,_=a[0]
 if c not in {'chr'+str(i) for i in range(1,23)}:return None,'nonprimary_hg38_target'
 b=reverse.convert_coordinate(c,q)
 if len(b)!=1 or b[0][:2]!=(chrom,p):return None,'nonreciprocal'
 anchors=[pos for pos in (q,q-1) if pos>=0 and fa.fetch(c,pos,pos+2).upper()=='CG']
 if len(anchors)!=1:return None,'not_unique_reference_CpG'
 s=anchors[0];back=[reverse.convert_coordinate(c,s+i) for i in [0,1]]
 if any(len(v)!=1 for v in back):return None,'dyad_nonunique_reverse'
 points=[v[0] for v in back]
 if points[0][0]!=chrom or points[1][0]!=chrom or abs(points[1][1]-points[0][1])!=1 or p not in [v[1] for v in points]:return None,'dyad_noncontiguous_reverse'
 for i,point in enumerate(points):
  f=forward.convert_coordinate(chrom,point[1])
  if len(f)!=1 or f[0][:2]!=(c,s+i):return None,'dyad_nonreciprocal'
 return dict(chrom=c,start=s,end=s+2),''

def main():
 raw=BENCH/'inputs/exports';raw.mkdir(parents=True,exist_ok=True)
 subprocess.run(['/usr/bin/Rscript',str(ROOT/'scripts/export_methylome_matrices.R'),str(ROOT),str(raw)],check=True)
 records=read_tsv(raw/'matrix_inventory.tsv');coordinates={r['marker_id']:r for r in read_tsv(raw/'probe_coordinates_hg19.tsv')}
 forward=LiftOver(str(ROOT/'inputs/references/hg19ToHg38.over.chain.gz'));reverse=LiftOver(str(ROOT/'inputs/references/hg38ToHg19.over.chain.gz'))
 mapped={};reject=[];atlas_records=[];outdir=BENCH/'inputs/atlases';outdir.mkdir(exist_ok=True)
 with pysam.FastaFile(str(REFERENCE)) as fa:
  for marker,row in coordinates.items():
   hit,reason=map_probe(row,forward,reverse,fa)
   if hit:mapped[marker]=hit
   else:reject.append(dict(atlas='coordinate_map',marker_id=marker,reason=reason))
 for rec in records:
  aid=rec['id'];source=read_tsv(raw/(aid+'.tsv'));cells=list(source[0])[1:];out=[];seen=set();qc=collections.Counter()
  for row in source:
   marker=row['marker_id'];hit=mapped.get(marker)
   if hit is None:qc['unmapped_or_nonautosomal']+=1;continue
   a=np.array([float(row[c]) for c in cells])
   if not np.isfinite(a).all() or np.any((a<0)|(a>1)):qc['invalid_beta']+=1;reject.append(dict(atlas=aid,marker_id=marker,reason='invalid_beta'));continue
   key=hit['chrom'],hit['start']
   if key in seen:qc['duplicate_CpG']+=1;reject.append(dict(atlas=aid,marker_id=marker,reason='duplicate_CpG'));continue
   seen.add(key);out.append(dict(marker_id=marker,**hit,**{c:float(v) for c,v in zip(cells,a)}))
  out.sort(key=lambda r:(r['chrom'],r['start']));write_tsv(outdir/(aid+'.tsv'),out)
  atlas_records.append(dict(id=aid,domain=rec['domain'],source_family=rec['source_family'],cells=cells,markers=len(out),path=str(outdir/(aid+'.tsv')),input_markers=int(rec['rows']),coordinate_exclusions=dict(qc),hierarchy=rec['hierarchy'],definition=rec['definition'],source=stamp(rec['source']),prepared=stamp(outdir/(aid+'.tsv'))))
 # Existing WGBS references are already reciprocally lifted and reference checked.
 original=load_json(ROOT/'inputs/atlas_manifest.json')
 for name in ['blood6','pan39','brain_tian','brain_lee']:
  source=ROOT/'inputs'/f'{name}.tsv';rec=original[name];domain='blood' if name=='blood6' else 'pan_tissue' if name=='pan39' else 'CNS'
  atlas_records.append(dict(id=name,domain=domain,source_family='loyfer2023' if name in ('blood6','pan39') else 'tian2023' if name=='brain_tian' else 'lee2019',cells=rec['cell_types'],markers=rec['markers'],path=str(source),input_markers=rec['markers'],coordinate_exclusions={},hierarchy='flat',definition='methylated_fraction',source=stamp(source),prepared=stamp(source)))
 # Make a blood-domain restriction of Moss, retaining the parent atlas family.
 full=next(r for r in atlas_records if r['id']=='moss2018_selected');rows=read_tsv(full['path'])
 blood_cells=[c for c in full['cells'] if c.endswith('_EPIC') or c=='Erythrocyte_progenitors'];a=np.array([[float(r[c]) for c in blood_cells] for r in rows]);keep=np.ptp(a,axis=1)>=.3
 subset=[{k:r[k] for k in ['marker_id','chrom','start','end']+blood_cells} for r,b in zip(rows,keep) if b]
 dest=outdir/'moss2018_blood7.tsv';write_tsv(dest,subset)
 atlas_records.append(dict(id='moss2018_blood7',domain='blood',source_family='moss2018',cells=blood_cells,markers=len(subset),path=str(dest),input_markers=len(rows),coordinate_exclusions={},hierarchy='flat',definition='methylated_fraction',source=full['source'],prepared=stamp(dest)))
 write_json(BENCH/'inputs/atlas_manifest.json',atlas_records)
 write_tsv(BENCH/'source_data/atlas_inventory.tsv',[dict(atlas=r['id'],domain=r['domain'],reference_family=r['source_family'],markers=r['markers'],cell_types=len(r['cells']),labels=';'.join(r['cells']),hierarchy=r['hierarchy']) for r in atlas_records])
 write_tsv(BENCH/'source_data/coordinate_exclusions.tsv',reject,['atlas','marker_id','reason'])
 # Read only primary-normalized CpGs for new array references. Original block
 # evidence is reused unchanged from Figure 4 rather than re-extracting it.
 targets=sorted({(r['chrom'],int(r['start']),int(r['end'])) for info in atlas_records if info['id'] not in original for r in read_tsv(info['path'])})
 write_text_stable(BENCH/'inputs/array_markers.bed',''.join(f'{c}\t{s}\t{e}\n' for c,s,e in targets))
 write_json(BENCH/'provenance/atlas_preparation.json',dict(completed_at=now(),script=stamp(__file__),R_export=stamp(ROOT/'scripts/export_methylome_matrices.R'),
  gather_manifest=stamp(ROOT/'inputs/methylome_resources.json'),coordinate_definition='Unique reciprocal full CpG dyad in hg38, reference CG checked, autosomes only',
  independent_study_warning='Variants of one atlas remain a single reference family; labels are never treated as automatic independent votes',
  output=stamp(BENCH/'inputs/atlas_manifest.json'),target=stamp(BENCH/'inputs/array_markers.bed')))
 print('Prepared',len(atlas_records),'reference panels/layers;',len(targets),'unique new CpG coordinates',flush=True)
 for r in atlas_records:print(r['id'],r['markers'],'markers',len(r['cells']),'labels',r['source_family'],flush=True)
if __name__=='__main__':main()
