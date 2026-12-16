#!/usr/bin/env python3
"""Prepare a bounded extra reference panel; downloaded profiles are not training admission."""
import argparse,collections,concurrent.futures,csv,gzip,hashlib,json,re,sqlite3,sys,time,urllib.parse,urllib.request
from pathlib import Path
from reference_expansion_common import FIG4,EXPANSION,now,sha,write_json,write_tsv,safe_url
from collection_recovery import probe_public_file

META=FIG4/'download_recovery_20261124/new_reference_metadata'
SPECS={
 'GSE110554':dict(pattern='signals.txt.gz',family='Salas_FlowSorted_Blood_EPIC',role='healthy_sorted_blood; MIX controls kept separate; one technical replicate',note='Publication family overlaps Salas reference work already used; do not automatically call this an independent validation study.'),
 'GSE224807':dict(pattern='Matrix_processed.txt.gz',family='Wang_Bell_NIEHS_2023',role='nonsmoker_sorted_blood_only',note='NS samples and CD14/CD15/CD19/CD4/CD8/CD56 only; exclude whole blood and smokers from the default healthy subset.'),
 'GSE71244':dict(pattern='signals.txt.gz',family='Mamrut_healthy_female_blood',role='healthy_sorted_blood',note='20 purified B, CD4, CD8 and monocyte profiles plus four excluded PBMC profiles; six female donor identifiers across the study; keep all cell types of a donor together.'),
}

def get_metadata(acc,all_samples=False):
 META.mkdir(parents=True,exist_ok=True)
 path=META/(acc+('.soft' if all_samples else '_series.soft'))
 if path.exists():return path.read_text()
 url='https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?'+urllib.parse.urlencode(dict(acc=acc,targ='all' if all_samples else 'self',form='text',view='quick' if all_samples else 'brief'))
 error=None
 for attempt in range(4):
  try:
   request=urllib.request.Request(url,headers={'User-Agent':'MethylomeResearchCollection/1.0'})
   with urllib.request.urlopen(request,timeout=40) as response:data=response.read(20_000_001)
   if len(data)>20_000_000 or not data.lstrip().startswith((b'^SERIES',b'^SAMPLE')):raise ValueError('Invalid or excessive GEO metadata')
   path.write_bytes(data);time.sleep(.35);return data.decode()
  except Exception as exc:error=exc;time.sleep(min(8,2**attempt))
 raise RuntimeError(f'{acc} metadata unavailable after retries: {error}')

def sample_records(text):
 records=[]
 for block in text.split('^SAMPLE = ')[1:]:
  lines=block.splitlines();r={'sample':lines[0].strip(),'characteristics':{},'supplementary_files':[]}
  for line in lines[1:]:
   if not line.startswith('!Sample_') or ' = ' not in line:continue
   key,value=line.removeprefix('!Sample_').split(' = ',1)
   if key=='characteristics_ch1':
    field,_,content=value.partition(':');r['characteristics'][field.strip().lower()]=content.strip()
   elif key.startswith('supplementary_file'):r['supplementary_files'].append(value)
   else:r.setdefault(key,[]).append(value)
  records.append(r)
 return records

def eligibility(acc,r):
 f=r['characteristics'];source=';'.join(r.get('source_name_ch1',[]));title=';'.join(r.get('title',[]))
 if acc=='GSE224807':
  donor,_,cell=source.partition('_');eligible=f.get('smoking_status')=='NS' and cell in {'CD14','CD15','CD19','CD4','CD8','CD56'}
  return eligible,donor,cell
 if acc=='GSE110554':
  cell=f.get('cell type','');return cell in {'Neu','Mono','Bcell','Bcells','CD4T','CD8T','NK'},title,cell
 return f.get('cell subset','') in {'Monocyte','B cells','B cell','CD4 T cells','CD8 T cells','CD4T','CD8T'},f.get('individual',''),f.get('cell subset','')

def measured_size(url):
 last=None
 for attempt in range(3):
  probe=probe_public_file(url,timeout=30)
  if probe['available']:return probe['remote_bytes']
  last=probe;time.sleep(2**attempt)
 raise RuntimeError('No verified byte size for '+url+': '+str(last))

def prepare_brain(cells_per_chunk):
 parent=get_metadata('GSE247988',True)
 accessions=list(dict.fromkeys(re.findall(r'acc=(GSE\d+)',parent)))
 accessions=[a for a in accessions if a!='GSE247988']
 picks=[];families=[]
 for acc in accessions:
  txt=get_metadata(acc);title=re.search(r'!Series_title = (.+)',txt)[1];alias=re.search(r'\[([^]]+)\]',title)[1]
  donor=alias[:-1];gsms=re.findall(r'!Series_sample_id = (GSM\d+)',txt)
  if not gsms:continue
  indices=sorted({min(len(gsms)-1,int((i+.5)*len(gsms)/cells_per_chunk)) for i in range(cells_per_chunk)})
  families.append(dict(accession=acc,donor=donor,chunk=alias,repository_nuclei=len(gsms),selected_nuclei=len(indices)))
  for index in indices:picks.append(dict(accession=acc,sample=gsms[index],donor=donor,chunk=alias))
 def one(pick):
  records=sample_records(get_metadata(pick['sample']))
  if len(records)!=1:raise ValueError('Expected one single-nucleus metadata record')
  r=records[0];urls=[u for u in r['supplementary_files'] if u.endswith('.allc.tsv.gz')]
  if len(urls)!=1:raise ValueError('Missing unique methylation ALLC file')
  url=safe_url(urls[0]);size=measured_size(url)
  ann=dict(publication_family='GSE247988_snmCT_11_donors',donor=pick['donor'],chunk=pick['chunk'],sample_metadata=r,
      role='single_nucleus_methylation_candidate',training_approved=False,subtype_annotation_join_pending=True,
      selection='Four evenly spaced listed nuclei per tissue chunk; acquisition pilot, no quality or subtype validation asserted',
      paired_RNA_not_used_as_methylation=True)
  row=dict(url=url,accession=pick['accession'],sample=pick['sample'],title=';'.join(r.get('title',[])),annotations=ann,
       priority=10,expected_bytes=size,publisher_md5='',kind='GEO_processed',assay='snmCT-seq DNA ALLC counts, hg38',
       relative_path='GEO/GSE247988/'+pick['donor']+'/'+Path(urllib.parse.urlparse(url).path).name,bundle=pick['sample'])
  return row,dict(accession=pick['accession'],sample=pick['sample'],donor=pick['donor'],cell_type='pending_published_annotation_join',
      eligible_for_reference_review=True,training_approved=False,source='GSE247988',characteristics=json.dumps(r['characteristics']))
 files=[];samples=[];failed=[]
 with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
  futures={pool.submit(one,p):p for p in picks}
  for future in concurrent.futures.as_completed(futures):
   try:f,r=future.result();files.append(f);samples.append(r)
   except Exception as exc:failed.append(dict(**futures[future],error=str(exc)))
 return files,samples,families,failed

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--destination',type=Path)
 ap.add_argument('--max-bytes',type=int,default=10_000_000_000);ap.add_argument('--brain-cells-per-chunk',type=int,default=4)
 args=ap.parse_args();root=EXPANSION/'additional';root.mkdir(parents=True,exist_ok=True)
 if (root/'collection.sqlite').exists():raise SystemExit('Additional catalog already launched; its manifest remains frozen.')
 destination=args.destination or Path('LocalDiskc8b758b334f7610f/Fig4_methylome_data/Fig4/raw_data/independent_references_20261124')
 if not destination.is_absolute():ap.error('--destination must be absolute')
 if args.max_bytes<=0 or args.brain_cells_per_chunk<1:ap.error('Positive byte budget and nucleus count required')
 files=[];samples=[];studies=[];deferred=[]
 for acc,spec in SPECS.items():
  txt=get_metadata(acc,True);records=sample_records(txt);eligible=[]
  for r in records:
   ok,donor,cell=eligibility(acc,r)
   if ok:eligible.append(r['sample'])
   samples.append(dict(accession=acc,sample=r['sample'],donor=donor,cell_type=cell,eligible_for_reference_review=ok,
       training_approved=False,source=acc,characteristics=json.dumps(r['characteristics'])))
  urls=[line.split(' = ',1)[1] for line in txt.splitlines() if line.startswith('!Series_supplementary_file = ') and spec['pattern'] in line]
  if len(urls)!=1:raise ValueError('Expected one processed blood matrix for '+acc)
  url=safe_url(urls[0]);size=measured_size(url)
  with sqlite3.connect((FIG4/'blood_menet/collection.sqlite').resolve().as_uri()+'?mode=ro',uri=True) as db:
   old=db.execute("SELECT status FROM files WHERE url=? AND status IN ('downloaded','archived','reused_existing')",(url,)).fetchone()
  if old:raise ValueError('New source already downloaded; explicitly record reuse before queueing '+url)
  files.append(dict(url=url,accession=acc,sample=acc,title=re.search(r'!Series_title = (.+)',txt)[1],annotations=dict(
      publication_family=spec['family'],role=spec['role'],eligible_sample_ids=eligible,training_approved=False,
      mixed_source_requires_column_or_member_filter=True,independence_note=spec['note']),priority=0,expected_bytes=size,
      publisher_md5='',kind='GEO_processed',assay='DNA methylation array measurements; preprocessing audit required',
      relative_path=f'GEO/{acc}/'+Path(urllib.parse.urlparse(url).path).name,bundle=acc))
  studies.append(dict(accession=acc,publication_family=spec['family'],repository_profiles=len(records),eligible_profiles=len(eligible),
      independence_note=spec['note'],training_approved=False,source_url='https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc='+acc))
  print(acc,len(records),'profiles;',len(eligible),'eligible candidates;',size,'bytes',flush=True)
 brain,bsamples,families,failed=prepare_brain(args.brain_cells_per_chunk)
 spent=sum(f['expected_bytes'] for f in files)
 if spent>args.max_bytes:raise ValueError('Blood matrices exceed the declared budget')
 # Round-robin donors before adding another cell from the same donor.
 groups=collections.defaultdict(list)
 for f in sorted(brain,key=lambda r:r['sample']):groups[f['annotations']['donor']].append(f)
 while groups:
  for donor in list(sorted(groups)):
   f=groups[donor].pop(0)
   if spent+f['expected_bytes']<=args.max_bytes:files.append(f);spent+=f['expected_bytes']
   else:deferred.append(dict(url=f['url'],sample=f['sample'],reason='10 GB supplemental acquisition budget'))
   if not groups[donor]:del groups[donor]
 selected={f['sample'] for f in files};samples.extend(r for r in bsamples if r['sample'] in selected)
 brain_files=[f for f in files if f['annotations']['publication_family']=='GSE247988_snmCT_11_donors']
 studies.append(dict(accession='GSE247988',publication_family='GSE247988_snmCT_11_donors',repository_profiles=sum(x['repository_nuclei'] for x in families),
      eligible_profiles=len(brain_files),independence_note='One publication family, 11 donor aliases across tissue chunks; subtype/QC and cross-atlas donor overlap review pending.',
      training_approved=False,source_url='https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE247988'))
 write_tsv(root/'studies.tsv',studies);write_tsv(root/'samples.tsv',samples)
 write_json(root/'brain_selection.json',dict(families=families,selected_nuclei=len(brain_files),selected_donors=sorted({f['annotations']['donor'] for f in brain_files}),
       deferred=deferred,metadata_or_source_failures=failed,subtype_labels_not_yet_joined=True))
 manifest=dict(schema_version=1,created_at=now(),collection='additional',additional_byte_ceiling=args.max_bytes,destination=str(destination),
     scope='Additional sorted blood matrices and a donor-distributed acquisition pilot of human brain snmCT DNA methylation; no automatic training admission',
     selected_new_payload_bytes=spent,selected_new_files=len(files),selected_new_studies=4,raw_runs=0,reused_files=0,
     reused_payload_bytes=0,training_approved=False,files=files)
 write_json(root/'preparation.json',dict(created_at=now(),script_sha256=sha(__file__),selected_files=len(files),selected_bytes=spent,training_started=False))
 # Publish the manifest last, so the supervisor cannot observe half-prepared metadata.
 write_json(root/'download_manifest.json',manifest)
 print(json.dumps(dict(selected_files=len(files),selected_bytes=spent,brain_nuclei=len(brain_files),brain_donors=len({f['annotations']['donor'] for f in brain_files}),deferred=len(deferred),unavailable=len(failed)),indent=2),flush=True)

if __name__=='__main__':main()
