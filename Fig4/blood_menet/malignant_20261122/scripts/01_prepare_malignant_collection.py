#!/usr/bin/env python3
"""Prepare an additional, independent malignant methylome collection; never mutate the original."""
import argparse, collections, concurrent.futures, fcntl, gzip, json, re, sys, time, urllib.parse
from pathlib import Path
from malignant_common import *
sys.path.insert(0,str(FIG4/'scripts'))
import gather_blood_methylomes as core
SEEDS=['GSE49031','GSE147667','GSE155339','GSE116229','GSE135869','GSE130140',
       'GSE156532','GSE171026','GSE152136','GSE319444','GSE83532','GSE86952',
       'GSE96744','GSE37454','GSE125499','GSE281610','GSE323172','GSE331131']
RAW_STUDIES=['GSE135869','GSE116229','GSE130140','GSE156532','GSE171026',
             'GSE152136','GSE319444','GSE83532','GSE86952','GSE96744','GSE37454',
             'GSE125499','GSE281610','GSE323172','GSE331131','GSE76270',
             'GSE70755','GSE199699','GSE274997','GSE301728','GSE163522']
FIELDS='run_accession,experiment_accession,study_accession,sample_accession,secondary_sample_accession,sample_alias,library_strategy,library_source,library_layout,scientific_name,fastq_ftp,fastq_md5,fastq_bytes,read_count,base_count'

def metadata(acc,old_path,cache):
 p=Path(old_path) if old_path else FIG4/'blood_menet/metadata'/(acc+'_family.soft.gz')
 if p.is_file():return p
 p=cache/(acc+'_family.soft.gz')
 if p.is_file():return p
 url='https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?'+urllib.parse.urlencode(dict(acc=acc,targ='all',view='brief',form='text'))
 with core.request(url,timeout=90) as f:data=f.read(100*1024**2+1)
 if not data.lstrip().startswith(b'^SERIES') or len(data)>100*1024**2:raise ValueError('Invalid/oversize GEO brief metadata')
 part=p.with_suffix('.part');part.write_bytes(gzip.compress(data,mtime=0));part.replace(p)
 write_json(p.with_suffix('.retrieval.json'),dict(url=url,sha256=sha(p),retrieved_at=now(),metadata_only=True))
 return p

def ena(project,cache):
 p=cache/('ena_'+project+'.json')
 if p.exists():return json.loads(p.read_text())
 url='https://www.ebi.ac.uk/ena/portal/api/filereport?'+urllib.parse.urlencode(dict(accession=project,result='read_run',fields=FIELDS,format='json'))
 error=None
 for attempt in range(3):
  try:
   with core.request(url,timeout=90) as f:data=json.load(f)
   if not isinstance(data,list):raise ValueError('ENA did not return a run list')
   write_json(p,data);write_json(p.with_suffix('.retrieval.json'),dict(url=url,sha256=sha(p),retrieved_at=now()))
   return data
  except Exception as exc:error=exc;time.sleep(attempt+1)
 raise error

def priority(sample):
 if sample['role'] in ['associated_nonmalignant_compartment','remission_followup','xenograft_challenge']:return 50
 if sample['model_system']=='cell_line':return 40
 if sample['disease']=='Normal':return 20
 if sample['label_evidence']=='study_context_only':return 30
 if sample['disease'] in ['AML','B-ALL','T-ALL','ALL_unspecified']:return 0
 return 10

def existing_identity(row,archives):
 path=Path(row['destination']);a=archives.get(row['url'])
 result=dict(source_catalog=str(OLD_DB),source_status=row['status'],source_bytes=row['bytes'] or 0,
             source_sha256=row['sha256'] or '',source_path=str(path),archive_path='',archive_member='',archive_sha256='')
 if path.is_file() and path.stat().st_size==row['bytes']:return result
 if a and a['state'] in ['verified','restored']:
  archive=Path(a['archive_path'])
  if archive.is_file() and archive.stat().st_size==a['archive_bytes']:
   result.update(archive_path=str(archive),archive_member=a['member'],archive_sha256=a['archive_sha256']);return result
 return None

def select_bundles(bundles,budget):
 """Deterministic study-balanced selection, including every FASTQ in each chosen run."""
 chosen=[];spent=0;seen=set();deferred=[]
 for tier in sorted({b['priority']//10 for b in bundles}):
  groups=collections.defaultdict(list)
  for b in bundles:
   if b['priority']//10==tier:groups[b['accession']].append(b)
  for acc,v in groups.items():
   donors=collections.defaultdict(list)
   for b in v:donors[b.get('donor') or b['sample']].append(b)
   for runs in donors.values():runs.sort(key=lambda b:(b['sample'],b['bundle']))
   # One run per annotated donor/sample before additional lanes or time points.
   ordered=[]
   while any(donors.values()):
    for donor in sorted(donors):
     if donors[donor]:ordered.append(donors[donor].pop(0))
   groups[acc]=ordered
  while any(groups.values()):
   for acc in sorted(groups):
    if not groups[acc]:continue
    b=groups[acc].pop(0)
    identities={(f.get('publisher_md5') or f['url'],f['expected_bytes']) for f in b['files']}
    if identities & seen:deferred.append(dict(bundle=b['bundle'],reason='duplicate_file_identity'));continue
    size=sum(f['expected_bytes'] for f in b['files'])
    if spent+size>budget:deferred.append(dict(bundle=b['bundle'],reason='additional_byte_budget'));continue
    chosen.append(b);spent+=size;seen.update(identities)
 return chosen,spent,deferred

def main():
 ap=argparse.ArgumentParser(description=__doc__)
 ap.add_argument('--destination',type=Path,default=DEFAULT_DESTINATION)
 ap.add_argument('--additional-bytes',type=int,default=ADDITIONAL_BYTES)
 ap.add_argument('--metadata-workers',type=int,default=2)
 ap.add_argument('--probe-unknown',type=int,default=300,help='Maximum new GEO files to size with HTTP HEAD/range')
 ap.add_argument('--offline',action='store_true',help='Use cached metadata only; no network')
 args=ap.parse_args()
 if args.additional_bytes<=0 or args.metadata_workers<1:ap.error('Positive budget/workers required')
 if not args.destination.is_absolute():ap.error('--destination must be an absolute path')
 BASE.mkdir(parents=True,exist_ok=True);cache=BASE/'metadata';cache.mkdir(exist_ok=True)
 lock=(BASE/'.prepare.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 # Preparation is immutable once a download catalog has been populated.
 if (BASE/'collection.sqlite').exists():
  with readonly(BASE/'collection.sqlite') as c:
   if c.execute('SELECT COUNT(*) FROM files').fetchone()[0]:raise SystemExit('Prepared catalog already exists; use downloader to resume. Keep its manifest unchanged.')
 with readonly(OLD_DB) as c:
  studies={r['accession']:dict(r) for r in c.execute('SELECT * FROM series') if disease_label(r['title'] or '')}
  oldfiles={r['url']:dict(r) for r in c.execute('SELECT * FROM files')}
  archives={r['url']:dict(r) for r in c.execute('SELECT * FROM archives')}
  for acc in SEEDS:
   row=c.execute('SELECT * FROM series WHERE accession=?',(acc,)).fetchone()
   studies.setdefault(acc,dict(row) if row else dict(accession=acc,title='',metadata_path=''))
 samples=[];series_records={};provenance=[];errors=[];geo={};reused={}
 for i,(acc,info) in enumerate(sorted(studies.items())):
  try:
   oldpath=info.get('metadata_path') or ''
   if args.offline and not (Path(oldpath).is_file() or (cache/(acc+'_family.soft.gz')).is_file()):continue
   p=metadata(acc,oldpath,cache);ser,records=core.parse_soft(p)
   title=text(ser,'title');types=text(ser,'type');selected=[]
   provenance.append(dict(accession=acc,path=str(p),sha256=sha(p)))
   for rec in records:
    assay=text(rec,'library_strategy','molecule_ch1','extract_protocol_ch1','data_processing')
    label=classify(rec,title,assay,types);sid=rec['accession'][0]
    sample=dict(accession=acc,sample=sid,title=text(rec,'title'),assay=assay[:15000],**label)
    sample['validation_group']=acc+':'+label['donor'] if label['donor'] else acc+':UNRESOLVED_DONOR_HOLD_OUT_STUDY'
    sample['annotation_json']=json.dumps(rec,sort_keys=True)
    samples.append(sample)
    if label['admission']!='candidate':continue
    selected.append((sample,rec))
   if not selected:continue
   series_records[acc]=dict(title=title,metadata_path=str(p),sample_count=len(records),relation=text(ser,'relation'),samples=[s for s,r in selected])
   def add(url,sample,record,scope):
    url=core.normalize_url(url)
    if not url or not useful_filename(url):return
    url=safe_url(url)
    name=Path(urllib.parse.urlparse(url).path).name
    # IDAT is retained only as an optional secondary input; processed CpG values take priority.
    if re.search(r'\.idat(?:\.|$)|_(?:Red|Grn)\.',name,re.I):return
    old=oldfiles.get(url)
    item=dict(url=url,accession=acc,sample=sample['sample'],title=sample['title'],
      assay=sample['assay'],annotations=dict(label=sample,scope=scope),priority=priority(sample),
      expected_bytes=(old or {}).get('expected_bytes') or (old or {}).get('bytes'),publisher_md5='',
      kind='GEO_processed',relative_path=str(Path('GEO')/acc/name),bundle=url)
    if old and old['status'] in COMPLETE:
     identity=existing_identity(old,archives)
     if identity:
      reused.setdefault(url,dict(**item,**identity));return
    if old and old['status']=='downloading':
     errors.append(dict(accession=acc,stage='reuse',error='Already in active original collector; await original completion: '+url));return
    # Array matrices from associated stroma and remission remain reusable, but do not spend the increment on them first.
    geo.setdefault(url,item)
   for sample,rec in selected:
    for k,values in rec.items():
     if k.startswith('supplementary_file'):
      for url in values:add(url,sample,rec,'sample_level')
   pure=bool(core.METH.search(types)) and not re.search(r'expression|binding|accessibility',types,re.I)
   for k,values in ser.items():
    if not k.startswith('supplementary_file'):continue
    for url in values:
     name=Path(urllib.parse.urlparse(url).path).name
     if re.search(r'_RAW\.tar',name,re.I) and any(any(k.startswith('supplementary_file') for k in r) for s,r in selected):continue
     if pure or re.search(r'cpg|meth|beta|allc',name,re.I):
      s=dict(min((s for s,r in selected),key=priority));s.update(sample=acc,title=title,assay=types)
      s['role']='series_matrix_requires_sample_filtering'
      add(url,s,ser,'series_level_requires_sample_filtering')
   if i%25==0:print('Metadata',i+1,'/',len(studies),'samples',len(samples),flush=True)
  except Exception as exc:errors.append(dict(accession=acc,stage='GEO_metadata',error=str(exc)))
 write_tsv(BASE/'sample_admission.tsv',samples)
 write_json(BASE/'metadata_provenance.json',provenance)
 write_json(BASE/'reuse_manifest.json',dict(created_at=now(),incremental_budget_charge=0,files=list(reused.values())))
 print('GEO candidates',len(geo),'reused',len(reused),'samples',len(samples),flush=True)
 # Read-level discovery is restricted to primary hematologic studies; paired files remain a bundle.
 raw=[];run_audit=[]
 for acc in RAW_STUDIES:
  if acc not in series_records:continue
  study=series_records[acc];matches=re.findall(r'\b(?:SRP\d+|ERP\d+|DRP\d+|PRJ[END][A-Z]*\d+)\b',study['relation'])
  projects=sorted(set(matches),key=lambda p:(not p.startswith(('SRP','ERP','DRP')),p))
  if not projects:errors.append(dict(accession=acc,stage='ENA',error='No public project link'));continue
  try:
   project=projects[0]
   if args.offline and not (cache/('ena_'+project+'.json')).exists():continue
   runs=ena(project,cache)
   byexp={};bybio={}
   for s in study['samples']:
    for ex in filter(None,s['experiments'].split(';')):byexp[ex]=s
    for bio in filter(None,s['biosamples'].split(';')):bybio[bio]=s
   admitted=0
   for run in runs:
    s=byexp.get(run['experiment_accession']) or bybio.get(run.get('sample_accession')) or bybio.get(run.get('secondary_sample_accession'))
    if not s:continue
    reason=''
    if run['scientific_name'] not in ['Homo sapiens',''] or run['library_strategy']!='Bisulfite-Seq' or run['library_source']!='GENOMIC':reason='nonhuman_or_non_bisulfite_DNA'
    elif s['role'] not in ['malignant_enriched_candidate','malignant_bulk_disease_classifier_candidate'] and not (s['single_cell'] and s['model_system']=='primary_or_bulk'):reason='not_primary_malignant_candidate'
    elif not run.get('fastq_ftp'):reason='no_public_FASTQ'
    files=[]
    if not reason:
     urls=run['fastq_ftp'].split(';');sizes=run['fastq_bytes'].split(';');md5=run['fastq_md5'].split(';')
     if not len(urls)==len(sizes)==len(md5):reason='inconsistent_ENA_file_manifest'
     else:
      for url,n,h in zip(urls,sizes,md5):
       if not re.fullmatch(r'[0-9a-f]{32}',h) or int(n)<=0:reason='missing_size_or_MD5';break
       url=safe_url(url,raw=True);name=Path(urllib.parse.urlparse(url).path).name
       files.append(dict(url=url,accession=acc,sample=s['sample'],title=s['title'],assay='Bisulfite-Seq raw reads',
        annotations=dict(label=s,ENA=run,scope='sample_level_read_patterns'),priority=-5 if s['single_cell'] else priority(s)+5,
        expected_bytes=int(n),publisher_md5=h,kind='ENA_FASTQ',relative_path=str(Path('ENA')/acc/run['run_accession']/name),bundle=run['run_accession']))
     if run['library_layout']=='PAIRED' and not (any(f['url'].endswith('_1.fastq.gz') for f in files) and any(f['url'].endswith('_2.fastq.gz') for f in files)):reason='missing_paired_mates'
    run_audit.append(dict(accession=acc,sample=s['sample'],run=run['run_accession'],disease=s['disease'],role=s['role'],donor=s['donor'],decision=reason or 'candidate',bytes=sum(f['expected_bytes'] for f in files)))
    if not reason:
     raw.append(dict(bundle=run['run_accession'],accession=acc,sample=s['sample'],donor=s['donor'],priority=-10 if s['single_cell'] else priority(s),files=files));admitted+=1
   print('ENA',acc,'public runs',len(runs),'eligible',admitted,flush=True)
  except Exception as exc:errors.append(dict(accession=acc,stage='ENA',error=str(exc)))
 write_tsv(BASE/'ENA_run_audit.tsv',run_audit,fields=['accession','sample','run','disease','role','donor','decision','bytes'])
 # Only size-known files enter the exact budget. Cache remote sizes for reproducible resumptions.
 sizefile=cache/'GEO_remote_sizes.json';sizes=json.loads(sizefile.read_text()) if sizefile.exists() else {}
 unknown=sorted([f for f in geo.values() if not f['expected_bytes']],key=lambda f:(f['priority'],f['accession'],f['url']))
 if not args.offline:
  probe=[f for f in unknown if f['url'] not in sizes][:args.probe_unknown]
  with concurrent.futures.ThreadPoolExecutor(max_workers=args.metadata_workers) as pool:
   futures={pool.submit(core.remote_info,f['url']):f for f in probe}
   for fut in concurrent.futures.as_completed(futures):
    f=futures[fut]
    try:n,e,m=fut.result();sizes[f['url']]=dict(bytes=n,etag=e,last_modified=m)
    except Exception as exc:errors.append(dict(accession=f['accession'],stage='HTTP_size',error=str(exc)))
  write_json(sizefile,sizes)
 for f in unknown:
  if sizes.get(f['url'],{}).get('bytes'):f['expected_bytes']=sizes[f['url']]['bytes']
 eligible=[f for f in geo.values() if f['expected_bytes'] and f['priority']<40]
 geobundles=[dict(bundle=f['url'],accession=f['accession'],sample=f['sample'],priority=f['priority'],files=[f]) for f in eligible]
 selected_geo,geo_bytes,deferred_geo=select_bundles(geobundles,args.additional_bytes//5)
 selected_raw,raw_bytes,deferred_raw=select_bundles(raw,args.additional_bytes-geo_bytes)
 selected=[f for b in selected_geo+selected_raw for f in b['files']]
 manifest=dict(schema_version=1,created_at=now(),additional_byte_ceiling=args.additional_bytes,destination=str(args.destination),
  scope='Additional public human malignant methylomes; existing collection preserved',
  budget_basis='New source payload bytes before 7-Zip compaction; existing reuse counts as zero',
  selected_new_payload_bytes=geo_bytes+raw_bytes,selected_GEO_bytes=geo_bytes,selected_ENA_bytes=raw_bytes,
  selected_new_files=len(selected),selected_new_studies=len({f['accession'] for f in selected}),
  reused_files=len(reused),reused_payload_bytes=sum(f['source_bytes'] for f in reused.values()),
  raw_runs=len(selected_raw),available_raw_runs=len(raw),available_raw_bytes=sum(sum(f['expected_bytes'] for f in b['files']) for b in raw),
  unknown_size_GEO_files=sum(not f['expected_bytes'] for f in geo.values()),
  metadata_only_validation='Candidate labels require donor, genome-build, treatment and purity audit before training. Bulk diagnosis is not a pure malignant-cell fraction.',
  files=selected)
 write_json(BASE/'download_manifest.json',manifest)
 write_json(BASE/'discovery_report.json',dict(updated_at=now(),errors=errors,deferred=deferred_geo+deferred_raw,
  sample_counts=dict(collections.Counter(s['disease'] for s in samples if s['admission']=='candidate'))))
 write_json(BASE/'GEO_candidate_manifest.json',list(geo.values()))
 write_json(BASE/'ENA_candidate_bundles.json',raw)
 print(json.dumps({k:v for k,v in manifest.items() if k!='files'},indent=2),flush=True)

if __name__=='__main__':main()
