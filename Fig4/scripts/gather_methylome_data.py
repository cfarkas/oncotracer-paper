"""Gather a versioned, auditable catalogue of methylome references and methods.

No credentials, licence acceptance, model training, or patient-data upload occurs.
References are data, not automatic independent votes. This stage precedes
coordinate checks and benchmark adapters; downloading is not benchmarking.
"""
from pathlib import Path
import argparse,concurrent.futures,csv,datetime,hashlib,json,os,sys,threading,time,urllib.error,urllib.parse,urllib.request
ROOT=Path(__file__).resolve().parents[1];PAPER=ROOT.parent

def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def digest_file(path,algorithm='sha256'):
 h=hashlib.new(algorithm)
 if algorithm=='git_blob_sha1':raise ValueError('use file_hashes')
 with Path(path).open('rb') as f:
  for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
 return h.hexdigest()
def file_hashes(path):
 p=Path(path);n=p.stat().st_size;h=hashlib.sha256();g=hashlib.sha1();g.update(f'blob {n}\0'.encode())
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b);g.update(b)
 return dict(sha256=h.hexdigest(),git_blob_sha1=g.hexdigest(),bytes=n)
def write_json(path,obj):
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n');tmp.replace(p)
def write_tsv(path,rows,fields):
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields,delimiter='\t',extrasaction='ignore');w.writeheader();w.writerows(rows)
def safe_destination(root,relative):
 root=Path(root).absolute();p=Path(relative)
 if p.is_absolute() or '..' in p.parts or not p.parts:raise ValueError('Unsafe destination: '+str(p))
 target=root/p
 # A pre-existing final symlink is only allowed for explicitly local artifacts.
 if not target.parent.resolve().is_relative_to(root.resolve()):raise ValueError('Destination escapes output root')
 return target
def validate_catalog(catalog):
 files=catalog['artifacts'];ids=[a['id'] for a in files];paths=[a['path'] for a in files]
 if len(ids)!=len(set(ids)) or len(paths)!=len(set(paths)):raise ValueError('Duplicate artifact identifier or path')
 for a in files:
  safe_destination(ROOT/'raw_data/methylome_atlases',a['path'])
  if bool(a.get('url'))==bool(a.get('source_local')):raise ValueError('Artifact needs exactly one URL or local source: '+a['id'])
  if a.get('url'):
   u=urllib.parse.urlparse(a['url'])
   if u.scheme!='https' or u.username or u.password:raise ValueError('Only credential-free HTTPS URLs are accepted')
  if not(a.get('sha256') or a.get('git_blob_sha1')):raise ValueError('Immutable checksum required: '+a['id'])

def verify(path,artifact):
 h=file_hashes(path)
 if 'expected_bytes' in artifact and h['bytes']!=artifact['expected_bytes']:raise ValueError('Length mismatch')
 for k in ['sha256','git_blob_sha1']:
  if artifact.get(k) and h[k]!=artifact[k]:raise ValueError(k+' mismatch')
 with Path(path).open('rb') as f:first=f.read(180)
 if first.startswith(b'version https://git-lfs.github.com/spec/v1'):raise ValueError('Git LFS pointer, not the reference payload')
 if artifact.get('kind')=='reference_data' and first.lstrip().lower().startswith((b'<!doctype html',b'<html')):raise ValueError('HTML response, not reference data')
 return h

class Gather:
 def __init__(self,root,maximum_file_bytes,maximum_download_bytes,offline=False,timeout=45):
  self.root=Path(root);self.maximum_file_bytes=maximum_file_bytes;self.maximum_download_bytes=maximum_download_bytes
  self.offline=offline;self.timeout=timeout;self.reserved=0;self.lock=threading.Lock()
 def one(self,a):
  p=safe_destination(self.root,a['path']);base=dict(artifact=a['id'],resource=a['resource'],kind=a['kind'],path=str(p),url=a.get('url',''),source_local=a.get('source_local',''),revision=a.get('revision',''),checked_at=now())
  try:
   if a.get('source_local'):
    source=(PAPER/a['source_local']).resolve()
    if not source.is_relative_to(PAPER.resolve()):raise ValueError('Local source outside paper workspace')
    h=verify(source,a);p.parent.mkdir(parents=True,exist_ok=True)
    if p.is_symlink():
     if p.resolve()!=source:raise ValueError('Existing link points at different input')
    elif p.exists():
     if verify(p,a)['sha256']!=h['sha256']:raise ValueError('Different existing local copy')
    else:p.symlink_to(os.path.relpath(source,p.parent))
    return dict(**base,status='verified_local',**h)
   if p.is_symlink():raise ValueError('Remote artifact destination is a symlink')
   if p.exists():
    h=verify(p,a);return dict(**base,status='verified_cache',**h)
   if self.offline:return dict(**base,status='missing_offline',error='Artifact is not cached')
   expected=a.get('expected_bytes',self.maximum_file_bytes)
   if expected>self.maximum_file_bytes:return dict(**base,status='size_limit',error=f'File size {expected} exceeds limit {self.maximum_file_bytes}')
   with self.lock:
    if self.reserved+expected>self.maximum_download_bytes:return dict(**base,status='budget_limit',error='Download byte budget exceeded')
    self.reserved+=expected
   p.parent.mkdir(parents=True,exist_ok=True);part=p.with_name(p.name+'.part')
   for attempt in range(3):
    try:
     req=urllib.request.Request(a['url'],headers={'User-Agent':'Figure4-methylome-resource-gather/1.0','Accept':'application/octet-stream'})
     with urllib.request.urlopen(req,timeout=self.timeout) as response,part.open('wb') as out:
      if int(response.headers.get('Content-Length',0))>self.maximum_file_bytes:raise ValueError('HTTP length exceeds file limit')
      n=0
      while True:
       b=response.read(1024*1024)
       if not b:break
       n+=len(b)
       if n>self.maximum_file_bytes or n>expected:raise ValueError('Payload exceeds declared length or byte limit')
       out.write(b)
     h=verify(part,a);part.replace(p)
     return dict(**base,status='downloaded_verified',**h)
    except (urllib.error.URLError,TimeoutError) as e:
     if attempt==2:raise
     time.sleep(1+attempt)
    finally:
     if part.exists():part.unlink()
  except Exception as exc:return dict(**base,status='failed',error=f'{type(exc).__name__}: {exc}')

def main(argv=None):
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--catalog',type=Path,default=ROOT/'inputs/methylome_resources.json')
 parser.add_argument('--output-root',type=Path,default=ROOT/'raw_data/methylome_atlases')
 parser.add_argument('--only',action='append',help='Resource ID; repeat to select multiple')
 parser.add_argument('--plan',action='store_true',help='Show scope and required transfer without downloading')
 parser.add_argument('--offline',action='store_true',help='Verify local/cached inputs only')
 parser.add_argument('--allow-partial',action='store_true',help='Record unavailable resources and continue; never label them benchmarked')
 parser.add_argument('--max-file-gib',type=float,default=None);parser.add_argument('--max-download-gib',type=float,default=None)
 parser.add_argument('--workers',type=int,default=4)
 args=parser.parse_args(argv);catalog=json.loads(args.catalog.read_text());validate_catalog(catalog)
 files=[a for a in catalog['artifacts'] if not args.only or a['resource'] in args.only]
 if not files:parser.error('No artifacts matched selection')
 maximum_file=int(args.max_file_gib*2**30) if args.max_file_gib is not None else catalog['defaults']['maximum_file_bytes']
 maximum_total=int(args.max_download_gib*2**30) if args.max_download_gib is not None else catalog['defaults']['maximum_download_bytes']
 if args.workers<1 or maximum_file<1 or maximum_total<1:parser.error('Limits and worker count must be positive')
 if args.plan:
  for resource in sorted({a['resource'] for a in files}):
   subset=[a for a in files if a['resource']==resource];needed=sum(a.get('expected_bytes',0) for a in subset if a.get('url') and not (args.output_root/a['path']).exists())
   print(f'{resource}\t{len(subset)} artifacts\t{needed/2**20:.1f} MiB uncached remote data')
  print('Catalogue scope:',catalog['scope']);return 0
 gather=Gather(args.output_root,maximum_file,maximum_total,args.offline,catalog['defaults']['timeout_seconds'])
 with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:rows=list(pool.map(gather.one,files))
 is_main=args.catalog.resolve()==(ROOT/'inputs/methylome_resources.json').resolve()
 receipt_path=ROOT/'provenance'/('methylome_gather.json' if is_main else args.catalog.stem+'_gather.json')
 old=json.loads(receipt_path.read_text())['artifacts'] if receipt_path.exists() else []
 selected={r['artifact'] for r in rows};catalog_ids={a['id'] for a in catalog['artifacts']};merged=[r for r in old if r['artifact'] not in selected and r['artifact'] in catalog_ids]+rows
 order={a['id']:i for i,a in enumerate(catalog['artifacts'])};merged.sort(key=lambda r:order.get(r['artifact'],len(order)))
 failed=[r for r in rows if r['status'] not in ['verified_local','verified_cache','downloaded_verified']]
 data=dict(completed_at=now(),script=str(Path(__file__).resolve()),script_sha256=digest_file(__file__),catalog=str(args.catalog.resolve()),catalog_sha256=digest_file(args.catalog),
  scope=catalog['scope'],review_date=catalog['review_date'],selected_artifacts=len(rows),failed_selected=len(failed),downloaded_bytes=sum(r.get('bytes',0) for r in rows if r['status']=='downloaded_verified'),
  limits=dict(max_file_bytes=maximum_file,max_download_bytes=maximum_total),artifacts=merged,resources=catalog.get('resources',[]),
  interpretation='Gathering is not benchmarking. Licences, genomic coordinates, platform compatibility and independent reference families must be checked before inference or voting.')
 write_json(receipt_path,data)
 write_tsv(ROOT/'source_data'/('methylome_resource_inventory.tsv' if is_main else args.catalog.stem+'_inventory.tsv'),merged,['artifact','resource','kind','status','path','bytes','sha256','git_blob_sha1','revision','url','source_local','error'])
 resources=[]
 for resource in catalog.get('resources',[]):
  rr=[r for r in merged if r['resource']==resource['id']];ok=sum(r['status'] in ['verified_local','verified_cache','downloaded_verified'] for r in rr)
  resources.append(dict(resource,domains=';'.join(resource['domains']),verified_artifacts=ok,listed_artifacts=len(rr),gather_status='verified' if rr and ok==len(rr) else 'partial' if rr else resource['access']))
 write_tsv(ROOT/'source_data'/('methylome_resource_catalog.tsv' if is_main else args.catalog.stem+'_catalog.tsv'),resources,['id','name','domains','types','reference_family','build','role','access','verified_artifacts','listed_artifacts','gather_status','citation','note'])
 print(f'Gathered / verified {len(rows)-len(failed)}/{len(rows)} selected artifacts. Catalogue contains {len(resources)} resource groups.',flush=True)
 for r in failed:print(r['artifact'],r['status'],r.get('error',''),flush=True)
 return 1 if failed and not args.allow_partial else 0
if __name__=='__main__':raise SystemExit(main())
