"""Download GEO-hosted single-cell inputs and record/verify their first-seen identity.

Publisher checksums are not invented. First-seen SHA256, length and HTTP revision
are saved locally; subsequent runs fail if a cached file changes.
"""
import argparse,concurrent.futures,hashlib,json,os,time,urllib.request,urllib.error,subprocess
from pathlib import Path
from gather_methylome_data import file_hashes,safe_destination,write_json,write_tsv,now
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'single_cell'
def main():
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--workers',type=int,default=6);parser.add_argument('--only',action='append');parser.add_argument('--offline',action='store_true');parser.add_argument('--include-base-calls',action='store_true');args=parser.parse_args()
 catalog=json.loads((BASE/'inputs/geo_resource_catalog.json').read_text());files=[r for r in catalog['resources'] if (not args.only or r['resource'] in args.only) and (args.include_base_calls or r['id']!='amethyst_pbmc_h5')]
 raw=ROOT/'raw_data/single_cell_methylomes';receipts=BASE/'provenance/geo_files';receipts.mkdir(parents=True,exist_ok=True)
 def one(a):
  out=safe_destination(raw,a['path']);receipt=receipts/(a['id']+'.json')
  try:
   if out.exists():
    if not receipt.exists():raise ValueError('Existing data lack a receipt; audit before reuse')
    old=json.loads(receipt.read_text());h=file_hashes(out)
    if h['sha256']!=old['sha256'] or old['url']!=a['url']:raise ValueError('Cached input identity changed')
    return dict(old,role=a['role'],status='verified_cache')
   if args.offline:raise ValueError('Missing offline input')
   out.parent.mkdir(parents=True,exist_ok=True);part=out.with_name(out.name+'.part')
   for attempt in range(5):
    try:
     request_url=a['url']+'?download=1'
     header=part.with_suffix('.headers');curl_log=part.with_suffix('.curl.log')
     with curl_log.open('w') as log:
      subprocess.run(['curl','--fail','--location','--silent','--show-error','--connect-timeout','45','--max-time','600','--speed-time','60','--speed-limit','4096','--max-filesize',str(catalog['maximum_file_bytes']),'--dump-header',str(header),'--output',str(part),request_url],stdout=log,stderr=subprocess.STDOUT,check=True)
     headers={k.strip():v.strip() for line in header.read_text().splitlines() if ':' in line for k,v in [line.split(':',1)]}
     n=part.stat().st_size;expected=int(headers.get('Content-Length',headers.get('content-length',a.get('expected_bytes',0))))
     if a.get('expected_bytes') and n!=a['expected_bytes']:raise ValueError('Downloaded size differs from metadata')
     if n>catalog['maximum_file_bytes']:raise ValueError('Payload ceiling')
     header.unlink();curl_log.unlink()
     if expected and n!=expected:raise ValueError('Truncated payload')
     with part.open('rb') as f:magic=f.read(100)
     if magic.lstrip().lower().startswith((b'<!doctype html',b'<html')):raise ValueError('HTML response is not methylome data')
     if str(out).endswith('.gz') and not magic.startswith(b'\x1f\x8b'):raise ValueError('Invalid gzip magic')
     if str(out).endswith('.h5') and not magic.startswith(b'\x89HDF\r\n\x1a\n'):raise ValueError('Invalid HDF5 magic')
     h=file_hashes(part);part.replace(out)
     r=dict(a,**h,status='downloaded_recorded',path=str(out),retrieved_at=now(),http_last_modified=headers.get('Last-Modified'),checksum_origin='locally_recorded_first_retrieval')
     write_json(receipt,r);print(a['id'],n,'bytes recorded',flush=True);return r
    except (TimeoutError,urllib.error.URLError,subprocess.CalledProcessError) as e:
     if attempt==4:raise
     print(a['id'],'retry',attempt+1,str(e),flush=True);time.sleep(min(45,10*(attempt+1)))
    finally:
     if part.exists():part.unlink()
  except Exception as e:
   print(a['id'],'FAILED',str(e),flush=True);return dict(a,status='failed',error=str(e))
 with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:rows=list(ex.map(one,files))
 oldpath=BASE/'provenance/geo_gather.json';old=json.loads(oldpath.read_text()).get('artifacts',[]) if oldpath.exists() else []
 ids={r['id'] for r in rows};merged=[r for r in old if r['id'] not in ids]+rows
 write_json(oldpath,dict(completed_at=now(),script=file_hashes(__file__),catalog=file_hashes(BASE/'inputs/geo_resource_catalog.json'),artifacts=merged,failed=sum(r['status']=='failed' for r in rows)))
 write_tsv(BASE/'source_data/geo_resource_inventory.tsv',merged,['id','resource','role','status','path','bytes','sha256','url','source','error'])
 return int(any(r['status']=='failed' for r in rows))
if __name__=='__main__':raise SystemExit(main())
