"""Resumable, bounded HTTP range downloads of the catalogue's large GEO files.

Range boundaries, HTTP revision, chunk lengths and local checksums are verified.
A local SHA256 records first retrieval; it is not a publisher-certified checksum.
"""
import argparse,concurrent.futures,hashlib,json,time,urllib.request,subprocess
from pathlib import Path
from gather_methylome_data import file_hashes,safe_destination,write_json,now
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'single_cell'
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workers',type=int,default=8);p.add_argument('--only',action='append');args=p.parse_args()
 catalog=json.loads((BASE/'inputs/geo_resource_catalog.json').read_text())
 entries=sorted([a for a in catalog['resources'] if a.get('expected_bytes',0)>500*2**20 and (not args.only or a['id'] in args.only)],key=lambda a:a['expected_bytes'])
 for a in entries:
  out=safe_destination(ROOT/'raw_data/single_cell_methylomes',a['path']);receipt=BASE/'provenance/geo_files'/(a['id']+'.json')
  if out.exists() and receipt.exists():
   old=json.loads(receipt.read_text())
   if file_hashes(out)['sha256']!=old['sha256']:raise ValueError('Changed cached file '+str(out))
   print(a['id'],'verified cached',flush=True);continue
  size=a['expected_bytes']
  if size>catalog['maximum_file_bytes']:raise ValueError('File ceiling')
  header_text=subprocess.check_output(['curl','--fail','--silent','--show-error','--location','--head','--retry','5','--retry-all-errors','--retry-delay','3',a['url']+'?download=1'],text=True)
  head={k.lower().strip():v.strip() for line in header_text.splitlines() if ':' in line for k,v in [line.split(':',1)]}
  if int(head['content-length'])!=size:raise ValueError('Publisher size changed')
  revision=head.get('last-modified');etag=head.get('etag')
  chunkdir=BASE/'cache/download_ranges'/a['id'];chunkdir.mkdir(parents=True,exist_ok=True)
  lock=dict(url=a['url'],size=size,last_modified=revision,etag=etag,chunk_bytes=16*2**20)
  oldlock=chunkdir/'identity.json'
  if oldlock.exists() and json.loads(oldlock.read_text())!=lock:raise ValueError('HTTP source revision changed')
  write_json(oldlock,lock)
  def chunk(start):
   stop=min(start+lock['chunk_bytes'],size)-1;dest=chunkdir/str(start);meta=chunkdir/(str(start)+'.json')
   if dest.exists() and meta.exists():
    h=file_hashes(dest)
    if h['bytes']==stop-start+1 and h['sha256']==json.loads(meta.read_text())['sha256']:return dest
    raise ValueError('Changed cached range '+str(start))
   part=dest.with_suffix('.part')
   for retry in range(6):
    try:
     hpath=part.with_suffix('.headers')
     subprocess.run(['curl','--fail','--silent','--show-error','--location','--range',f'{start}-{stop}','--max-time','180','--dump-header',str(hpath),'--output',str(part),a['url']+f'?download=1&range_start={start}&attempt={retry}'],check=True)
     rh={k.lower().strip():v.strip() for line in hpath.read_text().splitlines() if ':' in line for k,v in [line.split(':',1)]}
     if rh.get('content-range')!=f'bytes {start}-{stop}/{size}':raise ValueError('Invalid range response')
     if rh.get('last-modified')!=revision:raise ValueError('Revision changed during transfer')
     if part.stat().st_size!=stop-start+1:raise ValueError('Short range')
     hpath.unlink()
     h=file_hashes(part);part.replace(dest);write_json(meta,dict(start=start,stop=stop,sha256=h['sha256']))
     print(a['id'],'range',start,'complete',flush=True);return dest
    except Exception:
     if retry==5:raise
     time.sleep(min(30,5*(retry+1)))
  with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
   chunks=list(pool.map(chunk,range(0,size,lock['chunk_bytes'])))
  out.parent.mkdir(parents=True,exist_ok=True);assembled=out.with_suffix(out.suffix+'.assembling')
  with assembled.open('wb') as w:
   for path in chunks:
    with path.open('rb') as r:
     for b in iter(lambda:r.read(8*2**20),b''):w.write(b)
  h=file_hashes(assembled)
  if h['bytes']!=size:raise ValueError('Assembled length mismatch')
  with assembled.open('rb') as f:magic=f.read(8)
  if out.suffix=='.gz' and not magic.startswith(b'\x1f\x8b'):raise ValueError('Invalid gzip')
  if out.suffix=='.h5' and magic!=b'\x89HDF\r\n\x1a\n':raise ValueError('Invalid HDF5')
  assembled.replace(out)
  write_json(receipt,dict(a,**h,path=str(out),status='downloaded_recorded',retrieved_at=now(),http_last_modified=revision,checksum_origin='locally_recorded_first_retrieval',range_manifest=file_hashes(oldlock)))
  for path in chunks:path.unlink()
  oldpart=out.with_name(out.name+'.part')
  if oldpart.exists():oldpart.unlink()
  print(a['id'],'assembled and verified',size,flush=True)
if __name__=='__main__':main()
