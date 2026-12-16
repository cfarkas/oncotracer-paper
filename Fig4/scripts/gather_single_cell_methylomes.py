"""Gather public single-cell methylome resources with immutable content checksums."""
import argparse,concurrent.futures,json,sys
from pathlib import Path
from gather_methylome_data import Gather,validate_catalog,write_json,write_tsv,file_hashes,now
ROOT=Path(__file__).resolve().parents[1]
def main():
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--offline',action='store_true');parser.add_argument('--plan',action='store_true')
 parser.add_argument('--workers',type=int,default=6);parser.add_argument('--only',action='append')
 args=parser.parse_args();path=ROOT/'single_cell/inputs/resource_catalog.json';catalog=json.loads(path.read_text());validate_catalog(catalog)
 files=[a for a in catalog['artifacts'] if not args.only or a['resource'] in args.only]
 raw=ROOT/'raw_data/single_cell_methylomes'
 if args.plan:
  print(len(files),'files;',round(sum(a['expected_bytes'] for a in files if not (raw/a['path']).exists())/2**30,2),'GiB uncached');return 0
 d=catalog['defaults'];gather=Gather(raw,d['maximum_file_bytes'],d['maximum_download_bytes'],args.offline,d['timeout_seconds']);rows=[]
 def one(a):
  r=gather.one(a);print(r['artifact'],r['status'],r.get('error',''),flush=True);return r
 with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
  rows=list(ex.map(one,files))
 failed=[r for r in rows if r['status'] not in ['downloaded_verified','verified_cache','verified_local']]
 receipt=ROOT/'single_cell/provenance/gather.json';old=json.loads(receipt.read_text()).get('artifacts',[]) if receipt.exists() else []
 ids={r['artifact'] for r in rows};merged=[r for r in old if r['artifact'] not in ids]+rows
 write_json(receipt,dict(completed_at=now(),script=file_hashes(__file__),catalog=file_hashes(path),artifacts=merged,selected=len(files),failed=len(failed)))
 write_tsv(ROOT/'single_cell/source_data/resource_inventory.tsv',merged,['artifact','resource','kind','status','path','bytes','sha256','url','error'])
 print('Single-cell resources verified:',len(rows)-len(failed),'/',len(rows),flush=True)
 return 1 if failed else 0
if __name__=='__main__':raise SystemExit(main())
