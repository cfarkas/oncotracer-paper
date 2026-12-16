"""Verify every required GEO reference, keeping optional base-call reprocessing explicit."""
import concurrent.futures
from benchmark_common import *
BASE=ROOT/'single_cell';RAW=ROOT/'raw_data/single_cell_methylomes'
def main():
 catalog=load_json(BASE/'inputs/geo_resource_catalog.json');required=[a for a in catalog['resources'] if a['id']!='amethyst_pbmc_h5']
 def one(a):
  raw=RAW/a['path'];p=BASE/'provenance/geo_files'/(a['id']+'.json')
  if not raw.exists() or not p.exists():raise ValueError('Missing required GEO input '+a['id'])
  old=load_json(p);h=stamp(raw)
  if h['sha256']!=old['sha256'] or old['url']!=a['url']:raise ValueError('Changed GEO data '+a['id'])
  return dict(a,**h,status='verified',checksum_origin=old['checksum_origin'])
 with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:rows=list(ex.map(one,required))
 write_tsv(BASE/'source_data/geo_resource_inventory.tsv',rows,['id','resource','role','status','path','bytes','sha256','url','source','checksum_origin'])
 write_json(BASE/'provenance/geo_verification.json',dict(completed_at=now(),script=stamp(__file__),catalog=stamp(BASE/'inputs/geo_resource_catalog.json'),required=len(required),verified=len(rows),total_bytes=sum(r['bytes'] for r in rows),optional_excluded=[dict(id='amethyst_pbmc_h5',reason='Full 3138-cell processed methylation matrix supplies the completed reference training; base-call reprocessing is optional and not claimed.')],artifacts=rows))
 print('Verified',len(rows),'required GEO inputs',flush=True)
if __name__=='__main__':main()
