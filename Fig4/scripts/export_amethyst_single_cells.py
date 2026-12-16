"""Export the full GEO per-cell matrix and annotations from the original RDS."""
import gzip,shutil,subprocess
from single_cell_reference_utils import *
def main():
 raw=ROOT/'raw_data/single_cell_methylomes/amethyst_pbmc/GSE303678_pbmc_amethyst_object.RData.gz';receipt=load_json(BASE/'provenance/geo_files/amethyst_pbmc_object.json')
 inputs=dict(raw=stamp(raw),R_export=stamp(ROOT/'scripts/export_amethyst_metadata.R'),script=stamp(__file__))
 if inputs['raw']['sha256']!=receipt['sha256']:raise ValueError('Changed raw GEO object')
 rec=BASE/'provenance/amethyst_export.json';outputs=[BASE/'inputs/amethyst_cells.tsv',BASE/'inputs/amethyst_single_cell_regions.tsv.gz']
 if rec.exists():
  old=load_json(rec)
  if old['inputs']==inputs and all(sha(p['path'])==p['sha256'] for p in old['outputs']):print('Verified full PBMC cell matrix cache');return
 cache=BASE/'cache/amethyst_object.RData'
 with gzip.open(raw,'rb') as r,cache.open('wb') as w:shutil.copyfileobj(r,w,8*2**20)
 subprocess.run(['/usr/bin/Rscript',str(ROOT/'scripts/export_amethyst_metadata.R'),str(cache),*[str(p) for p in outputs]],check=True)
 write_json(rec,dict(completed_at=now(),inputs=inputs,outputs=[stamp(p) for p in outputs],reference_cells=3138,cell_regions=5377))
if __name__=='__main__':main()
