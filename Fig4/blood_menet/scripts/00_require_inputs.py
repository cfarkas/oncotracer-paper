#!/usr/bin/env python3
"""Verify/fetch donor metadata and require reproducible adult reference caches."""
from pathlib import Path
import argparse,hashlib,importlib.util,json,sys,urllib.request
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/"blood_menet"
URL="https://ars.els-cdn.com/content/image/1-s2.0-S1934590916303605-mmc2.xlsx"
SHA="2989b40197fff12e59925b21a2f1a458daf1fc70e77883209780d1157238d63a"
def main():
 a=argparse.ArgumentParser();a.add_argument("--cache-references",action="store_true");a.add_argument("--offline",action="store_true");args=a.parse_args()
 path=BASE/"raw_data/farlik_table_s1.xlsx"
 if not path.exists():
  if args.offline:raise FileNotFoundError(path)
  path.parent.mkdir(parents=True,exist_ok=True)
  with urllib.request.urlopen(URL,timeout=60) as f:data=f.read(2000000)
  if hashlib.sha256(data).hexdigest()!=SHA:raise ValueError("Publisher donor metadata checksum differs from audited copy")
  part=path.with_suffix(".part");part.write_bytes(data);part.replace(path)
 if hashlib.sha256(path.read_bytes()).hexdigest()!=SHA:raise ValueError("Donor metadata changed")
 print("Publisher Table S1 donor metadata verified")
 if not args.cache_references:return
 sys.path.insert(0,str(ROOT/"scripts"))
 import prepare_marrow_refinement as source
 resources=json.loads((ROOT/"single_cell/inputs/geo_resource_catalog.json").read_text())["resources"]
 records=[r for r in resources if r["resource"]=="farlik2016" and r["tissue"] in ["peripheral_blood","bone_marrow"]]
 assert len(records)==197
 (ROOT/"refinement/cache/genome_bins").mkdir(parents=True,exist_ok=True)
 for r in records:
  p=ROOT/"refinement/cache/genome_bins"/(r["id"]+".npz")
  if not p.exists() or not p.with_suffix(".json").exists():
   source.cache_one(dict(r,label={"HSCbm":"HSC","MPPbm":"MPP"}.get(r["cell_type"],r["cell_type"])))
 print("All 197 required reference caches are present; preparation verifies content identities")
if __name__=="__main__":main()
