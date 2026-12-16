"""Record the inference environment and verify original publisher checksums."""
import hashlib,importlib,importlib.metadata,platform,subprocess,sys
from support import *
def main():
 packages=['numpy','pandas','scipy','scikit-learn','torch','matplotlib','pysam','nanomix']
 distribution_versions={n:importlib.metadata.version(n) for n in packages}
 modules={n:importlib.import_module('sklearn' if n=='scikit-learn' else n) for n in packages}
 versions={n:getattr(module,'__version__',distribution_versions[n]) for n,module in modules.items()}
 module_paths={n:str(Path(module.__file__).resolve()) for n,module in modules.items()}
 binaries={n:subprocess.run([n,'--version'],capture_output=True,text=True,check=True).stdout.splitlines()[0] for n in ['samtools','modkit']}
 expected=load_json(ROOT/'inputs/menet_model_manifest.json')['versions']
 for name,key in [('numpy','numpy'),('pandas','pandas'),('torch','torch'),('scikit-learn','sklearn')]:assert versions[name]==expected[key],(name,versions[name],expected[key])
 checks=[]
 for row in load_json(ROOT/'raw_data/MEnet/download_receipts.json'):
  p=ROOT/'raw_data/MEnet'/row['name'];h=hashlib.md5()
  with p.open('rb') as f:
   for chunk in iter(lambda:f.read(8*1024*1024),b''):h.update(chunk)
  assert p.stat().st_size==row['size'] and h.hexdigest()==row['supplied_md5'] and sha(p)==row['sha256']
  checks.append(dict(name=row['name'],publisher_MD5_verified=True,**stamp(p)))
 sources=[]
 source=ROOT/'raw_data/MEnet/source';commit='7303e9ac316719da2a34dcde19fcb76c05320df2'
 for p in sorted(source.rglob('*')):
  if p.is_file() and '__pycache__' not in p.parts:
   sources.append(dict(url=f'https://raw.githubusercontent.com/yyoshiaki/MEnet/{commit}/'+p.relative_to(source).as_posix(),**stamp(p)))
 write_json(ROOT/'provenance/environment.json',dict(completed_at=now(),script=stamp(__file__),python=sys.version,executable=sys.executable,
  platform=platform.platform(),versions=versions,distribution_metadata_versions=distribution_versions,module_paths=module_paths,binaries=binaries,publisher_files=checks,source_commit=commit,source_files=sources,
  model_manifest=stamp(ROOT/'inputs/menet_model_manifest.json'),reference_identity=stamp(REFERENCE,False),
  compatibility='Pandas legacy pickle loader; native model architecture; native fold statistics with NaN-only replacement; no training dependencies needed.'))
 print('Environment and publisher checksums verified',flush=True)
if __name__=='__main__':main()
