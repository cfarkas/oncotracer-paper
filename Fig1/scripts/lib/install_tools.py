#!/usr/bin/env python3
"""Check paper dependencies, or restore missing locked third-party environments."""
import argparse,importlib.metadata,json,os,shutil,subprocess,sys,urllib.request
from pathlib import Path
from paper_data import PAPER,PROV,sha,write_json
BASE=PAPER.parent;LOCK=PAPER/'scripts/locks';CONDA=Path('LocalDisk66e19dbc80814b23/anaconda3/bin/conda')

def main():
 p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group();g.add_argument('--check',action='store_true');g.add_argument('--install',action='store_true');p.add_argument('--oncotracer',type=Path,help='Install dependencies for this verified stable executable (requires the existing verified release receipt)');a=p.parse_args()
 manifest=json.loads((LOCK/'tools.json').read_text());results=[]
 if a.install:
  urls={'MARLIN':'https://github.com/hovestadt/MARLIN.git','sturgeon':'https://github.com/UMCUGenetics/sturgeon.git'}
  for name,commit in manifest['git_commits'].items():
   dest=BASE/'tools'/name
   if not dest.exists():
    dest.parent.mkdir(parents=True,exist_ok=True)
    subprocess.run(['git','clone','--no-checkout',urls[name],str(dest)],check=True)
    subprocess.run(['git','-C',str(dest),'checkout','--detach',commit],check=True)
  model_urls={'tools/MARLIN/MARLIN_realtime/files/marlin_v1.model.hdf5':'https://zenodo.org/records/15565404/files/marlin_v1.model.hdf5?download=1','resources/sturgeon_models/general.zip':'https://www.dropbox.com/s/yzca4exl40x9ukw/general.zip?dl=1'}
  for asset in manifest['assets']:
   f=BASE/asset['relative_path']
   if not f.exists() and asset['relative_path'] in model_urls:
    f.parent.mkdir(parents=True,exist_ok=True);partial=f.with_suffix(f.suffix+'.download')
    with urllib.request.urlopen(model_urls[asset['relative_path']],timeout=60) as response,partial.open('wb') as out:shutil.copyfileobj(response,out)
    if sha(partial)!=asset['sha256']:raise ValueError('Downloaded model differs from locked checksum: '+str(f))
    partial.replace(f)
  for name,prefix in manifest['environment_prefixes'].items():
   if not (Path(prefix)/'conda-meta/history').exists():
    subprocess.run([str(CONDA),'create','-y','-p',prefix,'--file',str(LOCK/(name+'-linux-64.explicit.txt'))],check=True)
    subprocess.run([str(Path(prefix)/'bin/python'),'-m','ensurepip','--upgrade'],check=True)
    # Pip-only packages are restored separately; frozen local source uses the locked Git checkout.
    req=LOCK/(name+'-pip-only.txt')
    if req.exists() and req.read_text().strip():subprocess.run([str(Path(prefix)/'bin/python'),'-m','pip','install','--no-deps','-r',str(req)],check=True)
  target=PAPER/'.tools/figure1'
  if not (target/'bin/python').exists():
   subprocess.run([str(CONDA),'create','-y','-p',str(target),'python=3.12','pip'],check=True)
   subprocess.run([str(target/'bin/python'),'-m','pip','install','-r',str(LOCK/'figure-python-requirements.txt')],check=True)
   print('Figure environment installed:',target,'(set FIGURE_PYTHON to its bin/python)')
 for name,prefix in manifest['environment_prefixes'].items():
  available=(Path(prefix)/'conda-meta/history').exists()
  if available:
   actual=subprocess.check_output([str(CONDA),'list','-p',prefix,'--explicit','--md5'],text=True)
   spec=lambda text:{line for line in text.splitlines() if line.startswith('http')}
   available=spec(actual)==spec((LOCK/(name+'-linux-64.explicit.txt')).read_text())
  results.append({'component':name+' locked Conda packages','available':available,'path':prefix})
 figure_packages=dict(manifest['figure_packages'])
 extra_figure=LOCK/'figure-extra-packages.json'
 if extra_figure.exists():figure_packages.update(json.loads(extra_figure.read_text()))
 for pkg,version in figure_packages.items():
  try:actual=importlib.metadata.version(pkg)
  except importlib.metadata.PackageNotFoundError:actual='missing'
  results.append({'component':pkg,'available':actual==version,'expected':version,'actual':actual})
 for asset in manifest['assets']:
  f=BASE/asset['relative_path'];ok=f.is_file() and sha(f)==asset['sha256'];results.append({'component':asset['relative_path'],'available':ok,'sha256':asset['sha256']})
 for name,commit in manifest['git_commits'].items():
  path=BASE/'tools'/name;r=subprocess.run(['git','-C',str(path),'rev-parse','HEAD'],capture_output=True,text=True)
  results.append({'component':name+' source','available':r.returncode==0 and r.stdout.strip()==commit,'expected_commit':commit})
 for name,path in [('hg38 reference',BASE/'references/samurai_hg38/genome.fa'),('hg38 gene annotation',Path('LocalDisk66e19dbc80814b23/annovar/humandb/hg38_refGene.txt')),('modkit',Path('LocalDisk66e19dbc80814b23/anaconda3/envs/marlin/bin/modkit')),('samtools',Path('LocalDisk66e19dbc80814b23/anaconda3/envs/marlin/bin/samtools'))]:
  results.append({'component':name,'available':path.is_file(),'path':str(path)})
 extra=LOCK/'sturgeon-helper-binaries.json'
 if extra.exists():
  for binary in json.loads(extra.read_text())['binaries']:
   f=Path(binary['path']);results.append({'component':'Sturgeon helper '+binary['tool'],'available':f.is_file() and sha(f)==binary['sha256'],'path':str(f),'version':binary['version']})
 if a.oncotracer:
  receipt=Path(os.environ['BENCHMARK_CONTROL'])/'verified-release.json'
  if not receipt.is_file():raise SystemExit('Verified stable 3.0 release receipt is not available; candidate dependencies will not be relabeled stable.')
  r=json.loads(receipt.read_text())
  # The existing gate checks exact provenance and publication before any benchmark launch.
  sys.path.insert(0,str(receipt.parent));import launch_after_release as gate
  gate.validate_release(r)
  if str(a.oncotracer.resolve())!=str(Path(r['native_executable']).resolve()):raise SystemExit('Use the exact native binary in the verified release receipt')
  subprocess.run([str(a.oncotracer),'install','--conda'],check=True)
 write_json(PROV/'environment-check.json',{'checks':results,'all_available':all(r['available'] for r in results),'installation_requested':a.install,'locked_assets':str(LOCK/'tools.json')})
 for r in results:print(('OK   ' if r['available'] else 'CHECK')+r['component'])
 if not all(r['available'] for r in results):raise SystemExit(2)
if __name__=='__main__':main()
