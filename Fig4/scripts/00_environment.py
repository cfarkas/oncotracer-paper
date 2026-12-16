"""Record and check the actual isolated analysis environment."""
import importlib.metadata as md,subprocess,sys,shutil
from common import *

def main():
    packages=load_json(ROOT/'inputs/environment_lock.json')['python_packages']
    for name,version in packages.items():
        if md.version(name)!=version:raise RuntimeError(f'{name}: expected {version}, found {md.version(name)}')
    tools={}
    for name,args in [('modkit',['--version']),('samtools',['--version']),('Rscript',['--version'])]:
        path=shutil.which(name)
        if not path:raise FileNotFoundError(name)
        tools[name]=dict(path=path,version=subprocess.check_output([path]+args,text=True,stderr=subprocess.STDOUT).splitlines()[0])
    if tools['modkit']['version']!='modkit 0.6.1':raise RuntimeError('Extraction requires the checked modkit 0.6.1')
    import nanomix, numpy, scipy, pysam, pyliftover,matplotlib
    from nanomix.models import fit_nnls
    write_json(ROOT/'provenance/environment.json',dict(completed_at=now(),python=sys.version,executable=sys.executable,python_packages=packages,tools=tools,
        environment_scope='Fig4/env; source OncoTracer and global environments unchanged',reference_exists=REFERENCE.exists()))
    print('Figure 4 environment verified',flush=True)
if __name__=='__main__':main()
