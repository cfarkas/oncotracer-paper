"""Copy the complete Leica acquisition from the mounted instrument share, verifying file lengths."""
from pathlib import Path
import os,sys,time,hashlib,json
from marrow_channels import local_name, save_assignments
os.umask(0o077)
from concurrent.futures import ThreadPoolExecutor

folder=Path(__file__).resolve().parents[1]/'raw_data_microscopy'/'LocalStudy6f449086d666035d'
source=Path(sys.argv[1])
folder.mkdir(parents=True,exist_ok=True,mode=0o700)
paths=sorted(source.glob('*.lif*'),key=lambda p: (p.suffix!='.lif','zeb1_zeb2' in p.name,p.name))
assert len(paths)==10 and {p.suffix for p in paths}=={'.lif','.lifext'}
def transfer(p):
    out=folder/local_name(p.name)
    part=folder/(out.name+'.part')
    expected=p.stat().st_size
    # Reuse complete downloads. Leave any active file copy by a second reader alone.
    other=folder/(out.name+'.parallel')
    while not out.exists() and other.exists() and time.time()-other.stat().st_mtime < 150:
        time.sleep(15)
    for attempt in range(5):
        try:
            if out.exists():
                assert out.stat().st_size==expected
                with out.open('rb') as src:
                    digest=hashlib.file_digest(src,'sha256').hexdigest()
            else:
                h=hashlib.sha256()
                start=time.time()
                print('Reading',p.name,expected,flush=True)
                with p.open('rb') as src, part.open('ab') as dst:
                    # GVFS cannot seek on this FTP server. Check any partial prefix
                    # against the stream before appending new bytes.
                    prefix=part.stat().st_size
                    with part.open('rb') as previous:
                        while prefix:
                            a=previous.read(min(4<<20,prefix))
                            if src.read(len(a)) != a:
                                raise ValueError('Source bytes differ from partial copy')
                            h.update(a)
                            prefix-=len(a)
                    while block:=src.read(4<<20):
                        dst.write(block)
                        h.update(block)
                if part.stat().st_size!=expected:
                    raise OSError(f'Truncated transfer {p.name} {part.stat().st_size} of {expected}')
                digest=h.hexdigest()
                part.replace(out)
                print('Copied',p.name,round(time.time()-start,1),'s',flush=True)
            return {'name':out.name,'acquisition_name':p.name,'bytes':expected,'sha256':digest}
        except OSError as err:
            print(p.name,err,flush=True)
            if attempt==4: raise
            time.sleep(8*(1+attempt))
with ThreadPoolExecutor(max_workers=6) as pool:
    results=list(pool.map(transfer,paths))
save_assignments(folder)
(folder/'leica_manifest.json').write_text(json.dumps(results,indent=2)+'\n')
print('Verified',len(results),sum(r['bytes'] for r in results),flush=True)
