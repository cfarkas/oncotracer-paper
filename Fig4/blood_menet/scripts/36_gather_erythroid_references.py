#!/usr/bin/env python3
"""Download reviewed erythroid references, verify file integrity, record hashes.

Public GET requests are used directly: a failing HTTP HEAD must not be treated
as proof a public GEO file cannot be downloaded. Data are candidates only.
"""
import argparse,concurrent.futures,hashlib,shutil,subprocess,time,urllib.request
from pathlib import Path
import pandas as pd
from refined_common import ROOT,stamp,write_json,now
DEFAULT=ROOT/'blood_menet/reference_correction_20261124/raw_data'
CORE_MANIFEST=ROOT/'blood_menet/reference_correction_20261124/reference_search/core_downloads.csv'


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--destination',type=Path,default=DEFAULT)
    ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--additional-manifest',type=Path,help='CSV of reviewed additional public reference files')
    a=ap.parse_args();dest=a.destination.resolve();dest.mkdir(parents=True,exist_ok=True)
    archive_tool=next((shutil.which(n) for n in ['7zz','7z','7za'] if shutil.which(n)),None)
    if archive_tool is None:raise SystemExit('7-Zip is required to validate downloaded archives.')
    fields=['accession','sample','title','url','expected_bytes']
    table=pd.read_csv(CORE_MANIFEST,usecols=fields).fillna('')
    if len(table)!=25:raise ValueError('Unexpected targeted file catalog; review before download.')
    if a.additional_manifest:
        additional=pd.read_csv(a.additional_manifest).fillna('')
        if not set(fields).issubset(additional.columns):raise ValueError('Additional manifest columns missing')
        table=pd.concat([table,additional],ignore_index=True).fillna('')
    table=table.drop_duplicates('url')
    def validate(path,expected,expected_md5=''):
        if expected and path.stat().st_size!=expected:raise ValueError('Downloaded byte count differs from source catalog')
        if str(path).endswith(('.bw','.bw.part')):
            # The authoritative BLUEPRINT size + MD5 validates the entire binary.
            # Do not require an unrelated optional reader after a large transfer.
            if not expected_md5:raise ValueError('BigWig requires an authoritative source MD5')
        else:
            check=subprocess.run([archive_tool,'t',str(path)],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=180)
            if check.returncode:raise ValueError('7-Zip integrity check failed')
        if expected_md5:
            h=hashlib.md5()
            with path.open('rb') as stream:
                for chunk in iter(lambda:stream.read(8*1024**2),b''):h.update(chunk)
            if h.hexdigest()!=expected_md5:raise ValueError('Source MD5 checksum mismatch')
        return stamp(path)
    def fetch(row):
        folder=dest/row['accession'];folder.mkdir(exist_ok=True)
        path=folder/row['url'].rsplit('/',1)[1];partial=path.with_name(path.name+'.part');expected=int(row['expected_bytes'] or 0);expected_md5=str(row.get('expected_md5',''))
        receipt=dict(**row,path=str(path),admission_status='candidate_not_trained',started_at=now())
        try:
            if path.exists():
                proof=validate(path,expected,expected_md5);return receipt|dict(status='verified_existing',file=proof,finished_at=now())
            # Reuse a complete prior transfer only after size and CRC verification.
            if partial.exists() and (not expected or partial.stat().st_size==expected):
                try:
                    validate(partial,expected,expected_md5);partial.replace(path)
                    return receipt|dict(status='verified_existing_transfer',file=stamp(path),finished_at=now())
                except ValueError:
                    if expected:partial.unlink()
            for attempt in range(3):
                try:
                    offset=partial.stat().st_size if partial.exists() else 0
                    headers={'User-Agent':'Fig4-reference-download/1.0'}
                    if offset:headers['Range']=f'bytes={offset}-'
                    request=urllib.request.Request(row['url'],headers=headers)
                    with urllib.request.urlopen(request,timeout=60) as response:
                        if response.status==206:
                            if not response.headers.get('Content-Range','').startswith(f'bytes {offset}-'):
                                raise ValueError('Server returned a different byte range')
                            mode='ab'
                        elif response.status==200:mode='wb'
                        else:raise ValueError('Unexpected HTTP response: '+str(response.status))
                        with partial.open(mode) as output:
                            shutil.copyfileobj(response,output,length=1024*1024)
                    validate(partial,expected,expected_md5);partial.replace(path)
                    return receipt|dict(status='downloaded',file=stamp(path),finished_at=now())
                except Exception:
                    if partial.exists():partial.unlink()
                    if attempt==2:raise
                    time.sleep(2*(attempt+1))
        except Exception as e:
            if partial.exists():partial.unlink()
            return receipt|dict(status='failed',error=str(e),finished_at=now())
    records=[];start=time.monotonic()
    def publish():
        write_json(dest/'erythroid_download_manifest.json',dict(updated_at=now(),destination=str(dest),
            archive_integrity_tool=archive_tool,core_manifest=stamp(CORE_MANIFEST),
            additional_manifest=stamp(a.additional_manifest) if a.additional_manifest else None,
            studies={'GSE56491':'24 cultured erythroid profiles: 12 adult bone-marrow-derived and 12 fetal-liver-derived; M/U signals require preprocessing.',
                     'GSE128267':'24 ERRBS profiles: 3 HSPC controls and 21 erythroid maturation profiles; cultured cord-blood-derived cells.'},
            admission_status='No downloaded profile is automatically admitted to fitting.',
            completed_files=sum(r['status']!='failed' for r in records),failed_files=sum(r['status']=='failed' for r in records),
            completed_bytes=sum(r.get('file',{}).get('bytes',0) for r in records),files=records,
            script=stamp(__file__),elapsed_seconds=time.monotonic()-start))
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1,min(a.workers,4))) as pool:
        futures=[pool.submit(fetch,r) for r in table.to_dict('records')]
        for future in concurrent.futures.as_completed(futures):
            r=future.result();records.append(r);print(r['accession'],r['sample'],r['status'],flush=True);publish()
    publish()
    if any(r['status']=='failed' for r in records):raise SystemExit('Some downloads failed; see manifest. Failed partial files were removed.')

if __name__=='__main__':main()
