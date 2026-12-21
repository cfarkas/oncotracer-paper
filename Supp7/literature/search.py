"""Build a reference set for the leukemia domain figure from open Europe PMC records."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv
import hashlib
import json
import os
import re
import time
import requests
from lxml import etree as ET

ROOT = Path(__file__).resolve().parent
CACHE = Path(os.environ["TAD_ARTICLES"])
CACHE.mkdir(exist_ok=True,parents=True)
API = 'https://www.ebi.ac.uk/europepmc/webservices/rest/'
TOPIC = '(TITLE_ABS:"topologically associating domains" OR TITLE_ABS:"TAD boundaries" OR TITLE_ABS:"chromatin domains" OR TITLE_ABS:"TAD boundary")'
QUERIES = [
    TOPIC+' AND (TITLE_ABS:Hi-C OR TITLE_ABS:chromatin)',
    TOPIC+' AND (TITLE_ABS:cancer OR TITLE_ABS:leukemia OR TITLE_ABS:methylation)',
    '(TITLE_ABS:"TADs" OR TITLE_ABS:"topologically associating domain") AND (TITLE_ABS:"insulation" OR TITLE_ABS:"Hi-C")',
    '(TITLE_ABS:"3D genome" OR TITLE_ABS:"chromatin architecture" OR TITLE_ABS:"Hi-C") AND (TITLE_ABS:AML OR TITLE_ABS:leukemia OR TITLE_ABS:"DNA methylation")',
]
FILTER = ' AND OPEN_ACCESS:Y AND IN_PMC:Y AND SRC:MED AND NOT PUB_TYPE:review AND NOT PUB_TYPE:retraction AND FIRST_PDATE:[2012-01-01 TO 2026-12-19]'


def load(url,path,args=None):
    if path.exists():
        return path.read_bytes()
    for n in range(3):
        try:
            r = requests.get(url,params=args,timeout=(8,35))
            if r.ok and len(r.content)>500:
                if path.suffix=='.xml':
                    ET.fromstring(r.content)
                else:
                    json.loads(r.content)
                path.write_bytes(r.content)
                return r.content
            if r.status_code in (404,403,400): break
        except (requests.RequestException, ValueError, ET.XMLSyntaxError):
            pass
        time.sleep(2**n)
    return None


def search():
    candidates = {}
    for i,q in enumerate(QUERIES):
        params = dict(query=q+FILTER,format='json',pageSize=1000,resultType='lite')
        data = load(API+'search',CACHE/f'search{i}.json',params)
        if not data: raise RuntimeError(f'Query {i} failed')
        obj = json.loads(data)
        print(i,obj['hitCount'],len(obj['resultList']['result']),flush=True)
        for r in obj['resultList']['result']:
            if not r.get('pmcid') or not r.get('doi'): continue
            title = r['title'].lower()
            if re.search('retract|correction|erratum|comment on|protocol for|review|perspective',title): continue
            candidates[r['pmcid']] = r
    return candidates


def relevance(r):
    title = r['title'].lower()
    return (6*bool(re.search(r'topologically|tad\b|\btads|insulation|domain boundar',title))+
            5*bool(re.search(r'leukemi|leukaemi|\ball\b|\baml\b|lymphob|methylation',title))+
            3*bool(re.search('chromatin|chromosome|hi-c|genome|ctcf',title))+
            2*bool(re.search('cancer|lympho|blood|tumor|tumour|hematopo|haematopo',title))+
            1.25*min(4,len(str(r.get('citedByCount',0)))))


def get(r):
    code = r['pmcid']
    time.sleep(.20)
    archive = f'https://pmc-oa-opendata.s3.amazonaws.com/{code}.1/{code}.1.xml'
    content = load(archive,CACHE/(code+'.xml'))
    return code if content else ''


if __name__=='__main__':
    candidates = search()
    queue = sorted(candidates.values(),key=lambda r:(-relevance(r),r['pmcid']))
    (CACHE/'candidates.json').write_text(json.dumps(queue,indent=2))
    print('Unique records', len(queue), flush=True)
    print('\n'.join(f"{x['pmcid']} {x['title'][:106]}" for x in queue[:8]),flush=True)
    with ThreadPoolExecutor(6) as workers:
        total = 0
        for i,item in enumerate(workers.map(get,queue[:205]),1):
            total += bool(item)
            if i%20==0: print('XML retrieved', total, 'of', i, flush=True)
