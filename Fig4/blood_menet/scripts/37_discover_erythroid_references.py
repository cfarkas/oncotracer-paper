#!/usr/bin/env python3
"""Refresh focused primary-source discovery without admitting data to training."""
import argparse,datetime,json,time,urllib.parse,urllib.request
from pathlib import Path
import pandas as pd
from refined_common import ROOT,write_json,stamp,now
QUERIES={
 'erythroid_methylation':'"Homo sapiens"[Organism] AND (erythroid OR erythroblast) AND methylation AND GSE[Entry Type]',
 'nucleated_red_cells':'"Homo sapiens"[Organism] AND ("nucleated red" OR nRBC) AND methylation AND GSE[Entry Type]'}


def get(endpoint,parameters):
    url='https://eutils.ncbi.nlm.nih.gov/entrez/eutils/'+endpoint+'?'+urllib.parse.urlencode(parameters)
    with urllib.request.urlopen(url,timeout=45) as response:return json.load(response)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,default=ROOT/'blood_menet/reference_correction_20261124/reference_search')
    a=ap.parse_args();folder=a.output/('discovery_'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    folder.mkdir(parents=True,exist_ok=False);ids=set();searches=[]
    for label,query in QUERIES.items():
        start=0
        while True:
            result=get('esearch.fcgi',dict(db='gds',term=query,retmode='json',retmax=100,retstart=start))
            write_json(folder/f'{label}_{start}_esearch.json',result)
            block=result['esearchresult'];ids.update(block['idlist']);searches.append(dict(label=label,query=query,count=int(block['count'])))
            start+=len(block['idlist'])
            if start>=int(block['count']) or not block['idlist']:break
            time.sleep(.4)
        time.sleep(.4)
    rows=[];ids=sorted(ids)
    for start in range(0,len(ids),60):
        result=get('esummary.fcgi',dict(db='gds',id=','.join(ids[start:start+60]),retmode='json'))
        write_json(folder/f'summaries_{start}.json',result)
        for uid in result['result']['uids']:
            r=result['result'][uid]
            rows.append(dict(accession=r.get('accession'),title=r.get('title'),samples=r.get('n_samples'),
                summary=r.get('summary'),review_status='unreviewed; no training admission',
                source_url='https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc='+r.get('accession','')))
        time.sleep(.4)
    pd.DataFrame(rows).to_csv(folder/'GEO_candidates.csv',index=False)
    write_json(folder/'provenance.json',dict(created_at=now(),queries=searches,unique_GEO_records=len(rows),script=stamp(__file__),
       caveat='Text matches include RNA/histone methylation, disease, mixed tissues, and duplicate superseries. Review sample identities and assay before use.'))
    print(folder);print('Retrieved',len(rows),'candidate GEO records for review.')

if __name__=='__main__':main()
