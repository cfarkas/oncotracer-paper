#!/usr/bin/env python3
"""Represent every included library once; share a row for exact cross-platform links."""
from pathlib import Path
import re
from paper_data import PAPER,DATA,PROV,read_table,table,write_json,stamp

def sample_sort(value):
 return [(0,int(x)) if x.isdigit() else (1,x.lower()) for x in re.split(r'(\d+)',re.sub(r'[-_ ]','',value))]

def build_rows(meta):
 index={r['library_id']:r for r in meta}
 if len(index)!=len(meta):raise ValueError('Duplicate library metadata')
 paired={};used=set()
 for r in meta:
  if r['collection']!='ONT':continue
  links=[k for k in r['linked_illumina_libraries'].split(';') if k]
  if len(links)>1 or any(k not in index or index[k]['collection']=='ONT' for k in links):raise ValueError('Ambiguous or excluded Illumina counterpart: '+r['library_id'])
  if links:
   if links[0] in used:raise ValueError('Illumina counterpart linked to more than one ONT library')
   paired[r['library_id']]=links[0];used.add(links[0])
 rows=[]
 for r in meta:
  key=r['library_id']
  if key in used:continue
  cna=paired.get(key,key);ont=key if r['collection']=='ONT' else ''
  represented=[key]+([cna] if cna!=key else [])
  rows.append(dict(r,selected_library_id=cna,ont_library_id=ont,represented_libraries=';'.join(represented),
   figure_panel='A' if r['collection']=='FFPE' else 'B',
   technologies='Illumina + ONT' if cna!=key else 'ONT' if ont else 'Illumina'))
 flat=[k for r in rows for k in r['represented_libraries'].split(';')]
 if len(flat)!=len(set(flat)) or set(flat)!=set(index):raise ValueError('Display rows must represent every included library exactly once')
 rows.sort(key=lambda r:(r['figure_panel'],r['analysis_role']=='control',r['pathology_family'] if r['figure_panel']=='A' else '',sample_sort(r['sample'])))
 return rows

def main():
 rows=build_rows(read_table(DATA/'library_metadata.tsv'));table(DATA/'figure_row_metadata.tsv',rows)
 evidence=read_table(PAPER/'scripts/figure1_exclusion_evidence.tsv')
 if {r['library_id'] for r in evidence}!={r['library_id'] for r in read_table(DATA/'excluded_libraries.tsv')}:raise ValueError('Exclusion evidence and scope disagree')
 table(DATA/'study_exclusion_evidence.tsv',evidence)
 write_json(PROV/'study_rows.json',{'script':stamp(Path(__file__)),'inputs':[stamp(DATA/'library_metadata.tsv'),stamp(PAPER/'scripts/figure1_exclusion_evidence.tsv'),stamp(PAPER/'scripts/figure1_exclusions.tsv')],'outputs':[stamp(DATA/'figure_row_metadata.tsv')],
  'included_libraries':sum(len(r['represented_libraries'].split(';')) for r in rows),'display_rows':len(rows),'exact_cross_platform_pairs':sum(r['selected_library_id']!=r['library_id'] for r in rows),
  'pairing':'Exact recorded aliases only; no claim of sequencing simultaneity or independent patients'})
 print('Figure rows:',len(rows),'; exact paired rows:',sum(r['selected_library_id']!=r['library_id'] for r in rows),flush=True)
if __name__=='__main__':main()
