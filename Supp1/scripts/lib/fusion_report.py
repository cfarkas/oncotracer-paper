#!/usr/bin/env python3
"""Present verified native fusion evidence for Supplementary Figure 1."""
import argparse,csv,html,json,os,sys
from pathlib import Path
from supplementary_data import PAPER,sha,write_json
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from fusion_classification import write_review_html

def report(source='current'):
 if source!='current':raise ValueError('Select an explicit Supp1 export for other inputs')
 fig=PAPER/'Supp1';latest=fig/'results/latest'
 if not (latest/'run_manifest.json').exists():raise ValueError('Native evidence missing; run bash Supp1/run_fusions.sh')
 latest=latest.resolve();manifest=json.loads((latest/'run_manifest.json').read_text())
 if manifest.get('schema')!='dna-fusion-screen-v2':raise ValueError('Run bash Supp1/run_fusions.sh to generate native classifications first')
 small=['good_fusion_candidates.csv','strong_fusion_candidates.csv','sample_candidate_summary.csv','candidate_read_evidence.csv'];rows={}
 for name in small:
  expected=manifest['outputs'][name]
  if sha(latest/name)!=expected['sha256']:raise ValueError('Native classification checksum mismatch: '+name)
  with (latest/name).open(newline='') as f:rows[name]=list(csv.DictReader(f))
  if len(rows[name])!=expected['rows']:raise ValueError('Native classification row count mismatch')
 for name,expected in manifest['classification_artifacts'].items():
  if sha(latest/name)!=expected['sha256']:raise ValueError('Classification artifact checksum mismatch')
 # Keep the original scan export immutable. Presentation is generated separately.
 parent=fig/'reports/current';parent.mkdir(parents=True,exist_ok=True)
 destination=parent/('supp1-'+sha(latest/'run_manifest.json')[:12]+'-'+sha(Path(__file__))[:12]+'-'+sha(Path(write_review_html.__code__.co_filename))[:12]);destination.mkdir(exist_ok=True)
 names=small+['sample_fusion_candidates.csv','run_manifest.json']
 for name in names:
  target=destination/name
  if target.exists() or target.is_symlink():
   if not target.is_symlink():raise ValueError('Report data must link to its native export')
   target.unlink()
  target.symlink_to(os.path.relpath(latest/name,destination))
 html_path=destination/'fusion_candidates_classified.html'
 write_review_html(html_path,rows['sample_candidate_summary.csv'],rows['good_fusion_candidates.csv']+rows['strong_fusion_candidates.csv'],manifest['classification'])
 from fusion_sample_report import workbook
 workbook_path=destination/'fusion_candidates_by_sample.xlsx'
 workbook(workbook_path,[('Per sample',rows['sample_candidate_summary.csv']),('Good',rows['good_fusion_candidates.csv']),('Strong',rows['strong_fusion_candidates.csv'])],manifest['classification'])
 link=parent/'latest';temporary=parent/('.latest-'+str(os.getpid()))
 if link.exists() and not link.is_symlink():raise ValueError('Report latest must be a symlink')
 temporary.symlink_to(os.path.relpath(destination,parent),target_is_directory=True);temporary.replace(link)
 pointer=fig/'reports/latest.html'
 if pointer.is_symlink() or pointer.exists():pointer.unlink()
 target='current/latest/fusion_candidates_classified.html'
 pointer.write_text('<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="0;url='+target+'"><title>Supplementary Figure 1 report</title><a href="'+target+'">Open the Supplementary Figure 1 screening report</a>')
 receipt={'status':'complete','native_export':str(latest),'report_directory':str(destination),'good_count':len(rows['good_fusion_candidates.csv']),'strong_count':len(rows['strong_fusion_candidates.csv']),'included_sample_count':len(rows['sample_candidate_summary.csv']),'html':str(html_path),'workbook':str(workbook_path),'workbook_sha256':sha(workbook_path),'html_sha256':sha(html_path),'manifest_sha256':sha(latest/'run_manifest.json'),'source_export_modified':False}
 write_json(fig/'provenance/current_report.json',receipt)
 print(json.dumps(receipt,indent=2),flush=True);return receipt
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',default='current');a=p.parse_args();report(a.source)
