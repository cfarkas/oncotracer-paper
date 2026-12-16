#!/usr/bin/env python3
"""Transparent reporting heuristic; does not change fusion evidence or calling filters."""
import collections,csv,datetime as dt,html,json
from pathlib import Path
from supplementary_data import write_json,sha,stamp

import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from fusion_classification import POLICY,SCORE_FIELDS,assignment,score_event

def write_report(folder,rows,context,input_sources=()):
 folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
 scored=[score_event(r) for r in rows]
 scored.sort(key=lambda r:(not r['strong_candidate'],-r['score'],-int(r['split_templates']),r['library_id'],r['gene_pair']))
 fields=list(rows[0]) if rows else ['library_id','gene_pair','split_templates','discordant_pair_templates','unique_templates','support_class','ambiguous_gene_assignment']
 fields=[f for f in fields if f not in SCORE_FIELDS]+SCORE_FIELDS
 destination=folder/'fusion_candidates_scored.csv'
 with destination.open('w',newline='') as h:
  w=csv.DictWriter(h,fieldnames=fields);w.writeheader();w.writerows(scored)
 strong_count=sum(r['strong_candidate'] for r in scored)
 metadata={'created_utc':dt.datetime.now(dt.timezone.utc).isoformat(),**context,'scored_event_clusters':len(scored),'strong_candidate_count':strong_count,'good_or_strong_candidate_count':sum(r['good_candidate'] for r in scored),'good_candidate_label_count':sum(r['report_label']=='good_candidate' for r in scored),
  'report_label_counts':dict(collections.Counter(r['report_label'] for r in scored)),'score_policy':POLICY,
  'scoring_script':stamp(Path(__file__)),'inputs':[stamp(p) for p in input_sources],'output':stamp(destination)}
 write_json(folder/'report_manifest.json',metadata)
 fields_html=['library_id','gene_pair','split_templates','discordant_pair_templates','unique_templates','score','assignment_status','report_label','review_flags']
 body=[]
 for row in scored[:250]:
  css='ambiguous' if row['assignment_status']!='unambiguous' else 'strong' if row['strong_candidate'] else ''
  body.append('<tr class="'+css+'">'+''.join('<td>'+html.escape(str(row.get(k,'')))+'</td>' for k in fields_html)+'</tr>')
 title='Fusion candidate evidence ranking'
 doc='<!doctype html><html lang="en"><meta charset="utf-8"><title>'+title+'</title><style>body{font:15px system-ui;margin:30px;color:#000}table{border-collapse:collapse}td,th{padding:7px 10px;border-bottom:1px solid #ddd;text-align:left}th{background:#edf1f5}.ambiguous{background:#fff1dc}.strong{background:#e1f2e8}p{max-width:1100px}</style><h1>'+title+'</h1>'
 doc+='<p><b>'+html.escape(str(context.get('status','Unspecified status')))+'</b>. '+str(context.get('completed_libraries','?'))+' / '+str(context.get('expected_libraries','?'))+' libraries complete. '+str(strong_count)+' event clusters labeled <code>strong_candidate</code>.</p>'
 doc+='<p>Scores are a 0–100 heuristic for review, not a probability or confirmation of a fusion. Base score = min(100, 20 × distinct split templates + 5 × remaining distinct templates). Paired-end-only evidence is capped at 20; below-threshold evidence is capped at 10. Ambiguous or unknown gene assignment multiplies the score by 0.25 and caps it at 25; these records are retained and cannot be strong candidates. The good_candidate label requires 4 distinct split templates, unambiguous assignment and score ≥80; ≥5 distinct split templates upgrades the label to strong_candidate. Both require the split-supported evidence class. The good_candidate Boolean includes the stronger subset. Matched controls and breakpoint review remain separate requirements for biological interpretation.</p>'
 doc+='<p>Alternative overlapping gene assignments remain separate recorded alternatives, not independently validated events. <a href="fusion_candidates_scored.csv">Download all scored records (CSV)</a>; <a href="report_manifest.json">policy and provenance</a>. Showing the first 250 rows.</p>'
 doc+='<table><thead><tr>'+''.join('<th>'+html.escape(k.replace('_',' '))+'</th>' for k in fields_html)+'</tr></thead><tbody>'+''.join(body)+'</tbody></table></html>'
 (folder/'fusion_candidates_scored.html').write_text(doc)
 return metadata
