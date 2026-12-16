#!/usr/bin/env python3
"""Export coded per-library CNS corrections and explicitly unresolved annotations."""
from pathlib import Path
from paper_data import PAPER,DATA,read_table,table,write_json,stamp
from methylation_sources import sources
METHYLATION_SOURCES,CALLSET=sources()
PPTX={'LocalStudy83a15a5ff7b6633c','LocalStudy64b2f616913a1491','LocalStudyedcb7f25ddedac4a','LocalStudy2c3490f3a7fed0bf','LocalStudya2d6a6a8276176f8','LocalStudy82fd026e552a04d5','LocalStudy20879c1ee3b8323a'}
LINKS={'LocalStudy64b2f616913a1491':'CNS-link-01','LocalStudyedcb7f25ddedac4a':'CNS-link-01','LocalStudy2c3490f3a7fed0bf':'CNS-link-02','LocalStudya2d6a6a8276176f8':'CNS-link-02'}
def main():
 models={r['library_id']:r for r in read_table(METHYLATION_SOURCES['fig1_methylation_status']) if r['model']=='Sturgeon'}
 rows=[]
 for r in read_table(DATA/'figure_display_rows.tsv'):
  sample=r['sample'];key=r['library_id']
  if key not in models or models[key]['status']=='not_applicable':continue
  m=models[key];status='not_assessable' if m['status']!='completed' else 'inconclusive_class_score_below_0.8' if float(m['top_score'])<.8 else 'high_model_score_not_pathology_confirmation'
  notes=[]
  if sample in LINKS:notes.append('Shares registry patient with excluded LocalStudy2c3490f3a7fed0bf' if sample=='LocalStudya2d6a6a8276176f8' else 'Separate library from a shared registry patient; not an independent patient replicate')
  if sample=='LocalStudy20879c1ee3b8323a':notes.append('Recorded pineal site versus pituitary methylation class remains unresolved; primary CNA failed, coarse relative ichorCNA fallback passed')
  if sample=='LocalStudya2d6a6a8276176f8':notes.append('Raw specimen type is generic solid tumor; CNS routing comes from recorded craniospinal diagnosis; zero primary accepted CNAs does not establish a normal genome')
  if sample=='LocalStudy82fd026e552a04d5':notes.append('Very few CpGs; insufficient CNA reads; retained as an inconclusive result, not a QC pass')
  if sample=='LocalStudy2c3490f3a7fed0bf':notes.append('No observed CpGs or MAPQ-filtered usable autosomal reads; retained as an explicit QC failure')
  rows.append(dict(library_id=key,sample=sample,in_emailed_PPTX=sample in PPTX,clinical_annotation=r['clinical_diagnosis'],shared_patient_group=LINKS.get(sample,''),Sturgeon_status=m['status'],Sturgeon_class=m['top_class'],Sturgeon_score=m['top_score'],covered_probes=m['covered_probes'],interpretation=status,primary_CNA_assessment=r['primary_cna_assessment'],displayed_CNA_method=r['profile_source'],displayed_CNA_count=r['cna_call_label'],mean_depth_x=r['mean_depth_x'],notes='; '.join(notes)))
 table(DATA/'CNS_review_results.tsv',rows)
 write_json(PAPER/'Fig1/provenance/cns_revision_report.json',dict(script=stamp(Path(__file__)),inputs=[stamp(METHYLATION_SOURCES['fig1_methylation_status']),stamp(DATA/'figure_display_rows.tsv'),stamp(PAPER/'scripts/lib/methylation_sources.py')]+CALLSET['selection_files'],methylation_callset=CALLSET,output=stamp(DATA/'CNS_review_results.tsv'),excluded_emailed_samples=sorted(PPTX-{r['sample'] for r in rows}),privacy='Coded libraries only; registry identifiers used for linkage are not exported.'))
 print('CNS report:',len(rows),'included libraries;',sum(r['in_emailed_PPTX'] for r in rows),'retained PPTX cases; excluded:',', '.join(sorted(PPTX-{r['sample'] for r in rows})))
if __name__=='__main__':main()
