"""Summarize real held-out reference evidence separately from patient-mixture metrics."""
import collections
from benchmark_common import *
BASE=ROOT/'single_cell'
def main():
 output=[]
 for study,filename in [('Amethyst','amethyst_heldout_cells.tsv'),('Farlik','farlik_heldout_profiles.tsv')]:
  path=BASE/'source_data'/filename
  if not path.exists():continue
  rows=read_tsv(path)
  for label in sorted({r['true_published_label'] for r in rows}):
   all_rows=[r for r in rows if r['true_published_label']==label];valid=[r for r in all_rows if r['evaluated']=='True'];correct=sum(r['predicted_label']==label for r in valid)
   output.append(dict(study=study,published_label=label,heldout_profiles=len(all_rows),evaluable_profiles=len(valid),correct=correct,recall=correct/len(valid) if valid else '',heldout_unit='single_reference_cell' if study=='Amethyst' else 'reference_profile_single_cell_or_sorted_pool',validation_scope='within_reference_study;not_patient_or_donor_generalization'))
 write_tsv(BASE/'source_data/heldout_reference_summary.tsv',output)
 summary=[]
 for study in sorted({r['study'] for r in output}):
  rows=[r for r in output if r['study']==study];valid=[r['recall'] for r in rows if r['recall']!='']
  summary.append(dict(study=study,classes=len(rows),heldout_profiles=sum(r['heldout_profiles'] for r in rows),evaluable_profiles=sum(r['evaluable_profiles'] for r in rows),balanced_accuracy=sum(valid)/len(valid),biological_accuracy_validated=False))
 write_tsv(BASE/'source_data/heldout_reference_overview.tsv',summary)
 write_json(BASE/'provenance/reference_generalization.json',dict(completed_at=now(),script=stamp(__file__),inputs=[stamp(BASE/'source_data'/n) for n in ['amethyst_heldout_cells.tsv','farlik_heldout_profiles.tsv'] if (BASE/'source_data'/n).exists()],outputs=[stamp(BASE/'source_data'/n) for n in ['heldout_reference_summary.tsv','heldout_reference_overview.tsv']],interpretation='Author-label agreement conditional on published candidate features; not a cross-study method ranking or validation of patient mixture accuracy. Fine progenitor categories are not promoted into the Nanomix parent hierarchy.'))
 for r in summary:print(r['study'],r['classes'],'classes;',r['evaluable_profiles'],'held-out evaluable profiles; balanced label accuracy',round(r['balanced_accuracy'],4),flush=True)
if __name__=='__main__':main()
