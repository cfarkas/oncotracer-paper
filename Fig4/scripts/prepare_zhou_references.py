"""Prepare compatible blood and CNS panels from the Zhou single-nucleus atlas."""
import numpy as np
from single_cell_reference_utils import *
def main():
 inventory=read_tsv(BASE/'source_data/zhou_reference_population_inventory.tsv');panels=[]
 for domain,key,aid in [('blood','blood_cells','sc_zhou_pbmc12'),('CNS','brain_cells','sc_zhou_cns38')]:
  rows=[r for r in inventory if int(r[key])>=POLICY['minimum_reference_cells']];ids=[r['subtype'] for r in rows];columns=[];sources=[]
  for c in ids:
   path=BASE/'cache/zhou_candidates'/('zhou_'+c+'.npz');rec=path.with_suffix('.json')
   if not path.exists() or not rec.exists():raise ValueError('Required subtype not cached: '+c)
   receipt=load_json(rec)
   if sha(path)!=receipt['output']['sha256']:raise ValueError('Changed cached reference')
   columns.append(np.load(path)['beta']);sources.append(stamp(rec))
  panel,ix=save_panel(aid,domain,'zhou2026_'+domain,ids,np.stack(columns,axis=1),sources,extra=dict(reference_level='published_single_nucleus_pseudobulks',reference_cells=sum(int(r['cells']) for r in rows),scope_reference_cells=sum(int(r[key]) for r in rows),metadata=stamp(BASE/'source_data/zhou_reference_population_inventory.tsv'),heldout_reference_test='not_available_from_published_subtype_averages',limitations='Published tracks pool the assigned subtype across tissues; scope counts identify representation, not a tissue-restricted reaggregation. No cell/donor holdout or biological accuracy is claimed. PBMC panel lacks granulocytes and marrow progenitors.' if domain=='blood' else 'Published subtype averages; not independent cell/donor holdouts. Conservatively grouped with related Tian brain reference for voting.'))
  panels.append(panel);print(aid,len(ids),'types',len(ix),'CpGs',flush=True)
 write_json(BASE/'inputs/zhou_atlas_manifest.json',panels)
 write_json(BASE/'provenance/zhou_preparation.json',dict(completed_at=now(),script=stamp(__file__),selection_code=stamp(ROOT/'scripts/single_cell_reference_utils.py'),training_policy=stamp(BASE/'inputs/training_policy.json'),panels=[stamp(p['path']) for p in panels],patient_label_training=False))
if __name__=='__main__':main()
