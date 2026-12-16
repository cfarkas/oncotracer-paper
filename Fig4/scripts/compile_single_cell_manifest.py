"""Combine completed reference panels without changing their study dependencies."""
from benchmark_common import *
BASE=ROOT/'single_cell'
def main():
 sources=[p for p in [BASE/'inputs/amethyst_atlas_manifest.json',BASE/'inputs/zhou_atlas_manifest.json',BASE/'inputs/farlik_atlas_manifest.json'] if p.exists()]
 panels=[a for p in sources for a in load_json(p)]
 if not panels:raise ValueError('No completed single-cell reference preparation')
 for a in panels:
  if sha(a['path'])!=a['prepared']['sha256']:raise ValueError('Changed prepared panel '+a['id'])
 write_json(BASE/'inputs/atlas_manifest.json',panels)
 write_tsv(BASE/'source_data/reference_panels.tsv',[dict(atlas=a['id'],domain=a['domain'],reference_family=a['source_family'],categories=len(a['cells']),markers=a['markers'],reference_level=a['reference_level'],reference_cells=a.get('reference_cells',a.get('single_cells','')),scope_reference_cells=a.get('scope_reference_cells',''),training_cells=a.get('training_cells',''),holdout_cells=a.get('holdout_cells',''),labels=';'.join(a['cells']),limitations=a.get('limitations','')) for a in panels])
 write_json(BASE/'provenance/reference_manifest.json',dict(completed_at=now(),script=stamp(__file__),inputs=[stamp(p) for p in sources],output=stamp(BASE/'inputs/atlas_manifest.json'),panels=len(panels),patient_label_training=False))
 print('Compiled',len(panels),'new reference panels',flush=True)
if __name__=='__main__':main()
