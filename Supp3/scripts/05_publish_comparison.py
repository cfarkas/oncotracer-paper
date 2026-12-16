"""Publish reviewed comparison data to Figure 4 without replacing baseline fits."""
import shutil
from support import *
def main():
 mapping={'method_assessment.tsv':'menet_comparison.tsv','shared_lineage_downsampling.tsv':'menet_shared_lineage_downsampling.tsv','recommended_resolution.tsv':'menet_recommended_resolution.tsv'}
 files=[]
 for src,dst in mapping.items():
  source=ROOT/'source_data'/src;target=FIG4/'source_data'/dst;shutil.copyfile(source,target);files.append(dict(source=stamp(source),output=stamp(target)))
 target=FIG4/'raw_data/MEnet'
 if not target.exists():target.symlink_to('../../Supp3/raw_data/MEnet',target_is_directory=True)
 write_json(FIG4/'provenance/menet_comparison.json',dict(completed_at=now(),script=stamp(__file__),
  assessment=stamp(ROOT/'provenance/assessment.json'),shared_stability=stamp(ROOT/'provenance/shared_stability.json'),
  interpretation='Retain domain-appropriate Nanomix projections; no MEnet fine label passes exploratory technical display gates. No biological accuracy ranking.',
  files=files))
 print('Published comparison source tables and linked raw MEnet reference to Figure 4',flush=True)
if __name__=='__main__':main()
