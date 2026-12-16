#!/usr/bin/env python3
"""Write a descriptive report from existing audits; no classification/inference."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
import pandas as pd
BASE=Path(__file__).resolve().parents[1]

def stamp(path):
 path=Path(path).resolve();return dict(path=str(path),bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest())

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);args=p.parse_args();root=args.root.resolve()
 if not root.is_relative_to((BASE/'classifier_coverage_audit').resolve()):raise ValueError('Audit namespace required')
 audit=json.loads((root/'audit.json').read_text())
 for item in audit['outputs']:assert stamp(item['path'])==item
 d=pd.read_csv(root/'summary.tsv',sep='\t');loss=pd.read_csv(root/'loss_decomposition.tsv',sep='\t').set_index('sample');extract=pd.read_csv(root/'sturgeon_extract_counts.tsv',sep='\t')
 marlin=pd.read_csv(root/'marlin_pileup_counts.tsv',sep='\t') if (root/'marlin_pileup_counts.tsv').stat().st_size>1 else pd.DataFrame()
 n=len(d);ncns=int(d.model.eq('Sturgeon').sum());nblood=int(d.model.eq('MARLIN').sum());common={};qpaths=[]
 for sid in d[d.model.eq('MARLIN')]['sample']:
  qpath=root/'common_qc'/(sid+'_common_qc.json');q=json.loads(qpath.read_text());assert q['status']=='passed' and q['sample']==sid;common[sid]=q;qpaths.append(qpath)
 support=[]
 for row in d[d.model.eq('Sturgeon')].itertuples():
  ca=np.load(root/(row.sample+'_original_sturgeon_probe_counts.npz'))['counts'];cb=np.load(root/(row.sample+'_candidate_sturgeon_probe_counts.npz'))['counts']
  lost=(ca[:,1]!=ca[:,2])&(cb[:,1]==cb[:,2]);missing=lost&(ca[:,7]+ca[:,8]==0);context=lost&(ca[:,4]+ca[:,5]==0)
  support.append(dict(sample=row.sample,lost_features=int(lost.sum()),only_missing_parent_support=int(missing.sum()),only_nonquery_CpG_support=int(context.sum()),both=int((missing&context).sum()),union=int((missing|context).sum())))
 pd.DataFrame(support).to_csv(root/'overlapping_support_explanations.tsv',sep='\t',index=False)
 candidate_context=extract[extract.arm.eq('candidate')]
 assert candidate_context.eligible_C_rows.eq(candidate_context.query_CpG_rows).all(), 'Review candidate query-context wording for changed inputs'
 lines=['Classifier feature coverage versus whole-autosome CpG recovery','',
 f'Scope: {n} completed planned recalls ({ncns} Sturgeon, {nblood} MARLIN). Calculations read existing finalized outputs; no raw calling or model inference was performed. This descriptive report is not a publication-selection decision.','',
 'Sample       Whole-autosome confident CpGs       Native classifier probes       Requested parents not emitted']
 for row in d.itertuples():
  lines.append(f'{row.sample:<12} {row.original_confident_autosomal_CpGs:,} -> {row.candidate_confident_autosomal_CpGs:,} ({row.autosomal_CpG_change_percent:+.2f}%)    {row.original_classifier_probes:,} -> {row.candidate_classifier_probes:,} ({row.classifier_probe_change_percent:+.2f}%)    {row.requested_molecules_not_emitted:,}/{row.requested_raw_molecules:,} ({row.not_emitted_percent:.3f}%)')
 lines += ['',
 'These are different endpoints. Whole-autosome recovery counts distinct chr1-22 CpG dyads with at least one primary, MAPQ>=20, baseQ>=20 read observation; both read and reference must contain CpG. Total modification probability is p(5mC)+p(5hmC), bounded at 1; max[p_modified,1-p_modified] must be >=0.8. Implicit canonical MM-dot calls are retained. This is neither the total number of reads nor the number of trained classifier features.','',
 'Sturgeon has 428,643 trained probes; 427,833 have usable positions under the frozen hg38 mapping. It aggregates reference-CpG calls in the locked inclusive [probe_start-25,probe_start+26] window, after adding h probabilities into m. Calls are positive at p>0.7, negative at p<0.3; neutral calls are ignored and tied positive/negative counts yield an unmeasured feature. Its locked command/adapter imposes no explicit MAPQ20/baseQ20 gate. Some probes are non-autosomal. Saved original/candidate feature vectors were reproduced exactly for every audited CNS case.','',
 'Sturgeon gross feature changes and candidate evidence at lost features:','Sample       Lost / gained     No eligible row / only neutral / tied nonneutral']
 for row in d[d.model.eq('Sturgeon')].itertuples():
  r=loss.loc[row.sample];lines.append(f'{row.sample:<12} {int(r.lost_measured):,} / {int(r.gained_measured):,}         {int(r.lost_candidate_no_eligible_rows):,} / {int(r.lost_candidate_only_neutral_rows):,} / {int(r.lost_candidate_nonneutral_tie):,}')
 lines += ['',
 'Read-level support explains part of these losses. The following are descriptive, overlapping counterfactuals using the original saved calls. Missing-parent support means every original nonneutral observation at that lost feature came from a requested parent absent from the candidate BAM. Non-query-CpG support means every original nonneutral observation had no CpG in the read context, although it aligned to a reference CpG. The original all-context model can supply such calls; every eligible candidate extract row has query-CpG context. Such original calls are not assumed erroneous: sequence error, true sequence variation and alignment can change context. The categories are not additive causal explanations.','',
 'Sample       Lost features     Only missing-parent support / only non-query-CpG support / intersection / union']
 for r in support:lines.append(f"{r['sample']:<12} {r['lost_features']:,}               {r['only_missing_parent_support']:,} / {r['only_nonquery_CpG_support']:,} / {r['both']:,} / {r['union']:,}")
 lines += ['',
 'Quality-qualified breadth can move in the opposite direction to the native feature count. Keeping the frozen Sturgeon probability/window rules but excluding saved rows with baseQ<20 gives these probe counts. These are audit counterfactuals; no classifier was rerun with them:']
 for sid in d[d.model.eq('Sturgeon')]['sample']:
  x=extract[extract['sample'].eq(sid)].set_index('arm');old=int(x.loc['original','measured_with_baseQ20_only']);new=int(x.loc['candidate','measured_with_baseQ20_only']);lines.append(f'  {sid}: {old:,} -> {new:,} ({100*(new/old-1):+.2f}%).')
 lines += ['',
 'A gain in quality-qualified evidence can therefore coexist with disappearance of broader native classifier evidence. Higher reported base quality does not establish that new methylation states or diagnoses are more accurate. Missing-parent percentages are not uniform sampling losses: original evidence can be concentrated in the omitted molecules. Aggregate Dorado filter logs do not identify why every requested parent is absent. Original split children were mapped back to their recorded pi parent IDs.','',
 'MARLIN has 357,340 fixed probe features and joins exact annotated coordinates, summing modified/valid counts across the two annotated strands. Observed beta>=0.5 becomes +1, beta<0.5 becomes -1, and missing is 0. Its modkit pileup uses the default 10th-percentile sampled filter restricted to probe intervals. This differs from the fixed 0.8 binary m+h endpoint. Modkit documents --combine-mods as combining modified counts; the Sturgeon command instead first adds h into m probabilities. Actual logged thresholds and exact matched-QC comparisons follow.']
 for sid in d[d.model.eq('MARLIN')]['sample']:
  x=marlin[marlin['sample'].eq(sid)].set_index('arm');q=common[sid];r=loss.loc[sid]
  lines += ['',f"{sid}: threshold {x.loc['original','confidence_threshold']:.7f} -> {x.loc['candidate','confidence_threshold']:.7f}; {int(x.loc['original','threshold_sample_probabilities']):,} -> {int(x.loc['candidate','threshold_sample_probabilities']):,} probabilities sampled. Native features: {int(r.lost_measured):,} lost, {int(r.gained_measured):,} gained.",
   f"At {q['regular_autosomal_reference_CpG_probes']:,} regular autosomal MARLIN CpG dyads, the existing whole-CpG MAPQ20/baseQ20/confidence>=0.8 query-and-reference-CpG policy yields {q['original_common_QC_covered_probes']:,} -> {q['candidate_common_QC_covered_probes']:,} positions ({q['common_QC_probe_change_percent']:+.2f}%), with {q['gained_common_QC_probes']:,} gained and {q['lost_common_QC_probes']:,} lost. The two known nonadjacent pinned annotation pairs are excluded. This is a separate audit endpoint, not a newly inferred MARLIN feature vector."]
 lines += ['',
 'Saved MARLIN pileups contain aggregate counts, not read IDs. Absence of a candidate row cannot distinguish no alignment, no modification call, or filtered-only support. The audited LocalStudya51dbaaebcef1685 original and candidate pileups have no zero-valid rows, so the reason for loss cannot be assigned from those files alone. The audited collapse of 37 identical candidate duplicates in LocalStudya51dbaaebcef1685 retained one identical copy at every coordinate; collapse alone cannot remove presence of a probe.','']
 same=int(d.original_top_class.eq(d.candidate_top_class).sum());up=int((d.candidate_top_score>d.original_top_score).sum());down=int((d.candidate_top_score<d.original_top_score).sum());gain=int(d.autosomal_CpG_change_percent.gt(0).sum())
 lines += [f'Top classes remain unchanged in {same}/{n} cases. Top scores rise in {up} and fall in {down}; neither direction establishes diagnostic improvement. Strict whole-autosome CpG recovery rises in {gain}/{n} cases. Independent diagnostic truth and cell-mixture truth were not evaluated. Multiple processing components differ (HAC versus SUP sequence calls, all-context versus CpG modification models, alignment, and disabled new read splitting), so this is a pipeline comparison, not an isolated modification-model accuracy experiment.','',
 'Reproduce all finalized planned libraries in a NEW report folder:',
 '  Fig4/env/bin/python Fig4/cpg_calling/scripts/run_classifier_coverage_audit.py --require-complete --out Fig4/cpg_calling/classifier_coverage_audit/all_eight',
 'Omit --require-complete to audit the currently completed subset. The wrapper never calls a methylation model or a disease classifier.','',
 'Evidence: audit.json; summary.tsv; loss_decomposition.tsv; sturgeon_extract_counts.tsv; marlin_pileup_counts.tsv; overlapping_support_explanations.tsv; probe_changes.tsv.gz; common_qc/*_common_qc.json.',
 'Official modkit count-combination documentation: https://nanoporetech.github.io/modkit/collapse.html (consulted 2026-11-17). Existing runner logs supply the actual numeric thresholds.']
 path=root/'report.txt';path.write_text('\n'.join(lines)+'\n')
 receipt=dict(status='complete_descriptive_audit',samples=audit['samples'],scientific_inputs_changed=False,no_inference=True,diagnostic_accuracy_validated=False,
  script=stamp(__file__),inputs=[stamp(root/'audit.json')]+[stamp(path) for path in qpaths],outputs=[stamp(path),stamp(root/'overlapping_support_explanations.tsv')],
  external_documentation='https://nanoporetech.github.io/modkit/collapse.html')
 (root/'report.json').write_text(json.dumps(receipt,indent=2)+'\n');print(path)
if __name__=='__main__':main()
