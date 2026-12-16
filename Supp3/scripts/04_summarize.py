"""Summarize technical robustness and the resolution supported by the comparison."""
import collections
import numpy as np
from support import *

def main():
 samples=read_tsv(ROOT/'inputs/library_inventory.tsv');manifest=load_json(ROOT/'inputs/menet_model_manifest.json')
 labels=manifest['cell_labels'];cats={r['MinorGroup']:r['Tissue'] for r in manifest['categories']}
 majors=list(dict.fromkeys(cats[c] for c in labels))
 blood={'Meg-Ery','Neutrophils','Eosinophils','Myeloid','B-cells','CD4+T-cells','CD8+T-cells','NK-cells'}
 blood_idx=np.array([cats[c] in blood for c in labels]);sex=np.array([r['chrom'] in ('chrX','chrY') for r in read_tsv(ROOT/'inputs/menet_regions.tsv')])
 original={r['sample']:r for r in read_tsv(ROOT/'raw_data/nanomix_baseline/sample_summary.tsv')}
 depths={r['sample']:r for r in read_tsv(ROOT/'raw_data/nanomix_baseline/ont_depth.tsv')}
 null=np.load(ROOT/'source_data/menet_null_predictions.npz')['mean'][0]
 minor=[];major_rows=[];summaries=[];down=[];down_reps=[];agreements=[];choices=[];coarse_rows=[]
 # A deliberately small, shared blood taxonomy avoids equating incompatible
 # brain or myeloid labels between different reference atlases.
 coarse=['B lineage','T lineage','NK cells','Remaining reference contributions']
 target={c:0 if cats[c]=='B-cells' else 1 if cats[c] in ('CD4+T-cells','CD8+T-cells') else 2 if cats[c]=='NK-cells' else 3 for c in labels}
 G=np.array([[float(target[c]==j) for j in range(4)] for c in labels])
 for sample in samples:
  sid=sample['sample'];folder=ROOT/'cache'/sid;z=np.load(folder/'menet_predictions.npz');p=z['mean'];folds=z['folds'];full=p[0];scenarios=read_tsv(folder/'feature_scenarios.tsv')
  assert z['cell_labels'].tolist()==labels and np.allclose(p.sum(axis=1),1,atol=1e-5)
  ix={r['scenario']:i for i,r in enumerate(scenarios) if r['scenario'] not in ('bootstrap','downsample')}
  boot_idx=[i for i,r in enumerate(scenarios) if r['scenario']=='bootstrap'];boot=p[boot_idx]
  lo,hi=np.quantile(boot,[.025,.975],axis=0) if len(boot) else (np.full(len(labels),np.nan),np.full(len(labels),np.nan))
  confidence=np.maximum(abs(p[ix['confidence_70']]-full),abs(p[ix['confidence_90']]-full))
  aggregation=abs(p[ix['count_weighted']]-full);sex_shift=abs(p[ix['sex_chromosomes_masked']]-full)
  missing=np.maximum(abs(z['missing_minus_0p1']-full),abs(z['missing_plus_0p1']-full))
  fold_range=np.ptp(folds[:,0],axis=0)
  for j,c in enumerate(labels):
   minor.append(dict(sample=sid,domain=sample['domain'],minor_cell_type=c,major_cell_type=cats[c],fraction=float(full[j]),
    lower95=float(lo[j]),upper95=float(hi[j]),CI_width=float(hi[j]-lo[j]),fold_min=float(folds[:,0,j].min()),fold_max=float(folds[:,0,j].max()),
    confidence_shift=float(confidence[j]),aggregation_shift=float(aggregation[j]),missing_feature_stress_shift=float(missing[j]),
    bootstrap_replicates=len(boot)))
  for group in majors:
   ids=np.array([cats[c]==group for c in labels]);b=boot[:,ids].sum(axis=1);l,h=np.quantile(b,[.025,.975]) if len(b) else (np.nan,np.nan)
   major_rows.append(dict(sample=sid,domain=sample['domain'],major_cell_type=group,fraction=float(full[ids].sum()),lower95=float(l),upper95=float(h),
    fold_min=float(folds[:,0,ids].sum(axis=1).min()),fold_max=float(folds[:,0,ids].sum(axis=1).max())))
  half=[]
  for fraction in POLICY['downsampling_fractions']:
   ids=[i for i,r in enumerate(scenarios) if r['scenario']=='downsample' and float(r['retained_fraction'])==fraction]
   values=.5*np.abs(p[ids]-full).sum(axis=1) if ids else np.array([0.]) if fraction==1 else np.array([])
   for i,v in zip(ids,values):down_reps.append(dict(sample=sid,domain=sample['domain'],method='MEnet',retained_fraction=fraction,replicate=scenarios[i]['replicate'],total_variation=float(v)))
   down.append(dict(sample=sid,domain=sample['domain'],method='MEnet',retained_fraction=fraction,
    median_total_variation=float(np.median(values)) if len(values) else '',p95_total_variation=float(np.quantile(values,.95)) if len(values) else '',valid_replicates=len(values)))
   if fraction==.5:half=values
  coverage=load_json(folder/'extraction.json')['summary'];base=original[sid]
  stats=dict(sample=sid,domain=sample['domain'],analysis_role=sample['analysis_role'],mean_ONT_depth_x=float(depths[sid]['mean_depth_x']),
   observed_features=coverage['covered_regions'],total_features=coverage['total_features'],observed_feature_fraction=coverage['observed_feature_fraction'],
   informative_reads=coverage['informative_reads'],confident_CpG_calls=coverage['confident_CpG_calls'],
   maximum_CI_width=float(np.max(hi-lo)),maximum_fold_range=float(fold_range.max()),
   half_read_median_TV=float(np.median(half)) if len(half) else 1.,maximum_confidence_shift=float(confidence.max()),
   maximum_aggregation_shift=float(aggregation.max()),maximum_sex_mask_shift=float(sex_shift.max()),
   maximum_missing_feature_stress_shift=float(missing.max()),distance_from_missing_only_input=float(.5*abs(full-null).sum()),
   nonblood_projection_fraction=float(full[~blood_idx].sum()),dominant_minor_type=labels[int(full.argmax())],dominant_minor_fraction=float(full.max()),
   nanomix_status=base['status'],nanomix_maximum_CI_width=base['maximum_CI_width'],nanomix_maximum_reference_shift=base['maximum_reference_shift'],
   nanomix_maximum_parameter_shift=base['maximum_parameter_shift'],nanomix_maximum_NNLS_shift=base['maximum_NNLS_shift'])
  gate=POLICY['main_figure_gate'];failed=[]
  for field,key,mode in [('informative_reads','min_informative_reads','min'),('observed_features','min_covered_regions','min'),
    ('confident_CpG_calls','min_confident_CpG_calls','min'),('observed_feature_fraction','min_observed_feature_fraction','min'),
    ('maximum_CI_width','max_marginal_CI_width','max'),('maximum_fold_range','max_fold_range','max'),
    ('half_read_median_TV','max_half_read_median_TV','max'),('maximum_aggregation_shift','max_aggregation_shift','max')]:
   value=stats[field]
   if not np.isfinite(value) or (value<gate[key] if mode=='min' else value>gate[key]):failed.append(key)
  stats['technical_detail_gate_passed']=not failed;stats['detail_gate_failures']=';'.join(failed)
  stats['reference_domain_flag']=sample['domain']=='blood' and stats['nonblood_projection_fraction']>.2
  stats['fine_CNS_annotation_available']=False
  stats['menet_status']='candidate_for_detail' if not failed else 'limited_coverage' if 'min_observed_feature_fraction' in failed else 'sensitive'
  if sample['domain']=='blood':
   cm=full@G;cb=boot@G;l,h=np.quantile(cb,[.025,.975],axis=0)
   baseline=load_json(FIG4/'cache'/sid/'fits.json')['models']['blood6']
   bc=load_json(FIG4/'inputs/atlas_manifest.json')['blood6']['cell_types'];bf=np.array(baseline['fractions'])
   BG=np.array([[float((0 if c=='B-cell' else 1 if c=='T-cell' else 2 if c=='NK-cell' else 3)==j) for j in range(4)] for c in bc])
   nb=np.load(FIG4/'cache'/sid/'bootstrap.npz');assert nb['cell_types'].tolist()==bc
   nboot=nb['fractions']@BG;nl,nh=np.quantile(nboot,[.025,.975],axis=0);nf=bf@BG
   stats['shared_lineage_TV']=float(.5*abs(cm-nf).sum());stats['menet_shared_max_CI_width']=float((h-l).max());stats['nanomix_shared_max_CI_width']=float((nh-nl).max())
   for j,c in enumerate(coarse):
    agreements.append(dict(sample=sid,cell_group=c,menet_fraction=float(cm[j]),nanomix_fraction=float(nf[j]),absolute_difference=float(abs(cm[j]-nf[j])),menet_lower95=float(l[j]),menet_upper95=float(h[j]),nanomix_lower95=float(nl[j]),nanomix_upper95=float(nh[j])))
   detail=not failed and not stats['reference_domain_flag']
   reason='Passes predeclared coverage and technical stability criteria; exploratory detailed blood projection' if detail else 'MEnet detail not supported by predeclared technical criteria' if failed else 'Substantial projection onto nonblood reference tissues'
  else:
   stats['shared_lineage_TV']='';stats['menet_shared_max_CI_width']='';stats['nanomix_shared_max_CI_width']='';detail=False
   reason='Published MEnet has one Nerve class; original brain reference resolves seven cell types'
  stats['menet_detail_display_eligible']=detail;summaries.append(stats)
  choices.append(dict(sample=sid,domain=sample['domain'],primary_cohort_model='Not displayed' if base['status']=='not_interpretable' else 'Nanomix blood6' if sample['domain']=='blood' else 'Nanomix brain7',
   granular_MEnet_panel_eligible=detail,reason=reason,nanomix_status=base['status'],menet_status=stats['menet_status'],
   interpretation='Technical stability conditional on normal references; no independent cell-composition ground truth'))
 write_tsv(ROOT/'source_data/menet_minor_fractions.tsv',minor);write_tsv(ROOT/'source_data/menet_major_fractions.tsv',major_rows)
 write_tsv(ROOT/'source_data/method_assessment.tsv',summaries);write_tsv(ROOT/'source_data/menet_downsampling.tsv',down)
 write_tsv(ROOT/'source_data/menet_downsampling_replicates.tsv',down_reps);write_tsv(ROOT/'source_data/shared_blood_lineages.tsv',agreements)
 write_tsv(ROOT/'source_data/recommended_resolution.tsv',choices)
 write_json(ROOT/'provenance/assessment.json',dict(completed_at=now(),script=stamp(__file__),policy=POLICY,
  samples=len(samples),menet_detail_eligible=[r['sample'] for r in summaries if r['menet_detail_display_eligible']],
  comparison='Blood B/T/NK/remainder alignment only. CNS labels differ; no false one-to-one alignment.',
  biological_accuracy='Not evaluated: no independent ground truth.',outputs=[stamp(ROOT/'source_data'/n) for n in ['menet_minor_fractions.tsv','menet_major_fractions.tsv','method_assessment.tsv','recommended_resolution.tsv','shared_blood_lineages.tsv']]))
 for r in summaries:print(r['sample'],'observed',round(100*r['observed_feature_fraction'],1),'CI',round(r['maximum_CI_width'],3),
  'fold',round(r['maximum_fold_range'],3),'half-TV',round(r['half_read_median_TV'],3),'nonblood',round(r['nonblood_projection_fraction'],3),
  'DETAIL',r['menet_detail_display_eligible'],r['detail_gate_failures'],flush=True)
if __name__=='__main__':main()
