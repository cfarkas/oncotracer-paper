"""Integrate native cell projections, class-level repeatability and disease context.

All harmonized quantities retain their method/reference identity. Different
atlases are not averaged into a fabricated consensus percentage. Disease scores
and clinical diagnoses are context, never cell fractions or training targets.
"""
import collections,itertools,re
import numpy as np
from scipy.spatial.distance import pdist,squareform
from scipy.stats import spearmanr
from sklearn.manifold import TSNE
from benchmark_common import *
OUT=ROOT/'integration';SUPP=PAPER/'Supp3'
GROUPS={
 'CD4 T':['CD4','CD4T','T_CD4+','CD4T-cells_EPIC','CD4Tnv','CD4Tmem','aCD4Tnv','aCD4Tmem','Treg','aTreg','c1-b8','c15-b0','c15-b1','naive Treg','activated Treg','naive Tconv','memory Tconv'],
 'CD8 T':['CD8','CD8T','T_CD8+','CD8T-cells_EPIC','CD8Tnv','CD8Tmem','aCD8Tnv','aCD8Tmem','c1-b12','c15-b2','c15-b3','naive CTL','memory CTL','exausted CTL'],
 'Regulatory T':['Treg','aTreg','naive Treg','activated Treg'],
 'Naive B':['Bnv','aBnv','c7-b1','naive B-cells'],
 'Memory B':['Bmem','aBmem','c7-b4'],
 'Monocytes':['Mono','Mon','Monocytes_EPIC','Monocytes','aMono','monocyte','Mono_1','Mono_2','c0-b10'],
 'Granulocytes':['Neu','Neut','Neutro','Eos','Eosino','Baso','Gran','Granulocyte','granulocyte','aNeu','aEos','aBaso','Neutrophils_EPIC','Neutrophils','Eosinophils'],
 'Dendritic cells':['Dendritic','Dendritic-cells'],
 'Macrophages':['Macro','Macrophage'],
 'Megakaryocyte / erythroid':['MK','Megakaryocyte_background','Erythroid','nRBC','erythrocyte_progenitor','Erythrocyte_progenitors','Meg-Ery'],
 'NK':['NK','NK-cell','NK-cells','NK-cells_EPIC','aNK','c27-b3','c27-b5'],
 'Progenitor reference':['Progenitor_background','HSC','MPP','CLP','CMP','GMP','MEP','MLP0','MLP1','MLP2','MLP3']}
# Treg is intentionally present in both the CD4 aggregate and its own facet.
# These facets are not stacked, and therefore do not imply disjoint partitions.

def main():
 for sub in ['source_data','provenance','inputs']: (OUT/sub).mkdir(parents=True,exist_ok=True)
 policy=dict(description=__doc__,groups=GROUPS,minimum_presence=.01,minimum_valid_bootstraps=95,maximum_half_read_class_shift=.10,maximum_confidence_class_shift=.10,maximum_precise_interval_width=.30,MEnet_minimum_observed_fraction=.50,MEnet_minimum_distance_from_missing_prior=.05,MEnet_maximum_fold_range_for_precision=.20,posthoc_exploratory_heuristic=True,changes_existing_validated_fraction_gates=False)
 write_json(OUT/'inputs/policy.json',policy)
 inputs=[ROOT/'benchmark/source_data/all_fractions.tsv',ROOT/'refinement/source_data/refinement_fractions.tsv',ROOT/'hmm/source_data/fractions.tsv',ROOT/'additional_methods/source_data/fractions.tsv',ROOT/'additional_methods/source_data/R_fractions.tsv']
 native=[]
 for path in inputs:
  for r in read_tsv(path):
   if r['fraction']=='':continue
   # HMM baseline duplicates are useful for its paired comparison, not a second
   # entry in the integrated method/reference evidence table.
   if path==inputs[2] and r['method']!='Molecule_HMM' and r['atlas']!='expanded_zhou_cns38':continue
   native.append(dict(sample=r['sample'],atlas=r['atlas'],method=r['method'],cell_type=r['cell_type'],fraction=float(r['fraction']),source=str(path.relative_to(PAPER))))
 for r in read_tsv(SUPP/'source_data/menet_minor_fractions.tsv'):native.append(dict(sample=r['sample'],atlas='MEnet_published39',method='MEnet',cell_type=r['minor_cell_type'],fraction=float(r['fraction']),source='Supp3/source_data/menet_minor_fractions.tsv'))
 for path in sorted((ROOT/'refinement/cache/fits').glob('*/hierarchical14/*.npz')):
  z=np.load(path);method=path.stem;sid=path.parents[1].name
  for label,value in zip(z['labels'],z['fractions'][0]):
   if np.isfinite(value):native.append(dict(sample=sid,atlas='hierarchical14',method=method,cell_type=str(label),fraction=float(value),source=str(path.relative_to(PAPER))))
 # Distinct native keys must never receive double voting weight.
 unique={}
 for r in native:
  k=tuple(r[x] for x in ['sample','atlas','method','cell_type'])
  if k in unique and abs(unique[k]['fraction']-r['fraction'])>1e-7:raise ValueError('Conflicting duplicate '+str(k))
  unique[k]=r
 native=list(unique.values());write_tsv(OUT/'source_data/native_fractions.tsv',native)
 methodstatus={(r['sample'],r['atlas'],r['method']):r for r in read_tsv(BENCH/'source_data/method_reference_assessment.tsv')}
 menetstatus={r['sample']:r for r in read_tsv(SUPP/'source_data/method_assessment.tsv')};null={r['cell_type']:float(r['fraction']) for r in read_tsv(SUPP/'source_data/menet_null_predictions.tsv')};mapped=[]
 for key,rs in itertools.groupby(sorted(native,key=lambda r:tuple(r[x] for x in ['sample','atlas','method'])),key=lambda r:tuple(r[x] for x in ['sample','atlas','method'])):
  sid,atlas,method=key;rs=list(rs);by={r['cell_type']:r['fraction'] for r in rs};W=None;labels=None;boot=None;half=None;confidence=None;folds=None;reason='No resampling available for this native fit'
  bp=BENCH/'cache'/sid/atlas/'predictions.npz';rp=ROOT/'refinement/cache/fits'/sid/atlas/(method+'.npz');hp=ROOT/'hmm/cache'/sid/atlas/'Molecule_HMM.npz'
  if method=='MEnet':
   z=np.load(SUPP/'cache'/sid/'menet_predictions.npz');labels=z['cell_labels'].tolist();W=z['mean'];folds=z['folds'][:,0,:];sc=read_tsv(SUPP/'cache'/sid/'feature_scenarios.tsv');kind=[r.get('scenario',r.get('kind','')) for r in sc]
   # Feature scenario schema is inspected below using its actual scenario label.
   full=np.array([by[c] for c in labels]);boot=W[[i for i,k in enumerate(kind) if k=='read_bootstrap' or k=='bootstrap']];half=W[[i for i,r in enumerate(sc) if r.get('scenario')=='downsample' and float(r.get('retained_fraction',0))==.5]]
   if not len(boot):boot=W[5:205]
   confidence=W[1:3];reason='Six native model folds and whole-read resampling'
  elif method=='Molecule_HMM' and hp.exists():
   z=np.load(hp);labels=z['labels'].tolist();W=z['fractions'];boot=W[1:101];half=W[101:];reason='Whole-read resampling; no confidence-threshold sensitivity run for HMM'
  elif rp.exists():
   z=np.load(rp);labels=z['labels'].tolist();W=z['fractions'];boot=W[1:101];half=W[101:];reason='Whole-read resampling; reference-background sensitivity is separate'
  elif bp.exists() and key in methodstatus:
   st=methodstatus[key]
   if st['full_fit_completed']!='True' or st['native_uniform_full_output']=='True':continue
   z=np.load(bp);labels=z['cell_types'].tolist();mi=z['methods'].tolist().index(method);W=z['fractions'][mi].copy()
   for warning in read_tsv(bp.parent/'R_predictions.tsv'):
    if warning['method']==method and re.search(r'(failed to converge|did not converge|non.?convergen)',warning.get('warnings',''),re.I):W[int(warning['scenario_index'])]=np.nan
   sc=read_tsv(bp.parent/'scenarios.tsv');boot=W[[i for i,r in enumerate(sc) if r['scenario']=='read_bootstrap']];half=W[[i for i,r in enumerate(sc) if r['scenario']=='half_reads']];confidence=W[1:3];reason='Whole-read resampling and confidence-threshold sensitivity'
  for group,aliases in GROUPS.items():
   present=[c for c in aliases if c in by]
   if not present:continue # unavailable is not zero
   frac=sum(by[c] for c in present);low=high=halfshift=confshift=foldmin=foldmax=None;nb=0;repeat=False;precision=False;prior=None
   if labels is not None:
    ix=[labels.index(c) for c in present]
    if boot is not None and len(boot):
     vals=boot[:,ix].sum(axis=1);vals=vals[np.isfinite(vals)];nb=len(vals)
     if nb:low,high=map(float,np.quantile(vals,[.025,.975]))
    if half is not None and len(half):
     vals=half[:,ix].sum(axis=1);vals=vals[np.isfinite(vals)]
     if len(vals)>=19:halfshift=float(np.median(abs(vals-frac)))
    if confidence is not None and np.isfinite(confidence[:,ix]).all():confshift=float(np.max(abs(confidence[:,ix].sum(axis=1)-frac)))
    if folds is not None:
     ff=folds[:,ix].sum(axis=1);foldmin=float(min(ff));foldmax=float(max(ff));prior=sum(null[c] for c in present)
     repeat=nb>=95 and low>.01 and foldmin>.01 and float(menetstatus[sid]['observed_feature_fraction'])>=.5 and frac-prior>=.05 and confshift is not None and confshift<=.10
    else:repeat=nb>=95 and low>.01 and halfshift is not None and halfshift<=.10 and (confshift is None or confshift<=.10)
    precision=repeat and high-low<=.30 and (folds is None or foldmax-foldmin<=.20)
   mapped.append(dict(sample=sid,atlas=atlas,method=method,cell_group=group,represented_labels=';'.join(present),fraction=frac,lower95=low,upper95=high,valid_bootstraps=nb,half_read_class_shift=halfshift,confidence_class_shift=confshift,fold_min=foldmin,fold_max=foldmax,missing_prior_fraction=prior,repeatable_signal_within_model=bool(repeat),conditional_precision_gate=bool(precision),validated_cell_fraction=False,scope=reason))
 write_tsv(OUT/'source_data/cell_group_evidence.tsv',mapped)
 context=[];inv=read_tsv(ROOT/'source_data/library_inventory.tsv');calls={r['sample']:r for r in read_tsv(PAPER/'Fig1/source_data/ont_methylome_calls.tsv')}
 for s in inv:
  sid=s['sample'];r=calls[sid];model='MARLIN' if s['domain']=='blood' else 'Sturgeon';signal='No additional reproducible named-cell signal established';conflict='';interpret='Classifier output is context, not a cell percentage or pathology confirmation'
  qual=[]
  for group in GROUPS:
   available=[v for v in mapped if v['sample']==sid and v['cell_group']==group and v['repeatable_signal_within_model']]
   if any(v['method']=='MEnet' for v in available) and any(v['method']!='MEnet' for v in available):qual.append(group)
  if qual:signal='Repeated normal-reference signals: '+', '.join(qual)+'; percentages remain model/reference dependent'
  if sid=='LocalLocal2a9e7f04d339fba9':conflict='AMKL-mixed is a classifier result only'
  elif sid=='LocalStudy6f449086d666035d':
   if s['clinical_diagnosis']!='Acute myeloid leukemia':raise ValueError('LocalStudy6f449086d666035d must use the user-confirmed clinical AML diagnosis')
   interpret='Clinical AML confirmed by user 2026-11-17; concordant MARLIN HOXA/B group 4. Class score is not cell purity'
  display_override=''
  context.append(dict(sample=sid,domain=s['domain'],specimen=s['specimen_compartment'],clinical_diagnosis=s['clinical_diagnosis'],classifier=model,top_class=r[model+'_top_class'],top_score=r[model+'_top_score'],covered_probes=r[model+'_covered_probes'],qualitative_annotation=signal,discordance_or_missing_context=conflict,interpretation=interpret,figure_group_override=display_override,figure_annotation_basis='User-confirmed AML diagnosis, 2026-11-17' if sid=='LocalStudy6f449086d666035d' else 'User-confirmed AML diagnosis, 2026-12-11' if sid=='LocalLocal2a9e7f04d339fba9' else 'Recorded clinical metadata'))
 write_tsv(OUT/'source_data/sample_context.tsv',context)
 # Joint, fixed-layout t-SNE: one point per observed bulk library, no zero filling.
 samples=[s for s in inv if s['sample']!='LocalStudy82fd026e552a04d5'];X=[]
 for s in samples:
  path=SUPP/'cache'/s['sample']/'feature_scenarios.npz';inputs.append(path);X.append(np.load(path)['X'][0].astype(float))
 X=np.stack(X);n=len(X);D=np.zeros((n,n));pairs=[]
 for i,j in itertools.combinations(range(n),2):
  g=np.isfinite(X[i])&np.isfinite(X[j]);count=int(g.sum())
  if count<100:raise ValueError('Insufficient shared observed methylation regions')
  corr=float(np.corrcoef(X[i,g],X[j,g])[0,1]);D[i,j]=D[j,i]=np.sqrt(max(0,2*(1-corr)));pairs.append(dict(sample1=samples[i]['sample'],sample2=samples[j]['sample'],shared_regions=count,correlation_distance=D[i,j]))
 runs=[];ys=None;nearest=np.argsort(D,axis=1)[:,1:3]
 for perplexity in [3,5,8]:
  for seed in range(5):
   Y=TSNE(n_components=2,perplexity=perplexity,metric='precomputed',init='random',random_state=20261117+seed,learning_rate='auto',max_iter=2000,method='exact').fit_transform(D.copy());neighbor=np.argsort(squareform(pdist(Y)),axis=1)[:,1:3];recall=float(np.mean([len(set(a)&set(b))/2 for a,b in zip(nearest,neighbor)]))
   for s,xy in zip(samples,Y):runs.append(dict(sample=s['sample'],perplexity=perplexity,seed=seed,x=float(xy[0]),y=float(xy[1]),neighbor_recall=recall))
   if perplexity==5 and seed==0:ys=Y
 emb=[dict(sample=s['sample'],domain=s['domain'],specimen=s['specimen_compartment'],x=float(ys[i,0]),y=float(ys[i,1]),observed_regions=int(np.isfinite(X[i]).sum()),mean_observed_beta=float(np.nanmean(X[i]))) for i,s in enumerate(samples)]
 write_tsv(OUT/'source_data/joint_embedding.tsv',emb);write_tsv(OUT/'source_data/joint_embedding_overlap.tsv',pairs);write_tsv(OUT/'source_data/joint_embedding_sensitivity.tsv',runs)
 inputs += [PAPER/'Fig1/source_data/ont_methylome_calls.tsv',ROOT/'source_data/library_inventory.tsv',SUPP/'source_data/menet_minor_fractions.tsv',SUPP/'source_data/menet_null_predictions.tsv',SUPP/'source_data/method_assessment.tsv']
 write_json(OUT/'provenance/integration.json',dict(completed_at=now(),script=stamp(__file__),policy=stamp(OUT/'inputs/policy.json'),inputs=[stamp(p) for p in inputs],outputs=[stamp(p) for p in sorted((OUT/'source_data').glob('*.tsv'))],clinical_labels_used_for_training=False,embedding_imputation=False,qualitative_signals_are_exploratory=True,related_methods_not_independent_votes=True))
 print('Integrated',len(native),'native projections;',len(mapped),'cell-group assessments;',len(emb),'bulk-library embedding points',flush=True)
if __name__=='__main__':main()
