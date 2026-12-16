#!/usr/bin/env python3
"""Validate the all-cohort single figure, exclusions, exact pairing and both ONT model results."""
import argparse,collections,json,re,math,hashlib,datetime as dt
from pathlib import Path
import numpy as np
from paper_data import PAPER,DATA,PROV,read_table,write_json,sha,HG38,root_for,profile_from_bed,paper_cohort
from coverage_data import depth_label,identity,POLICY
from model_scope import sturgeon_eligible,marlin_eligible,model_eligible,cns_context,blood_specimen
from study_rows import build_rows
from methylation_sources import sources
METHYLATION_SOURCES,CALLSET=sources()
STEM='Figure_1'
EXPECTED_EXCLUDED={'ONT:LocalStudy7aa439cf9df0489c','ONT:LocalStudy2c3490f3a7fed0bf','ONT:LocalStudy6f449086d666035d_20260904_a14f7cfe_barcode24'}
PPTX_CNS={'ONT:'+s for s in ['LocalStudy83a15a5ff7b6633c','LocalStudy64b2f616913a1491','LocalStudyedcb7f25ddedac4a','LocalStudy2c3490f3a7fed0bf','LocalStudya2d6a6a8276176f8','LocalStudy82fd026e552a04d5','LocalStudy20879c1ee3b8323a']}

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--require-final',action='store_true');p.add_argument('--native-proof',type=Path);p.add_argument('--source-paper',type=Path,default=PAPER);args=p.parse_args();checks=[]
 evidence_paper=args.source_paper.resolve()
 def check(name,ok):
  checks.append({'check':name,'passed':bool(ok)})
  if not ok:raise ValueError(name)
 try:
  meta=read_table(DATA/'library_metadata.tsv');raw=read_table(DATA/'cna_summary.tsv');rows=read_table(DATA/'figure_row_metadata.tsv');display=read_table(DATA/'figure_display_rows.tsv')
  ids=[r['library_id'] for r in meta];rids=[r['library_id'] for r in rows]
  additions=paper_cohort.completed(PAPER);added={'ONT:'+s for s in additions};n_added=len(added)
  blood_added=sum(r['domain']=='blood' for r in additions.values());cns_added=n_added-blood_added
  control_n=4+sum(r['status']=='normal' for r in additions.values())
  check('All registered study libraries included exactly once',added<=set(ids) and len(ids)==len(set(ids))==56+n_added)
  check('All requested collections included',collections.Counter(r['collection'] for r in meta)=={'FFPE':26,'Illumina_fresh':11,'ONT':19+n_added})
  check('All three exact exclusions applied',set(ids).isdisjoint(EXPECTED_EXCLUDED) and {r['library_id'] for r in read_table(DATA/'excluded_libraries.tsv')}==EXPECTED_EXCLUDED)
  check('Six retained emailed PPTX CNS libraries are included',PPTX_CNS-EXPECTED_EXCLUDED<=set(ids))
  check('No collection silently out of scope',not read_table(DATA/'out_of_scope_libraries.tsv'))
  check('Display rows are reproducible from exact recorded links',rows==build_rows(meta))
  check('One display row for each unpaired library or exact paired assay',len(rows)==49+n_added and collections.Counter(r['figure_panel'] for r in rows)=={'A':26,'B':23+n_added})
  represented=[k for r in rows for k in r['represented_libraries'].split(';')]
  check('Every included library represented once',len(represented)==len(set(represented))==len(ids) and set(represented)==set(ids))
  check('Seven exact cross-platform pairs consolidated',sum(r['selected_library_id']!=r['library_id'] for r in rows)==7)
  check('All registered ONT controls retained',sum(r['collection']=='ONT' and r['analysis_role']=='control' for r in rows)==control_n)
  check('Independent FFPE pathology retained',all(r['diagnosis_source']=='FFPE pathology database' and r['clinical_diagnosis'] for r in rows if r['figure_panel']=='A'))
  forbidden={'name','rut','patient_name','birth_date','date_of_birth','email','phone','address'}
  check('Coded metadata only',not forbidden.intersection(meta[0]))
  check('Pairing never asserts simultaneous sequencing',all(r['sequencing_simultaneity']=='Not established from recorded library links' for r in rows))
  z=np.load(DATA/'genome_profiles.npz',allow_pickle=False);pidx={k:i for i,k in enumerate(z['library_id'])}
  check('Primary CNA matrix row identity',z['library_id'].tolist()==ids==[r['library_id'] for r in raw])
  events=read_table(DATA/'accepted_cna_events.tsv');counts=collections.Counter(r['library_id'] for r in events);rawmap={r['library_id']:r for r in raw}
  for i,r in enumerate(raw):
   if r['assessment']=='assessable':check('Primary accepted count '+r['library_id'],int(r['accepted_events'])==counts[r['library_id']])
   else:check('Unassessable primary CNA remains missing '+r['library_id'],r['accepted_events']=='' and np.isnan(z['log2'][i]).all() and counts[r['library_id']]==0)
  LocalStudy5488394b6d36bd8c=[r for r in events if r['library_id']=='ONT:LocalStudy6f449086d666035d']
  check('Other LocalStudy6f449086d666035d library retains chr21 gain only',len(LocalStudy5488394b6d36bd8c)==1 and LocalStudy5488394b6d36bd8c[0]['chrom'].removeprefix('chr')=='21' and LocalStudy5488394b6d36bd8c[0]['state']=='gain')
  broad=read_table(DATA/'ont_broad_summary.tsv');bz=np.load(DATA/'ont_broad_profiles.npz',allow_pickle=False);bidx={k:i for i,k in enumerate(bz['library_id'])};bm={r['library_id']:r for r in broad}
  check('Broad screen covers the included ONT libraries',set(bidx)=={r['library_id'] for r in meta if r['collection']=='ONT'})
  selected=read_table(DATA/'selected_cna_summary.tsv');sz=np.load(DATA/'selected_cna_profiles.npz',allow_pickle=False);dz=np.load(DATA/'figure_display_profiles.npz',allow_pickle=False)
  check('Displayed CNA matrix identity',rids==[r['library_id'] for r in selected]==sz['library_id'].tolist()==dz['library_id'].tolist()==[r['library_id'] for r in display] and np.allclose(sz['log2'],dz['log2'],equal_nan=True))
  fallback={r['library_id']:r for r in read_table(evidence_paper/'analyses/Fig1/ichorcna_fallback/summary.tsv')}
  if args.native_proof:
   proof=json.loads(args.native_proof.read_text())
   check('Native OncoTracer full-vector and probe parity',proof['status']=='passed' and proof['methylation_libraries']==19 and proof['complete_class_vectors'] and proof['unique_probe_beds'] and proof['maximum_class_score_difference']<=1e-7)
   rescue=args.native_proof.parent/'cna_rescue_candidate/08_ichorcna_fallback'
   native_summary=json.loads((rescue/'summary.json').read_text())
   fallback={'ONT:'+r['sample']:dict(r,assessment='assessable',role='native_fallback',receipt=str(rescue/r['sample']/'receipt.json')) for r in native_summary['samples'] if r['status']=='assessable_coarse_relative_profile'}
  windows=read_table(DATA/'genome_windows.tsv');offsets={}
  for i,w in enumerate(windows):
   for k in ['window','start_0based','end_0based']:w[k]=int(w[k])
   offsets.setdefault(w['chrom'],i)
  coverage={r['library_id']:r for r in read_table(DATA/'selected_coverage.tsv')};scanner_sha=sha(PAPER/'scripts/lib/coverage_data.py')
  for i,(r,d) in enumerate(zip(rows,display)):
   key=r['selected_library_id'];a=rawmap[key];valid=a['assessment']=='assessable';tech='ONT' if key.startswith('ONT:') else 'Illumina'
   check('CNA and coverage source '+r['library_id'],d['selected_library_id']==key==sz['source_library_id'][i]==d['coverage_source_library_id'] and d['sequencing_technology']==tech)
   f=fallback.get(key,{})
   rescued=not valid and f.get('assessment')=='assessable' and f.get('role') in {'CNS_fallback','native_fallback'}
   check('Primary eligibility and selected-method assessment preserved for '+r['library_id'],d['primary_cna_assessment']==a['assessment'] and int(d['red_not_assessable_flag'])==int(not(valid or rescued)) and (d['final_cna_assessment']=='assessable')==bool(valid or rescued))
   if valid:expected=z['log2'][pidx[key]];source='refined_50kb'
   elif rescued:
    receipt_path=Path(f['receipt']);receipt=json.loads(receipt_path.read_text())
    if args.native_proof:
     result=receipt['result']
     check('Native fallback minimum reads and two-resolution QC '+key,result['usable_reads']>=5000 and result['profile_QC']['passed'] and result['second_resolution_QC']['passed'])
     for name,digest in receipt['outputs'].items():check('Native fallback evidence checksum '+key+' '+name,sha(receipt_path.parent/name)==digest)
    else:
     native=json.loads(Path(receipt['input_status']['path']).read_text())
     check('Fallback retains minimum reads and two-resolution QC '+key,native['usable_reads']>=5000 and receipt['profile_QC']['passed'] and receipt['second_resolution_QC']['passed'] and not receipt['independent_clinical_validation'])
     for item in receipt['inputs']+receipt['outputs']+[receipt['input_status'],receipt['script']]:check('Fallback evidence checksum '+key+' '+Path(item['path']).name,sha(item['path'])==item['sha256'])
    expected=profile_from_bed(f['profile_bed'],windows,offsets);source='ichorcna_500kb'
   elif tech=='ONT' and bm[key]['status']=='experimental_screen_available':expected=bz['log2'][bidx[key]];source='exploratory_chromosome_arm'
   else:expected=np.full(sz['log2'].shape[1],np.nan);source='unavailable'
   check('Correct measured CNA profile '+r['library_id'],d['profile_source']==source and np.allclose(dz['log2'][i],expected,equal_nan=True))
   c=coverage[r['library_id']];receipt=json.loads(Path(c['depth_receipt']).read_text())
   check('Coverage receipt describes selected BAM '+r['library_id'],c['selected_library_id']==key==receipt['library_id'] and identity(c['bam'])==receipt['bam_identity'])
   check('Unchanged coverage scanner and depth policy '+r['library_id'],receipt['helper_sha256']==scanner_sha and receipt['policy']==POLICY and int(c['autosomal_reference_bp'])==receipt['autosomal_reference_bp']==sum(HG38))
   payload={k:receipt[k] for k in ['bam_identity','policy','helper_sha256','pysam_version']}
   check('Coverage cache fingerprint '+r['library_id'],hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()==receipt['fingerprint'])
   bases=sum(v['aligned_bases'] for v in receipt['chromosomes']);value=bases/sum(HG38)
   check('Measured aligned-base depth '+r['library_id'],bases==int(c['aligned_bases'])==receipt['aligned_bases'] and math.isclose(value,float(c['mean_depth_x']),rel_tol=1e-12,abs_tol=1e-15) and float(d['mean_depth_x'])==float(c['mean_depth_x']))
   check('Correct fold label '+r['library_id'],d['coverage_label']==c['coverage_label']==depth_label(value))
  check('Illumina and ONT CNA/depth sources match the registered cohort',collections.Counter(r['sequencing_technology'] for r in display)=={'Illumina':37,'ONT':12+n_added})
  selected_events=collections.Counter(r['library_id'] for r in read_table(DATA/'selected_cna_events.tsv'))
  for r in display:
   check('Accepted CNA call count or NA '+r['library_id'],(r['cna_call_count']==r['cna_call_label']==str(selected_events[r['library_id']]) if r['final_cna_assessment']=='assessable' else r['cna_call_count']=='' and r['cna_call_label']=='NA'))
  ineligible={r['library_id'] for r in display if r['primary_cna_assessment']!='assessable'}
  check('Historical and newly measured primary-ineligible rows recorded',len(ineligible-added)==5 and all(rawmap[r['selected_library_id']]['assessment']!='assessable' for r in display if r['library_id'] in ineligible))
  expected_rescues={'ONT:LocalStudy20879c1ee3b8323a','ONT:LocalStudya51dbaaebcef1685'} if args.native_proof else {'ONT:LocalStudy20879c1ee3b8323a'}
  expected_rescues.update(key for key in added & ineligible if fallback.get(key,{}).get('assessment')=='assessable' and fallback[key]['role'] in {'CNS_fallback','native_fallback'})
  check('Only verified selected libraries use a coarse profile',{r['library_id'] for r in display if r['profile_source']=='ichorcna_500kb'}==expected_rescues)
  check('All remaining selected-method CNA-ineligible rows flagged',sum(int(r['red_not_assessable_flag']) for r in display)==len(ineligible)-len(expected_rescues))
  check('Retained LocalStudy82fd026e552a04d5 remains a CNA failure',any(r['library_id']=='ONT:LocalStudy82fd026e552a04d5' and r['cna_call_label']=='NA' for r in display))
  exclusion_evidence=read_table(DATA/'study_exclusion_evidence.tsv')
  check('Exclusion evidence matches decisions',{r['library_id'] for r in exclusion_evidence}==EXPECTED_EXCLUDED)
  decision_screen=json.loads((evidence_paper/'oncotracer_outputs/ONT_Fresh/results'/'06_workflow_summary/experimental_broad_cna/screen.json').read_text())
  decision_reads={r['sample']:float(r['total_usable_reads']) for r in decision_screen['samples']}
  check('Documented minimum usable reads',decision_screen['policy']['minimum_total_reads']==5000)
  for r in exclusion_evidence:
   if r['library_id']=='ONT:LocalStudy7aa439cf9df0489c':continue
   v=json.loads(Path(r['depth_receipt']).read_text())
   check('Very-low-coverage exclusion evidence '+r['library_id'],v['library_id']==r['library_id'] and float(r['mean_depth_x'])==v['mean_depth_x']<.001 and float(r['cna_usable_reads'])==decision_reads[r['library_id'].partition(':')[2]]<5000)
  methyl=read_table(DATA/'figure_methylome_rows.tsv');ont={r['library_id']:r for r in meta if r['collection']=='ONT'}
  check('Both model slots for every included ONT library',len(methyl)==2*len(ont) and {(r['library_id'],r['model']) for r in methyl}=={(k,m) for k in ont for m in ['MARLIN','Sturgeon']})
  check('Sturgeon eligibility matches all included CNS ONT libraries',sum(sturgeon_eligible(r) for r in meta)==7+cns_added)
  check('MARLIN eligibility matches the registered blood and marrow cohort',sum(marlin_eligible(r) for r in meta)==12+blood_added)
  inputs={r['library_id']:r['modbam'] for r in read_table(evidence_paper/'analyses/Fig1/methylation/input_inventory.tsv')}
  selected_status={(r['library_id'],r['model']):r for r in read_table(METHYLATION_SOURCES['fig1_methylation_status'])}
  for sid in additions:
   rec=json.loads((paper_cohort.folder(PAPER)/'basecalls'/sid/'completed.json').read_text())
   inputs['ONT:'+sid]=rec['outputs'][0]['path']
  for r in methyl:
   key=r['library_id'];model=r['model']
   expected_methyl=selected_status[key,model]
   check('Plotted classifier equals selected source '+key+' '+model,all(r[k]==expected_methyl[k] for k in ['status','top_class','top_score','covered_probes']))
   check('Original ONT methylome input '+key+' '+model,r['input_technology']=='ONT' and r['original_modbam'] and Path(r['original_modbam']).resolve()==Path(inputs[key]).resolve())
   if r['status']=='completed':check('Finite model score '+key+' '+model,int(r['covered_probes'])>=0 and math.isfinite(float(r['top_score'])) and 0<=float(r['top_score'])<=1 and bool(r['top_class']))
   else:check('Unfinished or inapplicable scores not imputed '+key+' '+model,r['top_score']==r['top_class']==r['covered_probes']=='')
   if not model_eligible(ont[key],model):check('Inapplicable model has no class or score '+key+' '+model,r['status']=='not_applicable' and r['top_class']==r['top_score']==r['covered_probes']=='' and r['display_class_label']==r['display_score_label']=='-')
  plan=json.loads((evidence_paper/'analyses/Fig1/methylation/run_plan.json').read_text())
  for job in plan['commands']:
   if job['model']=='Sturgeon':check('CpG-only Sturgeon provenance '+job['library_id'],job['fingerprint'].get('preprocessing_policy')=='hg38_reference_CpG_only_modkit_h_plus_m_v1' and bool(job['fingerprint'].get('reference_fasta_identity')))
  ffpe_comparison=read_table(DATA/'ffpe_ichorcna_comparison.tsv')
  check('Three FFPE zero-call samples audited with native ichorCNA',len(ffpe_comparison)==3 and {r['sample'] for r in ffpe_comparison}=={'LocalLocal74b4dfe7f9a2428b','LocalLocal246e24cd8654f996','LocalLocal07eb0677405a5e13'})
  check('FFPE primary rejection follows original size filter',all(r['accepted_events']=='0' and int(r['candidates_failing_min_size'])==int(r['merged_candidates']) and float(r['maximum_candidate_mb'])<1 for r in ffpe_comparison))
  ffpe_proof=json.loads((PROV/'ffpe_ichorcna_comparison.json').read_text())
  for item in ffpe_proof['native_receipts']+[ffpe_proof['primary_policy'],ffpe_proof['primary_rejections'],ffpe_proof['comparison_policy'],ffpe_proof['comparison_summary'],ffpe_proof['output'],ffpe_proof['script']]:check('FFPE method-comparison evidence '+Path(item['path']).name,sha(item['path'])==item['sha256'])
  marlin_proof=json.loads((PROV/'marlin_cpg_correction.json').read_text())
  check('Native MARLIN aggregation helper is current',marlin_proof['helper']['sha256']==sha(PAPER/'scripts/lib/runners/marlin_probe_aggregation.py'))
  check('All 12 MARLIN libraries have native aggregation parity',len(marlin_proof['native_parity'])==12 and all(sha(x['path'])==x['sha256'] and json.loads(Path(x['path']).read_text())['status']=='passed' for x in marlin_proof['native_parity']))
  for job in plan['commands']:
   if job['model']=='MARLIN':check('Unique-probe MARLIN provenance '+job['library_id'],job['fingerprint'].get('preprocessing_policy')=='MARLIN_native_exact_coordinate_join_strand_count_aggregation_v1' and job['fingerprint']['runner_sha256']==sha(PAPER/'scripts/lib/runners/run_ont_marlin_leukemia.sh'))
  replay=read_table(DATA/'ont_score_recalculation.tsv')
  check('Each included ONT library has one result for its eligible classifier',len(replay)==len(ont) and {r['library_id'] for r in replay}==set(ont) and sum(r['model']=='MARLIN' for r in replay)==12+blood_added and sum(r['model']=='Sturgeon' for r in replay)==7+cns_added)
  sturgeon_replay=json.loads((PROV/'sturgeon_score_recalculation.json').read_text())
  check('All seven native Sturgeon score recalculations verified',len(sturgeon_replay['receipts'])==7 and all(sha(x['path'])==x['sha256'] for x in sturgeon_replay['receipts']))
  cpg=json.loads((PROV/'sturgeon_cpg_full_parity.json').read_text())
  check('Full CpG conversion parity and helper identity',cpg['status']=='passed' and cpg['covered_probes']==58423 and sha(PAPER/'scripts/lib/sturgeon_stream.py')==cpg['strict_helper_sha256'])
  check('Excluded LocalStudy2c3490f3a7fed0bf has no model or display row',all(r['library_id']!='ONT:LocalStudy2c3490f3a7fed0bf' for r in methyl+display))
  classes=read_table(METHYLATION_SOURCES['fig1_class_scores'])
  check('No forbidden results in full class-score exports',all(model_eligible(ont[r['library_id']],r['model']) for r in classes))
  for r in read_table(METHYLATION_SOURCES['fig1_methylome_calls']):
   for model in ['MARLIN','Sturgeon']:
    if not model_eligible(ont[r['library_id']],model):check('No forbidden result in wide table '+r['library_id']+' '+model,r[model+'_status']=='not_applicable' and r[model+'_top_class']==r[model+'_top_score']=='')
  for ext in ['pdf','svg','png']:check('Single figure artifact '+ext,(PAPER/'Fig1'/f'{STEM}.{ext}').stat().st_size>0)
  active=[p.name for p in (PAPER/'Fig1').iterdir() if p.is_file() and p.suffix in ['.pdf','.svg','.png'] and p.stem.lower().replace('_','').startswith('figure1')]
  primary_names={STEM+'.'+ext for ext in ['pdf','svg','png']}
  check('Exactly one Figure 1 in its three export formats',set(active)==primary_names)
  check('No standalone panel copies',not list((PAPER/'Fig1/panels').glob('*')))
  svg=(PAPER/'Fig1/Figure_1.svg').read_text();caption=(PAPER/'Fig1/legends/Figure_1_caption.txt').read_text()
  check('English figure labels',not re.search(r'\b(muestras|cromosoma|ganancia|pérdida|pacientes|figura)\b',svg,re.I))
  check('Both classifiers and FFPE pathology explicitly shown',all(s in svg for s in ['MARLIN closest class','Sturgeon closest class','ONT methylome','Pathology','FFPE · CNA patterns','CNA calls']))
  check('Coverage units explicit','Mean depth (×)' in svg and 'Reads / 50 kb' not in svg)
  check('No PCA in plotted figure',not re.search(r'\b(PCA|PC1|PC2)\b',svg))
  check('No active PCA source outputs',not list(DATA.glob('*pca*')) and not list(PROV.glob('*pca*')))
  check('PCA removed from analysis pipeline','integrated_pca' not in (PAPER/'scripts/06_analyze_methylation.sh').read_text() and 'np.linalg.svd' not in (PAPER/'scripts/lib/analyze_models.py').read_text())
  for r in display:check('Rendered coverage '+r['library_id'],r['coverage_label'].replace('<','&lt;') in svg)
  check('Low coverage exclusions explained in legend',all(k in caption for k in ['LocalStudy2c3490f3a7fed0bf','LocalStudy82fd026e552a04d5','barcode24','5,000','0.000493']))
  check('Only remaining excluded library labels absent from figure',all(k not in svg for k in ['LocalStudy2c3490f3a7fed0bf','barcode24','LocalStudy7aa439cf9df0489c']))
  check('LocalStudy82fd026e552a04d5 remains rendered','LocalStudy82fd026e552a04d5' in svg)
  check('Coarse fallback label retained without footnote marker','500 kb' in svg and '500 kb*' not in svg)
  check('Footnote symbols removed from plotted figure',not any(mark in svg for mark in ['†','‡','§']))
  check('Clinical correction and remaining discrepancy documented','LocalStudy20879c1ee3b8323a discrepancy' in caption and 'LocalStudy6f449086d666035d has clinical AML' in caption and 'unresolved' in caption)
  fig=json.loads((PROV/'figure.json').read_text())
  check('Figure records the explicitly selected methylation callset',fig['methylation_callset']==CALLSET)
  if CALLSET['selected']:
   check('Calling update is described without claiming diagnostic accuracy','Methylation calling update' in caption and 'do not demonstrate improved diagnostic accuracy' in caption)
  check('One figure with three panels, no title, no footnotes, no PCA',fig['panels']==['A','B','C'] and not fig['overall_title_present'] and not fig['footnotes_present'] and not fig['PCA_included'])
  from ffpe_cna_map import encode_events,jaccard_distance
  mapping=read_table(DATA/'ffpe_cna_map.tsv');unembedded=read_table(DATA/'ffpe_cna_map_unembedded.tsv');mp=json.loads((PROV/'ffpe_cna_map.json').read_text())
  ffpe_ids={r['library_id'] for r in meta if r['collection']=='FFPE'};mapped_ids=[r['library_id'] for r in mapping];unmapped_ids={r['library_id'] for r in unembedded}
  check('All 26 FFPE libraries accounted for in CNA map',len(mapped_ids)==len(set(mapped_ids))==23 and len(unembedded)==3 and set(mapped_ids).isdisjoint(unmapped_ids) and set(mapped_ids)|unmapped_ids==ffpe_ids)
  check('No-event FFPE libraries have no invented embedding',unmapped_ids=={'FFPE:LocalLocal74b4dfe7f9a2428b','FFPE:LocalLocal246e24cd8654f996','FFPE:LocalLocal07eb0677405a5e13'} and all(r['accepted_events']=='0' for r in unembedded))
  check('CNA map uses independent labels and no imputation/PCA',not mp['labels_used_to_fit'] and not mp['imputation'] and not mp['PCA_used'] and not mp['validated_classifier'])
  check('Primary map parameters fixed without disease-based selection',mp['primary_parameters']['random_state']==2026 and mp['primary_parameters']['perplexity']==5 and mp['primary_parameters']['init']=='random')
  distance=np.load(DATA/'ffpe_cna_distance.npz',allow_pickle=False);D=distance['distance']
  check('CNA distance matrix identity and symmetry',distance['library_id'].tolist()==mapped_ids and D.shape==(23,23) and np.allclose(D,D.T) and np.allclose(np.diag(D),0) and np.isfinite(D).all() and (D>=0).all() and (D<=1).all())
  ev=read_table(DATA/'selected_cna_events.tsv');enc={k:encode_events([e for e in ev if e['library_id']==k]) for k in mapped_ids}
  expected_D=np.array([[jaccard_distance(enc[a],enc[b]) for b in mapped_ids] for a in mapped_ids])
  check('Embedding distances reproduce actual accepted CNA intervals',np.allclose(D,expected_D))
  clinical={r['library_id']:r for r in meta}
  check('Pathology labels independent and unchanged',all(r['pathology_family']==clinical[r['library_id']]['pathology_family'] and r['clinical_diagnosis']==clinical[r['library_id']]['clinical_diagnosis'] for r in mapping))
  check('Only finite genuine library coordinates',all(math.isfinite(float(r[c])) for r in mapping for c in ['tSNE1','tSNE2']))
  check('Nine predeclared sensitivity runs retained',len(read_table(DATA/'ffpe_cna_map_sensitivity_metrics.tsv'))==9)
  import xml.etree.ElementTree as ET
  svg_tree=ET.fromstring(svg)
  svg_nodes={node.get('id'):node for node in svg_tree.iter() if node.get('id')}
  text_styles=[node.get('style','').lower() for node in svg_tree.iter() if node.tag.rsplit('}',1)[-1]=='text']
  check('Previously grey writing is black',all(not any(color in style for color in ['#777d82','#9a9e9f','#617078']) for style in text_styles))
  from figure_style import PATHOLOGY_COLORS
  small=PATHOLOGY_COLORS['Follicular / small B-cell lymphoma'].lower();large=PATHOLOGY_COLORS['Large B-cell lymphoma'].lower()
  check('Distinct small and large B-cell pathology colors',small=='#53821b' and large=='#198a98' and small in svg.lower() and large in svg.lower())
  def artist_text(key):return ''.join(svg_nodes[key].itertext()).strip()
  def artist_id(prefix,key):return prefix+'-'+key.replace(':','-').replace('_','-')
  for r in methyl:
   if r['status']=='not_applicable':
    for part in ['class','score']:check('Rendered inapplicable dash '+r['library_id']+' '+r['model']+' '+part,artist_text(artist_id('model-'+part+'-'+r['model'],r['library_id']))=='-')
  for r in display:
   key=r['library_id']
   check('CNA count or NA matches the displayed assessment '+key,artist_text(artist_id('cna-count',key))==r['cna_call_label'])
   check('Only positive CNA counts have bars '+key,(artist_id('cna-bar',key) in svg_nodes)==(selected_events[key]>0))
  check('Missing CNA assessments have no placeholders',not any(k.startswith('cna-unavailable-') for k in svg_nodes))
  for name in ['figure','coverage','selected_profiles','study_rows','ffpe_cna_map']:
   v=json.loads((PROV/(name+'.json')).read_text());check(name+' current script checksum',sha(v['script']['path'])==v['script']['sha256'])
   for item in v['inputs']:check(name+' source checksum '+Path(item['path']).name,sha(item['path'])==item['sha256'])
  if args.require_final:
   from benchmark_step import completed
   check('Final raw-read benchmark verified',completed() is not None)
   check('Figure sourced from benchmark',json.loads((PROV/'profiles.json').read_text())['source_mode']=='benchmark' and fig['final'])
  write_json(PROV/'validation.json',{'status':'passed','final_benchmark_required':args.require_final,'checks':checks,'figure_scope':fig['figure_scope'],'note':'Integrity checks do not establish clinical validity or completion of pending model/VCF jobs or the final benchmark.'})
  write_json(PAPER/'analyses/Fig1/work-status.json',{'updated_utc':dt.datetime.now(dt.timezone.utc).isoformat(),
   'figure':str(PAPER/'Fig1/Figure_1.pdf'),'figure_status':'final_validated' if args.require_final else 'current_results_validated',
   'single_figure':True,'included_libraries':len(ids),'display_rows':len(rows),'cohort_counts':fig['cohort_library_counts'],'panel_rows':fig['panel_rows'],
   'ONT_controls_included':control_n,'cna_sources':fig['cna_technology_counts'],'methylome_inputs':'ONT only','both_model_columns':True,
   'MARLIN_scope':f'{12+blood_added} non-CNS ONT libraries','Sturgeon_scope':f'{7+cns_added} CNS ONT libraries','PCA_included':False,'FFPE_CNA_map_libraries':23,'FFPE_unembedded_no_calls':3,'validation_checks':len(checks),'validation_status':'passed',
   'model_status_counts_in_figure':fig['model_status_counts'],'excluded_from_study':sorted(EXPECTED_EXCLUDED),
   'script_entrypoint':str(evidence_paper/'Fig1/make_figure1.sh'),'script_order':'native OncoTracer, full-vector/probe parity, rendering and validation' if args.native_proof else '00 through 07',
   'figure_refresher_unit':None if args.native_proof else 'oncotracer-paper-figure1-refresh-20261109.service',
   'pending':(['Unfinished eligible methylation predictions'] if any(k not in {'completed','not_assessable_no_CpGs'} and n for k,n in fig['model_status_counts'].items()) else [])+['FFPE VCF merge','Verified stable 3.0 release','Final raw-read benchmark']})
  print('PASS:',len(checks),f'checks across {len(ids)} libraries and {len(rows)} display rows.',flush=True)
 except Exception as exc:
  write_json(PROV/'validation.json',{'status':'failed','checks':checks,'error':str(exc)});raise
if __name__=='__main__':main()
