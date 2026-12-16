#!/usr/bin/env python3
"""Build an optional, complete publication-source overlay without promotion.

All eight planned HAC libraries must have validated full SUP5.2 calls, native
projections and disease-classifier outputs. The other eleven libraries retain
their original SUP inputs. No case is selected using a prediction or score.
"""
from __future__ import annotations
import argparse
import ast
import csv
import importlib.util
import itertools
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist,squareform
from sklearn.manifold import TSNE

PAPER=Path(__file__).resolve().parents[3]
FIG4=PAPER/'Fig4';SUPP=PAPER/'Supp3';BASE=FIG4/'cpg_calling'
LABEL='dorado_sup52_cpg_v2'
OUT=BASE/'publication_overlay'/LABEL
PROJECTIONS=BASE/'projections'/LABEL
sys.path.insert(0,str(BASE/'scripts'))
from run_rockfish import file_info,utc_now


def read_tsv(path):
    with Path(path).open(newline='') as handle:return list(csv.DictReader(handle,delimiter='\t'))


def write_tsv(path,rows,fields=None):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if fields is None:fields=list(dict.fromkeys(key for row in rows for key in row))
    temporary=path.with_suffix(path.suffix+'.tmp')
    with temporary.open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=fields,delimiter='\t',lineterminator='\n');writer.writeheader();writer.writerows(rows)
    temporary.replace(path)


def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp');temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temporary.replace(path)


def load(path):return json.loads(Path(path).read_text())


def verify(value,cache=None):
    cache={} if cache is None else cache
    if isinstance(value,dict):
        if 'path' in value and any(key in value for key in ['bytes','sha256','mtime_ns']):
            path=Path(value['path']).resolve();key=(str(path),'sha256' in value)
            if key not in cache:cache[key]=file_info(path,'sha256' in value)
            for field in ['bytes','sha256','mtime_ns']:
                if field in value and cache[key][field]!=value[field]:raise AssertionError(('Changed source',str(path),field))
        for nested in value.values():verify(nested,cache)
    elif isinstance(value,list):
        for nested in value:verify(nested,cache)
    return cache


def snapshot_presentation_source(source,destination):
    """Preserve presentation provenance without making it a numerical input."""
    source=Path(source).resolve();destination=Path(destination)
    if not destination.exists():
        before=source.stat();payload=source.read_bytes();after=source.stat()
        if (before.st_size,before.st_mtime_ns)!=(after.st_size,after.st_mtime_ns) or len(payload)!=before.st_size:
            raise RuntimeError('Presentation source changed while being captured: '+str(source))
        destination.parent.mkdir(parents=True,exist_ok=True)
        temporary=destination.with_suffix(destination.suffix+'.tmp');temporary.write_bytes(payload);temporary.replace(destination)
    return file_info(destination)


def embedding_block():
    """Compile only the original observed-data embedding block, not integration."""
    source=FIG4/'scripts/integrate_cell_type_evidence.py';tree=ast.parse(source.read_text())
    main=next(node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='main')
    begin=next(i for i,node in enumerate(main.body) if isinstance(node,ast.Assign) and any(isinstance(target,ast.Name) and target.id=='samples' for target in node.targets))
    end=next(i for i,node in enumerate(main.body[begin:],begin) if any(isinstance(item,ast.Constant) and isinstance(item.value,str) and item.value.endswith('/joint_embedding_sensitivity.tsv') for item in ast.walk(node)))
    selected=ast.Module(body=main.body[begin:end+1],type_ignores=[])
    code=compile(ast.fix_missing_locations(selected),str(source)+'::observed_embedding_block','exec')
    text=ast.unparse(selected)+'\n'
    if 'fillna' in text or 'nan_to_num' in text:raise AssertionError('Unexpected embedding imputation')
    if '20261117 + seed' not in text or "s['sample'] != 'LocalStudy82fd026e552a04d5'" not in text:raise AssertionError('Embedding selection policy changed')
    return code,text,source


def lineage_mapping():
    source=FIG4/'scripts/summarize_methylome_benchmark.py';tree=ast.parse(source.read_text())
    assignment=next(node for node in tree.body if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='LINEAGES' for t in node.targets))
    return ast.literal_eval(assignment.value),source


def requirements():
    plan_path=BASE/'inputs/full_candidate_plan.json';plan=load(plan_path)
    if plan['caller_label']!=LABEL or len(plan['samples'])!=8 or len(set(plan['samples']))!=8:raise AssertionError('Unexpected full-candidate plan')
    required=[plan_path,BASE/'source_data/full_candidate_validation.json',BASE/'source_data/whole_library_comparison.json',PROJECTIONS/'validation.json']
    for sid in plan['samples']:
        full=BASE/'full'/LABEL/sid
        required += [full/'completed.json',full/'full_cpg_counts/comparison.json',
                     full/'full_cpg_counts/original/counting.json',full/'full_cpg_counts/candidate/counting.json',
                     BASE/'classifiers'/LABEL/sid/'classification.json',PROJECTIONS/'samples'/sid/'completed.json']
    return plan,required,[str(path) for path in required if not path.exists()]


def classifier_vector(sid,classification):
    folder=BASE/'classifiers'/LABEL/sid;comparison=classification['comparison'];model=comparison['model']
    if model=='MARLIN':
        path=folder/'predictions/predictions_ranked.tsv';rows=read_tsv(path)
        scores={row['class']:float(row['score']) for row in rows}
        probes={int(row['covered_probes']) for row in rows}
    elif model=='Sturgeon':
        paths=list((folder/'predictions').glob('*.csv'))
        if len(paths)!=1:raise AssertionError('Unexpected Sturgeon vectors')
        path=paths[0];frame=pd.read_csv(path)
        if len(frame)!=1:raise AssertionError('Expected one Sturgeon score vector')
        row=frame.iloc[0];scores={key:float(row[key]) for key in row.index if key!='number_probes'};probes={int(row.number_probes)}
    else:raise AssertionError('Unknown classifier')
    assert len(probes)==1 and next(iter(probes))==comparison['candidate_covered_probes']
    assert all(np.isfinite(value) and 0<=value<=1 for value in scores.values())
    assert abs(sum(scores.values())-1)<1e-5
    top=max(scores,key=scores.get)
    assert top==comparison['candidate_top_class'] and abs(scores[top]-comparison['candidate_top_score'])<1e-7
    assert str(path.resolve()) in {entry['path'] for entry in classification['outputs']}
    return model,scores,comparison,path


def metadata(sid,caller_rows):
    if sid not in caller_rows:return {}
    row=caller_rows[sid]
    return {key:row[key] for key in ['original_modbam','analysis_modbam','analysis_caller','recall_applied']}


def build():
    plan,required,missing=requirements()
    if missing:raise RuntimeError('Overlay refused: incomplete full-candidate evidence:\n'+'\n'.join(missing))
    full_validation=load(BASE/'source_data/full_candidate_validation.json')
    projection_validation=load(PROJECTIONS/'validation.json')
    assert full_validation['status']=='passed' and set(full_validation['samples'])==set(plan['samples'])
    assert projection_validation['status']=='passed' and projection_validation['all_planned_samples_complete']
    assert set(projection_validation['completed_samples'])==set(plan['samples'])
    whole=load(BASE/'source_data/whole_library_comparison.json')
    assert whole['status']=='complete' and not whole['pending'] and set(whole['completed_samples'])==set(plan['samples'])
    checked=verify(whole);verify(projection_validation,checked)
    static=[FIG4/'source_data/library_inventory.tsv',FIG4/'source_data/figure_composition.tsv',FIG4/'source_data/ont_depth.tsv',FIG4/'provenance/ont_depth.json',
            FIG4/'benchmark/source_data/nanomix_lineages.tsv',FIG4/'integration/source_data/sample_context.tsv',
            FIG4/'modifications/source_data/channel_inventory.tsv',FIG4/'inputs/figure4_cell_palette.tsv',FIG4/'inputs/policy.json',
            SUPP/'inputs/menet_feature_order.txt',SUPP/'inputs/menet_model_manifest.json',SUPP/'inputs/comparison_policy.json',
            SUPP/'source_data/menet_minor_fractions.tsv',SUPP/'source_data/menet_coverage.tsv',
            PAPER/'Fig1/source_data/methylation_status.tsv',PAPER/'Fig1/source_data/methylation_class_scores.tsv',PAPER/'Fig1/source_data/ont_methylome_calls.tsv',
            FIG4/'scripts/common.py',FIG4/'scripts/05_prepare_depths.py',PAPER/'Fig1/scripts/lib/coverage_data.py',PAPER/'Fig1/scripts/lib/paper_data.py',Path(__file__)]
    code,block_text,embedding_source=embedding_block();lineages,mapping_source=lineage_mapping();static += [embedding_source,mapping_source]
    inventory=read_tsv(static[0]);inv_by={row['sample']:row for row in inventory}
    channels={row['sample']:row for row in read_tsv(FIG4/'modifications/source_data/channel_inventory.tsv')}
    recalled=set(plan['samples']);original=set(inv_by)-recalled
    assert len(inventory)==19 and len(inv_by)==19 and len(original)==11
    observed_hac={sid for sid,row in channels.items() if 'basecall_model=dna_r10.4.1_e8.2_400bps_hac@v5.2.0' in row['model_descriptions']}
    assert observed_hac==recalled, 'All and only the original HAC libraries must be recalled'
    assert all('basecall_model=dna_r10.4.1_e8.2_400bps_sup@v5.2.0' in channels[sid]['model_descriptions'] for sid in original)
    assert inv_by['LocalStudy6f449086d666035d']['clinical_diagnosis']=='Acute myeloid leukemia'
    receipts={};vectors={};dynamic=[]
    for sid in plan['samples']:
        full=BASE/'full'/LABEL/sid;called=load(full/'completed.json');projected=load(PROJECTIONS/'samples'/sid/'completed.json')
        classified=load(BASE/'classifiers'/LABEL/sid/'classification.json')
        assert called['status']=='completed_candidate_not_promoted' and called['sample']==sid
        assert projected['status']=='complete_exploratory_native_projections_not_promoted' and projected['sample']==sid
        assert called['molecule_identity_subset_verified'] and not called['originals_modified']
        assert not classified['comparison']['promoted'] and not classified['comparison']['independent_diagnostic_accuracy_established']
        for record in [called,projected,classified,load(full/'full_cpg_counts/original/counting.json'),load(full/'full_cpg_counts/candidate/counting.json')]:verify(record,checked)
        model,scores,comparison,path=classifier_vector(sid,classified)
        assert model==('MARLIN' if inv_by[sid]['domain']=='blood' else 'Sturgeon')
        vectors[sid]=(model,scores,comparison);dynamic.append(path)
        receipts[sid]=(called,projected,classified)
        dynamic += [PROJECTIONS/'samples'/sid/'fractions_comparison.tsv',PROJECTIONS/'samples'/sid/'coverage_comparison.tsv',PROJECTIONS/'samples'/sid/'menet_native.npz']
    for row in inventory:
        if row['sample'] in original:dynamic.append(SUPP/'cache'/row['sample']/'feature_scenarios.npz')
    original_depth_provenance=load(FIG4/'provenance/ont_depth.json');verify(original_depth_provenance,checked)
    dynamic += [Path(row['depth_receipt']) for row in read_tsv(FIG4/'source_data/ont_depth.tsv')]
    sources=[file_info(path) for path in dict.fromkeys(required+static+dynamic)]
    existing=OUT/'manifest.json'
    if existing.exists():
        prior=load(existing)
        if prior['source_inputs']!=sources:raise RuntimeError('Existing overlay inputs differ; preserve it as a separate version')
        verify(prior['source_files']);verify(prior['artifacts'])
        print('Complete isolated overlay is unchanged and verified');return
    OUT.mkdir(parents=True,exist_ok=True)
    presentation_snapshot=snapshot_presentation_source(FIG4/'scripts/06_render.py',OUT/'presentation_sources/Fig4_06_render.py')
    caller_rows={};selected_inventory=[];X=[];coverage=[]
    for sample in inventory:
        sid=sample['sample'];old_bam=Path(sample['bam']);new_bam=BASE/'full'/LABEL/sid/(sid+'.candidate.mod.sorted.bam') if sid in recalled else old_bam
        old_identity=file_info(old_bam);new_identity=file_info(new_bam) if sid in recalled else old_identity
        row=dict(sample=sid,domain=sample['domain'],original_modbam=str(old_bam),analysis_modbam=str(new_bam),
                 original_bam_sha256=old_identity['sha256'],analysis_bam_sha256=new_identity['sha256'],original_bam_bytes=old_identity['bytes'],analysis_bam_bytes=new_identity['bytes'],
                 original_caller_description=channels[sid]['model_descriptions'],analysis_caller=LABEL if sid in recalled else 'original_SUPv5.2_CpGv2',
                 recall_applied=sid in recalled,selection_basis='All eight original HAC libraries, independent of scores or labels',
                 basecall_model='dna_r10.4.1_e8.2_400bps_sup@v5.2.0',modification_model='dna_r10.4.1_e8.2_400bps_sup@v5.2.0_5mCG_5hmCG@v2',
                 original_HAC_modification_version='unknown' if sid in recalled else 'not_applicable',publication_promoted=False)
        caller_rows[sid]=row
        selected=dict(sample);selected.update(metadata(sid,caller_rows));selected.update(bam=str(new_bam),bam_bytes=new_identity['bytes'],bam_mtime_ns=new_identity['mtime_ns'])
        selected['original_bam_bytes']=sample['bam_bytes'];selected['original_bam_mtime_ns']=sample['bam_mtime_ns'];selected_inventory.append(selected)
        if sid in recalled:
            arrays=np.load(PROJECTIONS/'samples'/sid/'menet_native.npz');x=arrays['X_candidate'];coverage += read_tsv(PROJECTIONS/'samples'/sid/'coverage_comparison.tsv')
        else:x=np.load(SUPP/'cache'/sid/'feature_scenarios.npz')['X'][0]
        assert x.shape==(70339,) and np.all((x[np.isfinite(x)]>=0)&(x[np.isfinite(x)]<=1));X.append(x.copy())
        path=OUT/'Supp3/cache'/sid/'feature_scenarios.npz';path.parent.mkdir(parents=True,exist_ok=True);np.savez_compressed(path,X=x.reshape(1,-1))
    roles={'presentation_source':presentation_snapshot}
    def emit(role,relative,rows):
        path=OUT/relative;write_tsv(path,rows);roles[role]=file_info(path)
    emit('library_inventory','Fig4/source_data/library_inventory.tsv',selected_inventory)
    emit('caller_manifest','caller_manifest.tsv',list(caller_rows.values()))
    emit('coverage_comparisons','coverage_comparisons.tsv',coverage)
    feature_order=(SUPP/'inputs/menet_feature_order.txt').read_text().splitlines()
    matrix=OUT/'observed_regional_X.npz';np.savez_compressed(matrix,X=np.stack(X),samples=np.asarray([s['sample'] for s in inventory]),features=np.asarray(feature_order))
    roles['observed_regional_X']=file_info(matrix)
    primary_rows=read_tsv(FIG4/'source_data/figure_composition.tsv');broad=read_tsv(FIG4/'benchmark/source_data/nanomix_lineages.tsv')
    candidate_fractions={};technical={}
    for sid in recalled:
        table=read_tsv(PROJECTIONS/'samples'/sid/'fractions_comparison.tsv')
        for row in table:
            if row['method']=='Nanomix_LLSE' and row['primary_atlas'].lower()=='true':
                candidate_fractions[sid,row['cell_type']]=float(row['candidate_fraction'])
                technical[sid]=row['candidate_technical_minimum_met'].lower()=='true' and row['candidate_identifiable'].lower()=='true'
    for row in primary_rows:
        sid=row['sample'];row.update(metadata(sid,caller_rows))
        if sid in recalled:
            row.update(fraction=candidate_fractions[sid,row['cell_type']],lower95='NA',upper95='NA',status='not_reassessed',
                       display_composition=technical[sid],flags='stability_not_reassessed'+('' if technical[sid] else ';insufficient_or_unidentifiable_data'),
                       stability_assessment='not_reassessed',bootstrap_intervals_reused=False)
        else:row['stability_assessment']='original_unchanged'
    for row in broad:
        sid=row['sample'];row.update(metadata(sid,caller_rows))
        if sid in recalled:
            value=sum(candidate_fractions[sid,cell] for cell in lineages[row['domain']][row['lineage']])
            row.update(fraction=value if technical[sid] else '',lower95='NA',upper95='NA',display=technical[sid],original_status='not_reassessed',
                       original_flags='stability_not_reassessed'+('' if technical[sid] else ';insufficient_or_unidentifiable_data'),bootstrap_intervals_reused=False)
    emit('native_composition','Fig4/source_data/figure_composition.tsv',primary_rows)
    emit('broad_lineages','Fig4/benchmark/source_data/nanomix_lineages.tsv',broad)
    menet=read_tsv(SUPP/'source_data/menet_minor_fractions.tsv');candidate_predictions={}
    for sid in recalled:
        data=np.load(PROJECTIONS/'samples'/sid/'menet_native.npz')
        candidate_predictions[sid]={str(label):(float(data['candidate_mean'][i]),float(data['candidate_folds'][:,i].min()),float(data['candidate_folds'][:,i].max())) for i,label in enumerate(data['labels'])}
    uncertainty=['lower95','upper95','CI_width','confidence_shift','aggregation_shift','missing_feature_stress_shift','bootstrap_replicates']
    for row in menet:
        sid=row['sample'];row.update(metadata(sid,caller_rows))
        if sid in recalled:
            mean,low,high=candidate_predictions[sid][row['minor_cell_type']]
            row.update(fraction=mean,fold_min=low,fold_max=high,stability_assessment='not_reassessed',bootstrap_intervals_reused=False)
            for field in uncertainty:row[field]='NA'
        else:row['stability_assessment']='original_unchanged'
    emit('menet_fractions','Supp3/source_data/menet_minor_fractions.tsv',menet)
    old_coverage={r['sample']:r for r in read_tsv(SUPP/'source_data/menet_coverage.tsv')};current_coverage=[]
    for sid in inv_by:
        row=dict(old_coverage[sid]);row.update(metadata(sid,caller_rows))
        if sid in recalled:
            record=next(r for r in coverage if r['sample']==sid and r['method']=='MEnet' and r['arm']=='candidate')
            for field in ['covered_regions','covered_CpGs','confident_CpG_calls','informative_reads','total_features','observed_feature_fraction']:row[field]=record[field]
            row['mean_CpGs_per_observed_feature']=float(row['covered_CpGs'])/float(row['covered_regions'])
        current_coverage.append(row)
    emit('menet_coverage','Supp3/source_data/menet_coverage.tsv',current_coverage)
    status=read_tsv(PAPER/'Fig1/source_data/methylation_status.tsv');scores=read_tsv(PAPER/'Fig1/source_data/methylation_class_scores.tsv')
    calls=read_tsv(PAPER/'Fig1/source_data/ont_methylome_calls.tsv');context=read_tsv(FIG4/'integration/source_data/sample_context.tsv')
    for row in status:
        sid=row['library_id'].split(':',1)[-1];row.update(metadata(sid,caller_rows))
        if sid in recalled and row['model']==vectors[sid][0]:
            comparison=vectors[sid][2]
            assert row['status']=='completed'
            row.update(covered_probes=comparison['candidate_covered_probes'],top_class=comparison['candidate_top_class'],top_score=comparison['candidate_top_score'])
    for sid,(model,vector,comparison) in vectors.items():
        current={row['class'] for row in scores if row['library_id']=='ONT:'+sid and row['model']==model}
        if current!=set(vector):raise AssertionError('Classifier class vocabulary changed: '+sid)
    for row in scores:
        sid=row['library_id'].split(':',1)[-1];row.update(metadata(sid,caller_rows))
        if sid in recalled and row['model']==vectors[sid][0]:row.update(score=vectors[sid][1][row['class']],covered_probes=vectors[sid][2]['candidate_covered_probes'])
    for row in calls:
        sid=row['sample'];row.update(metadata(sid,caller_rows))
        if sid in recalled:
            model,_,comparison=vectors[sid]
            row.update({model+'_top_class':comparison['candidate_top_class'],model+'_top_score':comparison['candidate_top_score'],model+'_covered_probes':comparison['candidate_covered_probes']})
    for row in context:
        sid=row['sample'];row.update(metadata(sid,caller_rows))
        assert row['clinical_diagnosis']==inv_by[sid]['clinical_diagnosis']
        if sid in recalled:
            model,_,comparison=vectors[sid]
            row.update(top_class=comparison['candidate_top_class'],top_score=comparison['candidate_top_score'],covered_probes=comparison['candidate_covered_probes'],
                       qualitative_annotation='Native candidate projections; repeatability and fine-composition precision not reassessed',
                       interpretation='Clinical diagnosis retained; current classifier scores are context, not validated diagnostic improvement or cell purity')
    emit('fig1_methylation_status','Fig1/source_data/methylation_status.tsv',status)
    emit('fig1_class_scores','Fig1/source_data/methylation_class_scores.tsv',scores)
    emit('fig1_methylome_calls','Fig1/source_data/ont_methylome_calls.tsv',calls)
    emit('sample_context','Fig4/integration/source_data/sample_context.tsv',context)
    # Same depth helper and policy, redirected to the isolated overlay cache.
    spec=importlib.util.spec_from_file_location('common',FIG4/'scripts/common.py');common=importlib.util.module_from_spec(spec);sys.modules['common']=common;spec.loader.exec_module(common)
    common.ROOT=OUT/'Fig4'
    spec=importlib.util.spec_from_file_location('overlay_depth',FIG4/'scripts/05_prepare_depths.py');depth=importlib.util.module_from_spec(spec);spec.loader.exec_module(depth)
    depths={r['sample']:r for r in read_tsv(FIG4/'source_data/ont_depth.tsv')};depth_rows=[]
    for sample in selected_inventory:
        sid=sample['sample']
        if sid in recalled:
            (OUT/'Fig4/cache'/sid).mkdir(parents=True,exist_ok=True);row=depth.measure(sample)
        else:row=dict(depths[sid])
        row.update(metadata(sid,caller_rows));row['original_source_bam']=caller_rows[sid]['original_modbam'];depth_rows.append(row)
    emit('depth','Fig4/source_data/ont_depth.tsv',depth_rows)
    depth_provenance=dict(completed_at=utc_now(),script=file_info(FIG4/'scripts/05_prepare_depths.py'),scanner=file_info(depth.SCANNER),
        orchestration_script=file_info(__file__),policy=depth.scanner.POLICY,
        input_selection='All eight planned recalled HAC libraries plus the eleven unchanged original SUP libraries; every depth uses its analysis_modbam',
        output=roles['depth'],receipts=[file_info(row['depth_receipt']) for row in depth_rows],
        input_inventory=roles['library_inventory'],original_provenance=file_info(FIG4/'provenance/ont_depth.json'),
        display_precision='Three significant digits; units in column header',publication_promoted=False)
    write_json(OUT/'Fig4/provenance/ont_depth.json',depth_provenance)
    roles['depth_provenance']=file_info(OUT/'Fig4/provenance/ont_depth.json')
    # Execute precisely the source block used for original Figure 4A, on observed X.
    embedding_out=OUT/'Fig4/integration';(embedding_out/'source_data').mkdir(parents=True,exist_ok=True)
    namespace=dict(inv=selected_inventory,SUPP=OUT/'Supp3',OUT=embedding_out,inputs=[],np=np,itertools=itertools,
                   TSNE=TSNE,pdist=pdist,squareform=squareform,write_tsv=write_tsv)
    exec(code,namespace)
    expected_points={sid for sid in inv_by if sid!='LocalStudy82fd026e552a04d5'}
    assert {row['sample'] for row in namespace['emb']}==expected_points and len(namespace['runs'])==18*15
    for role,name in [('embedding','joint_embedding.tsv'),('embedding_overlap','joint_embedding_overlap.tsv'),('embedding_sensitivity','joint_embedding_sensitivity.tsv')]:roles[role]=file_info(embedding_out/'source_data'/name)
    (OUT/'embedding_source_block.py').write_text(block_text)
    policy=dict(embedding_source=file_info(embedding_source),executed_block=file_info(OUT/'embedding_source_block.py'),
                input='Observed regional beta values only; NaNs preserved',excluded_samples=['LocalStudy82fd026e552a04d5'],minimum_shared_regions=100,
                perplexities=[3,5,8],random_states=list(range(20261117,20261122)),iterations=2000,metric='sqrt(2*(1-Pearson correlation)) on pairwise observed regions',
                clinical_labels_used_in_distances=False,classifier_scores_used_in_distances=False,imputation=False,
                plotting_policy_source=presentation_snapshot,plotting_policy_original_path=str(FIG4/'scripts/06_render.py'),
                plotting_source_scope='Build-time presentation snapshot only; unused for numerical computation. Actual renderers are independently hashed in figure provenance.',palette_source=file_info(FIG4/'inputs/figure4_cell_palette.tsv'),
                technical_display_rule='Existing Nanomix minimums and identifiability; candidate stability remains not reassessed',
                candidate_intervals='NA; original bootstrap intervals are never assigned to candidate means',publication_promoted=False)
    write_json(OUT/'policies.json',policy);roles['policies']=file_info(OUT/'policies.json')
    for row in primary_rows:
        if row['sample'] in recalled:assert row['lower95']==row['upper95']=='NA'
    for row in menet:
        if row['sample'] in recalled:assert all(row[field]=='NA' for field in uncertainty)
    for sid in inv_by:
        assert abs(sum(float(row['fraction']) for row in primary_rows if row['sample']==sid)-1)<2e-6
        assert abs(sum(float(row['fraction']) for row in menet if row['sample']==sid)-1)<2e-6
    verify(sources)
    artifacts=[file_info(path) for path in sorted(OUT.rglob('*')) if path.is_file() and path.name!='manifest.json']
    manifest=dict(status='complete_candidate_not_promoted',caller_label=LABEL,samples_recalled=plan['samples'],samples_original_SUP=[row['sample'] for row in inventory if row['sample'] in original],
                  source_files=roles,source_inputs=sources,artifacts=artifacts,created_utc=utc_now(),
                  original_source_files_modified=False,publication_promoted=False,selection_by_classifier_score=False,
                  diagnostic_accuracy_validated=False,cell_fraction_accuracy_validated=False,candidate_stability_reassessed=False,
                  notes=['Optional complete source overlay only; adopting it requires a separate publication-selection decision.',
                         'Every planned original HAC library is represented; remaining original SUP libraries are retained unchanged.',
                         'Clinical labels/domains and inapplicable classifier cells are retained.',
                         'All eight candidate confidence intervals and resampling/stability fields are NA/not reassessed.',
                         'A change in coverage or classifier score does not establish better diagnostic or cell-composition accuracy.'])
    write_json(OUT/'manifest.json',manifest)
    print(json.dumps(dict(status=manifest['status'],caller_label=LABEL,samples_recalled=plan['samples'],source_files={key:value['path'] for key,value in roles.items()}),indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-inputs',action='store_true',help='Check completeness without writing an overlay; exit nonzero if incomplete')
    args=parser.parse_args()
    if args.check_inputs:
        plan,required,missing=requirements();embedding_block();lineage_mapping()
        print(json.dumps(dict(complete=not missing,samples_required=plan['samples'],missing=missing,promotion=False),indent=2))
        if missing:raise SystemExit(2)
        return
    build()


if __name__=='__main__':main()
