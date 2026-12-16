#!/usr/bin/env python3
"""Validate an optional publication overlay without selecting it for publication."""
from __future__ import annotations
import argparse
import importlib.util
import json
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd

SOURCE=Path(__file__).with_name('10_build_publication_overlay.py')
spec=importlib.util.spec_from_file_location('publication_overlay_builder',SOURCE)
builder=importlib.util.module_from_spec(spec);spec.loader.exec_module(builder)


def frame(path,strings=False):
    return pd.read_csv(path,sep='\t',keep_default_na=False,dtype=str if strings else None)


def write_validation_stable(path,value):
    """Preserve a completed proof on repeats; only completion time is metadata."""
    path=Path(path);value=dict(value)
    # These are sets of successful checks, not an execution-order narrative.
    for key in ['checks','results']:
        if isinstance(value.get(key),list):value[key]=sorted(value[key])
    def substantive(record):
        record={key:item for key,item in record.items() if key!='completed_at'}
        for key in ['checks','results']:
            if isinstance(record.get(key),list):record[key]=sorted(record[key])
        return record
    if path.exists() and substantive(json.loads(path.read_text()))==substantive(value):return False
    value.setdefault('completed_at',builder.utc_now())
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temporary.replace(path)
    return True


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-replay',action='store_true',help='Replay original embedding in a temporary directory; no candidate overlay is built')
    args=parser.parse_args();checks=[]
    def check(label,value):
        if not bool(value):raise AssertionError(label)
        checks.append(label)
    def identical(label,old,new):
        pd.testing.assert_frame_equal(old.reset_index(drop=True),new.reset_index(drop=True),check_exact=True,check_dtype=False)
        checks.append(label)
    if args.source_replay:
        code,_,source=builder.embedding_block()
        with tempfile.TemporaryDirectory(prefix='fig4_overlay_replay_') as tmp:
            namespace=dict(inv=builder.read_tsv(builder.FIG4/'source_data/library_inventory.tsv'),SUPP=builder.SUPP,OUT=Path(tmp),inputs=[],np=np,
                itertools=builder.itertools,TSNE=builder.TSNE,pdist=builder.pdist,squareform=builder.squareform,write_tsv=builder.write_tsv)
            exec(code,namespace)
            for name in ['joint_embedding.tsv','joint_embedding_overlap.tsv','joint_embedding_sensitivity.tsv']:
                identical('Exact original replay '+name,frame(builder.FIG4/'integration/source_data'/name),frame(Path(tmp)/'source_data'/name))
        report=dict(status='passed',mode='source_replay',script=builder.file_info(__file__),builder=builder.file_info(SOURCE),source=builder.file_info(source),checks=checks,no_candidate_overlay_built=True)
        write_validation_stable(builder.BASE/'publication_overlay_checks/source_replay.json',report)
        print(json.dumps(report,indent=2));return
    manifest_path=builder.OUT/'manifest.json'
    if not manifest_path.exists():raise RuntimeError('No complete overlay manifest exists; finish all eight prerequisites and build it first')
    manifest=builder.load(manifest_path);identities=builder.verify(manifest)
    check('Complete candidate remains unpromoted',manifest['status']=='complete_candidate_not_promoted' and not manifest['publication_promoted'])
    plan=builder.load(builder.BASE/'inputs/full_candidate_plan.json');recalled=set(plan['samples'])
    check('All eight planned libraries included',len(recalled)==8 and set(manifest['samples_recalled'])==recalled)
    roles=manifest['source_files']
    mandatory={'library_inventory','broad_lineages','native_composition','menet_fractions','embedding','embedding_overlap','embedding_sensitivity','sample_context',
               'fig1_methylation_status','fig1_class_scores','fig1_methylome_calls','depth','depth_provenance','caller_manifest','observed_regional_X','menet_coverage'}
    check('Complete publication interface',mandatory<=set(roles))
    read=lambda role:frame(roles[role]['path'])
    inventory=read('library_inventory');old_inventory=frame(builder.FIG4/'source_data/library_inventory.tsv')
    check('Nineteen unique libraries',len(inventory)==19 and inventory['sample'].nunique()==19 and set(inventory['sample'])==set(old_inventory['sample']))
    original=set(inventory['sample'])-recalled
    check('Eleven original SUP libraries retained',len(original)==11 and original==set(manifest['samples_original_SUP']))
    for field in ['library_id','sample','domain','analysis_role','specimen_compartment','clinical_diagnosis','domain_note']:
        identical('Clinical metadata preserved '+field,old_inventory[[field]],inventory[[field]])
    check('AML diagnosis remains AML',inventory.set_index('sample').loc['LocalStudy6f449086d666035d','clinical_diagnosis']=='Acute myeloid leukemia')
    callers=read('caller_manifest').set_index('sample')
    for sid in inventory['sample']:
        row=callers.loc[sid]
        check(sid+' explicit original and analysis source',row.original_modbam==old_inventory.set_index('sample').loc[sid,'bam'] and row.analysis_modbam==inventory.set_index('sample').loc[sid,'bam'])
        check(sid+' correct source selection',bool(row.recall_applied)==(sid in recalled) and (row.original_modbam==row.analysis_modbam)==(sid in original))
    for role,path,id_col in [('native_composition',builder.FIG4/'source_data/figure_composition.tsv','sample'),
        ('broad_lineages',builder.FIG4/'benchmark/source_data/nanomix_lineages.tsv','sample'),
        ('menet_fractions',builder.SUPP/'source_data/menet_minor_fractions.tsv','sample'),
        ('menet_coverage',builder.SUPP/'source_data/menet_coverage.tsv','sample'),
        ('sample_context',builder.FIG4/'integration/source_data/sample_context.tsv','sample'),
        ('fig1_methylation_status',builder.PAPER/'Fig1/source_data/methylation_status.tsv','library_id'),
        ('fig1_class_scores',builder.PAPER/'Fig1/source_data/methylation_class_scores.tsv','library_id'),
        ('fig1_methylome_calls',builder.PAPER/'Fig1/source_data/ont_methylome_calls.tsv','sample')]:
        # Compare preserved rows as exact serialized text. Candidate NA fields
        # make mixed columns strings, while the original all-numeric column
        # would otherwise be parsed to floats at different precision.
        old=frame(path,strings=True);new=frame(roles[role]['path'],strings=True)
        identify=lambda df:df[id_col].str.removeprefix('ONT:').isin(original)
        identical('Unchanged original SUP '+role,old.loc[identify(old)],new.loc[identify(new),old.columns])
    native=read('native_composition');minor=read('menet_fractions');coverage=read('menet_coverage').set_index('sample');broad=read('broad_lineages')
    mapping,_=builder.lineage_mapping()
    with np.load(roles['observed_regional_X']['path']) as data:
        samples=data['samples'].tolist();X=data['X'].copy();features=data['features'].tolist()
    check('Observed feature matrix shape and identity',X.shape==(19,70339) and samples==inventory['sample'].tolist() and features==(builder.SUPP/'inputs/menet_feature_order.txt').read_text().splitlines())
    for i,sid in enumerate(samples):
        expected=np.load(builder.PROJECTIONS/'samples'/sid/'menet_native.npz')['X_candidate'] if sid in recalled else np.load(builder.SUPP/'cache'/sid/'feature_scenarios.npz')['X'][0]
        check(sid+' measured X is exact; missingness preserved',np.array_equal(X[i],expected,equal_nan=True))
        check(sid+' MEnet feature count',np.isfinite(X[i]).sum()==int(coverage.loc[sid,'covered_regions']))
        for name,table in [('native',native),('MEnet',minor)]:
            selected=table[table['sample']==sid]
            check(sid+' '+name+' normalized fractions',abs(selected.fraction.astype(float).sum()-1)<2e-6)
        if sid not in recalled:continue
        for name,table in [('native',native),('MEnet',minor),('broad',broad)]:
            selected=table[table['sample']==sid]
            check(sid+' '+name+' no reused intervals',selected.lower95.eq('NA').all() and selected.upper95.eq('NA').all())
        projected=frame(builder.PROJECTIONS/'samples'/sid/'fractions_comparison.tsv')
        nm=projected[projected.method.eq('Nanomix_LLSE')&projected.primary_atlas.astype(str).str.lower().eq('true')].set_index('cell_type')
        actual=native[native['sample']==sid].set_index('cell_type')
        check(sid+' exact candidate Nanomix means',set(nm.index)==set(actual.index) and np.allclose(nm.loc[actual.index].candidate_fraction.astype(float),actual.fraction.astype(float),rtol=0,atol=1e-14))
        for row in broad[broad['sample']==sid].to_dict('records'):
            if str(row['display']).lower()!='true':continue
            value=sum(float(actual.loc[cell,'fraction']) for cell in mapping[row['domain']][row['lineage']])
            check(sid+' broad sum '+row['lineage'],abs(float(row['fraction'])-value)<1e-14)
        with np.load(builder.PROJECTIONS/'samples'/sid/'menet_native.npz') as prediction:
            named=minor[minor['sample']==sid].set_index('minor_cell_type').loc[prediction['labels'].tolist()]
            check(sid+' exact candidate MEnet means',np.allclose(named.fraction.astype(float),prediction['candidate_mean'],rtol=0,atol=1e-14))
            check(sid+' exact candidate MEnet fold range',np.allclose(named.fold_min.astype(float),prediction['candidate_folds'].min(axis=0),rtol=0,atol=1e-14) and np.allclose(named.fold_max.astype(float),prediction['candidate_folds'].max(axis=0),rtol=0,atol=1e-14))
        check(sid+' candidate stability not reassessed',named.stability_assessment.eq('not_reassessed').all())
        check(sid+' no candidate resampling values',all(named[field].eq('NA').all() for field in ['CI_width','confidence_shift','aggregation_shift','missing_feature_stress_shift','bootstrap_replicates']))
    original_status=frame(builder.PAPER/'Fig1/source_data/methylation_status.tsv');status=read('fig1_methylation_status');scores=read('fig1_class_scores');calls=read('fig1_methylome_calls').set_index('sample');context=read('sample_context').set_index('sample')
    inactive=original_status.status.eq('not_applicable')
    identical('All inapplicable classifier cells preserved',original_status.loc[inactive],status.loc[inactive,original_status.columns])
    for sid in sorted(recalled):
        c=builder.load(builder.BASE/'classifiers'/builder.LABEL/sid/'classification.json');model,vector,comparison,_=builder.classifier_vector(sid,c)
        selected=scores[scores.library_id.eq('ONT:'+sid)&scores.model.eq(model)].set_index('class')
        check(sid+' full classifier vector',set(selected.index)==set(vector) and all(abs(float(selected.loc[label,'score'])-score)<1e-14 for label,score in vector.items()))
        check(sid+' current classifier context',context.loc[sid,'top_class']==comparison['candidate_top_class'] and abs(float(context.loc[sid,'top_score'])-comparison['candidate_top_score'])<1e-14)
        check(sid+' current Fig1 classifier row',calls.loc[sid,model+'_top_class']==comparison['candidate_top_class'] and abs(float(calls.loc[sid,model+'_top_score'])-comparison['candidate_top_score'])<1e-14)
    points=read('embedding');pairs=read('embedding_overlap');sensitivity=read('embedding_sensitivity');indices={s:i for i,s in enumerate(samples)}
    check('Original embedding inclusion policy',len(points)==18 and set(points['sample'])==set(samples)-{'LocalStudy82fd026e552a04d5'})
    check('Fifteen sensitivity layouts',len(sensitivity)==270 and set(zip(sensitivity.perplexity,sensitivity.seed))=={(p,s) for p in [3,5,8] for s in range(5)})
    check('All observed pair intersections',len(pairs)==153)
    for row in pairs.to_dict('records'):
        a=X[indices[row['sample1']]];b=X[indices[row['sample2']]];g=np.isfinite(a)&np.isfinite(b)
        d=np.sqrt(max(0,2*(1-np.corrcoef(a[g],b[g])[0,1])))
        check(row['sample1']+' / '+row['sample2']+' measured distance',g.sum()==int(row['shared_regions']) and g.sum()>=100 and abs(d-float(row['correlation_distance']))<1e-12)
    depth=read('depth');depth_provenance=builder.load(roles['depth_provenance']['path'])
    check('Nineteen current depth receipts',len(depth)==19 and len(depth_provenance['receipts'])==19)
    for row in depth.to_dict('records'):
        receipt=builder.load(row['depth_receipt']);sid=row['sample']
        check(sid+' depth uses the analysis BAM',receipt['bam_identity']['path']==str(Path(callers.loc[sid,'analysis_modbam']).resolve()))
        check(sid+' depth conservation',int(row['aligned_bases'])==receipt['aligned_bases'] and int(row['autosomal_reference_bp'])==receipt['autosomal_reference_bp'] and abs(float(row['mean_depth_x'])-receipt['mean_depth_x'])<1e-14)
    report=dict(status='passed',script=builder.file_info(__file__),manifest=builder.file_info(manifest_path),checks=len(checks),results=checks,verified_file_identities=len(identities),samples_recalled=plan['samples'],publication_selected=False,accuracy_validation=False)
    write_validation_stable(builder.BASE/'publication_overlay_checks/validation.json',report)
    print('PASS:',len(checks),'overlay checks; no publication selection performed')


if __name__=='__main__':main()
