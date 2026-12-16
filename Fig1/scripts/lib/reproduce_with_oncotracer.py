#!/usr/bin/env python3
"""Reproduce Figure 1 using native OncoTracer CpG processing and CNA rescue.

The current primary CNA outputs are read-only while the Illumina variant cohort
finishes. Native models are rerun from original ONT modBAMs, never copied scores.
The existing Figure 1 data provide the independently audited parity target.
"""
import argparse, concurrent.futures, csv, fcntl, functools, gzip, json, os, shutil, subprocess, sys
from pathlib import Path
import numpy as np
import pandas as pd
from paper_data import PAPER, read_table, table, write_json, stamp, sha
from frozen_oncotracer import frozen_runtime

ROOT=PAPER/'analyses/Fig1/oncotracer_native_20261110'
PROVENANCE=PAPER/'run_settings/oncotracer-native-cpg-ichor-4b8a1d3/native-provenance.json'
METHYLATION='methylation_candidate'
CONFIG='config_candidate'
CNA='cna_rescue_candidate'

@functools.lru_cache(None)
def digest(path):return sha(path)

def configs(output):
    source, _ = frozen_runtime(PROVENANCE)
    from importlib.machinery import SourceFileLoader
    # Keep native config serialization identical to the actual OncoTracer CLI.
    sys.path.insert(0,str(source))
    from oncotracer_cli.runtime import render_flat_yaml
    folder=output/CONFIG;folder.mkdir(parents=True,exist_ok=True)
    assets=PAPER.parent/'tools/MARLIN/MARLIN_realtime/files'
    probes=output/'resources/marlin_v1.probes_hg38.bed';probes.parent.mkdir(parents=True,exist_ok=True)
    expected=gzip.open(assets/'marlin_v1.probes_hg38.bed.gz','rb').read()
    if not probes.exists():probes.write_bytes(expected)
    if probes.read_bytes()!=expected:raise ValueError('Uncompressed native MARLIN probes changed')
    plan=json.loads((PAPER/'analyses/Fig1/methylation/run_plan.json').read_text())
    jobs={job['library_id'].split(':',1)[1]:job for job in plan['commands']}
    for sample,job in jobs.items():
        model=job['model'].lower()
        config=dict(mode='ont',lpwgs_root=str(PAPER.parent),outdir=str(output/METHYLATION/sample),threads=4,hg38_auto_download=False,
          ont_named_samples=True,ont_folder=str(PAPER/'raw_data/ONT'),ont_barcodes=sample,ont_sample_names=sample,ont_caller='qdnaseq',
          ont_binsize_kb=50,ont_analysis_type='solid_biopsy',run_variants=False,run_cna_classifier=False,run_gistic=False,
          methylation=True,methylation_only=True,methylation_classifier=model,
          methylation_modbam=str(PAPER/'raw_data/ONT'/sample/'modified_bam'),methylation_modbam_alignment='preserve',
          methylation_modkit_executable='LocalDisk66e19dbc80814b23/anaconda3/envs/marlin/bin/modkit',methylation_samtools_executable='LocalDisk66e19dbc80814b23/anaconda3/bin/samtools')
        if model=='marlin':
            config.update(marlin_rscript='LocalDisk66e19dbc80814b23/anaconda3/envs/marlin/bin/Rscript',marlin_python='LocalDisk66e19dbc80814b23/anaconda3/envs/marlin/bin/python')
            pairs=[('marlin_model',assets/'marlin_v1.model.hdf5'),('marlin_features',assets/'marlin_v1.features.RData'),
                   ('marlin_class_annotations',assets/'marlin_v1.class_annotations.xlsx'),('marlin_probe_bed',probes)]
        else:
            config.update(sturgeon_executable='LocalDisk66e19dbc80814b23/anaconda3/envs/sturgeon_py39/bin/sturgeon',sturgeon_python='LocalDisk66e19dbc80814b23/anaconda3/envs/sturgeon_py39/bin/python',sturgeon_license_acknowledged=True)
            pairs=[('sturgeon_model',PAPER.parent/'resources/sturgeon_models/general.zip'),('sturgeon_probes',Path('LocalDisk66e19dbc80814b23/anaconda3/envs/sturgeon_py39/lib/python3.9/site-packages/sturgeon/include/static/probes_hg38.bed'))]
        for key,path in pairs:config[key]=str(path);config[key+'_sha256']=digest(path)
        text=render_flat_yaml(config);path=folder/(sample+'.yml')
        if not path.exists() or path.read_text()!=text:path.write_text(text)
    return jobs


def audit(output,jobs,executable=None):
    _, pinned = frozen_runtime(PROVENANCE)
    executable = executable or pinned
    expected={}
    for row in read_table(PAPER/'Fig1/source_data/methylation_class_scores.tsv'):
        expected.setdefault((row['library_id'],row['model']),{})[row['class']]=float(row['score'])
    rows=[];scores=[];proofs=[stamp(PROVENANCE if executable == pinned else executable)];records={};identities=[]
    for sample,job in sorted(jobs.items()):
        key='ONT:'+sample;model=job['model'];directory=output/METHYLATION/sample
        summary_path=directory/'06_workflow_summary/workflow_summary.json'
        summary=json.loads(summary_path.read_text())
        if summary.get('workflow_status')!='complete' or summary.get('methylation_completed_samples')!=[sample]:raise ValueError('Native CLI did not finish: '+sample)
        manifest_path=directory/'06_workflow_summary/native_run_manifest.json'
        manifest=json.loads(manifest_path.read_text())
        if manifest['config_sha256']!=sha(output/CONFIG/(sample+'.yml')):raise ValueError('Native configuration differs: '+sample)
        for entry in manifest['files']:
            if sha(directory/entry['path'])!=entry['sha256']:raise ValueError('Native workflow output changed: '+sample+' '+entry['path'])
        identity=json.loads((directory/'.oncotracer-native/output-owner.json').read_text())['runtime_identity']
        if identity.get('binary_sha256')!=digest(executable) or identity.get('source_tree_dirty') is not False:raise ValueError('Native packaged runtime identity differs: '+sample)
        if identities and identity!=identities[0]:raise ValueError('Native libraries used different runtime builds')
        identities.append(identity);proofs.extend([stamp(summary_path),stamp(manifest_path)])
        receipt=directory/'07_methylation/sample_status'/(sample+'.json')
        record=json.loads(receipt.read_text())
        if record['status']!='complete' or record.get('cpg_processing_policy')!='reference-CpG-native-probe-aggregation-v3':raise ValueError('Incomplete or old native CpG policy: '+sample)
        for relative,checksum in record['output_sha256'].items():
            if sha(directory/relative)!=checksum:raise ValueError('Native methylation output changed: '+sample+' '+relative)
        prediction=directory/record['classification'];bed=directory/record['probe_bed']
        native=read_table(prediction,',' if model=='Sturgeon' else '\t')[0]
        measured=int(native['number_probes' if model=='Sturgeon' else 'cov_cpgs'])
        vector={k:float(v) for k,v in native.items() if k not in {'number_probes','cov_cpgs','sample','time'}}
        if not all(np.isfinite(v) and 0<=v<=1 for v in vector.values()):raise ValueError('Invalid native class probabilities: '+sample)
        target=expected[(key,model)]
        if set(vector)!=set(target):raise ValueError('Native class labels differ: '+sample)
        difference=max(abs(vector[k]-target[k]) for k in target)
        if difference>1e-7:raise ValueError(f'Native full-score parity failed for {sample}: {difference}')
        top=max(vector,key=vector.get)
        old=Path(job['output'])
        if model=='MARLIN':
            original=old/'marlin_bed'/(sample+'.marlin_input.bed')
            a=pd.read_csv(original,sep='\t',header=None,index_col=4).sort_index()
            b=pd.read_csv(bed,sep='\t',header=None,index_col=4).sort_index()
            if a.index.duplicated().any() or b.index.duplicated().any() or not a.index.equals(b.index) or not np.allclose(a[3],b[3],rtol=0,atol=1e-12,equal_nan=True):raise ValueError('Native unique-probe beta parity failed: '+sample)
            covered=int(b[3].notna().sum())
        else:
            original=old/'sturgeon_bed'/sample/'merged_probes_methyl_calls.bed'
            a=pd.read_csv(original,sep='\t').sort_values('probe_id').reset_index(drop=True)
            b=pd.read_csv(bed,sep='\t').sort_values('probe_id').reset_index(drop=True)
            pd.testing.assert_frame_equal(a,b,check_dtype=False,check_exact=True)
            covered=len(b)
        if covered!=measured or record['covered_classifier_probes']!=measured:raise ValueError('Measured CpG count differs: '+sample)
        rows.append(dict(library_id=key,model=model,top_class=top,native_score=vector[top],covered_probes=measured,maximum_class_score_difference=difference,probe_parity='passed',native_receipt=str(receipt)))
        scores.extend(dict(library_id=key,model=model,**{'class':name},score=score,covered_probes=measured) for name,score in vector.items())
        records[(key,model)]=dict(record,top_class=top,top_score=vector[top],covered_probes=measured)
        proofs.extend([stamp(receipt),stamp(prediction),stamp(bed),stamp(original)])
    rescue=output/CNA/'08_ichorcna_fallback';result=json.loads((rescue/'summary.json').read_text())
    rescue_rows={r['sample']:r for r in result['samples']}
    for sample,row in rescue_rows.items():
        if row['status']=='failed':raise ValueError('Native rescue execution failed: '+sample)
        if row['status']=='primary_retained':continue
        receipt=rescue/sample/'receipt.json';value=json.loads(receipt.read_text())
        for relative,checksum in value['outputs'].items():
            if sha(receipt.parent/relative)!=checksum:raise ValueError('Native ichorCNA output changed: '+sample+' '+relative)
        bam=Path(value['fingerprint']['bam']['path']);stat=bam.stat()
        if dict(path=str(bam.resolve()),size=stat.st_size,mtime_ns=stat.st_mtime_ns)!=value['fingerprint']['bam']:raise ValueError('Native ichorCNA BAM changed: '+sample)
        proofs.append(stamp(receipt))
    if rescue_rows['LocalStudy82fd026e552a04d5']['status']!='not_assessable' or rescue_rows['LocalStudy82fd026e552a04d5']['usable_reads']!=923:raise ValueError('Low-read negative gate differs')
    if rescue_rows['LocalStudyba5a4ba21eee0c65']['status']!='not_assessable':raise ValueError('Noisy control must remain unassessable')
    positive=rescue_rows['LocalStudy20879c1ee3b8323a']
    if positive['status']!='assessable_coarse_relative_profile':raise ValueError('Expected positive rescue did not pass')
    native_events=read_table(positive['events_tsv']);reference_events=read_table(PAPER/'analyses/Fig1/ichorcna_fallback/LocalStudy20879c1ee3b8323a/supported_relative_events.tsv')
    keys=['chrom','start','end','state']
    if [{k:r[k] for k in keys} for r in native_events]!=[{k:r[k] for k in keys} for r in reference_events]:raise ValueError('LocalStudy20879c1ee3b8323a native relative-event parity failed')
    ffpe_path=output/'cna_rescue_ffpe/08_ichorcna_fallback/summary.json'
    ffpe_retained=None
    if ffpe_path.is_file():
        ffpe=json.loads(ffpe_path.read_text())['samples']
        if len(ffpe)!=26 or any(r['status']!='primary_retained' for r in ffpe):raise ValueError('FFPE primary-retention check differs')
        owner=json.loads((ffpe_path.parent.parent/'.oncotracer-native/output-owner.json').read_text())['runtime_identity']
        if owner!=identities[0]:raise ValueError('FFPE retention used a different packaged runtime')
        ffpe_retained=26;proofs.append(stamp(ffpe_path))
    table(output/'native_methylation_parity.tsv',rows)
    report=dict(status='passed',runtime_identity=identities[0],methylation_libraries=len(rows),complete_class_vectors=True,unique_probe_beds=True,
                maximum_class_score_difference=max(r['maximum_class_score_difference'] for r in rows),
                FFPE_primary_retained=ffpe_retained,native_cna_rescue_samples=[s for s,r in rescue_rows.items() if r['status']=='assessable_coarse_relative_profile'],
                LocalStudy98e0cfe40188028d_relative_event_parity='passed',LocalStudy98e0cfe40188028d_supported_regions=len(native_events),
                LocalStudy1a93018a028b06dd_usable_reads=923,LocalStudya48297df777b71d4_noise_gate='passed',inputs=proofs,
                baseline_scores=stamp(PAPER/'Fig1/source_data/methylation_class_scores.tsv'),
                script=stamp(Path(__file__)),primary_CNA='Existing native CNA results retained; separate FFPE analysis completion and dashboard finalization are tracked independently',
                benchmark_status='Not the clean raw-read release benchmark')
    write_json(output/'native_parity.json',report)
    return records,scores,report


def render(output,records,scores,env):
    render_root=output/'render';dest=render_root/'Fig1'
    for sub in ['source_data','provenance','legends']:
        shutil.copytree(PAPER/'Fig1'/sub,dest/sub,dirs_exist_ok=True)
    if not (render_root/'scripts').exists():(render_root/'scripts').symlink_to(PAPER/'scripts',target_is_directory=True)
    data=dest/'source_data';status=read_table(data/'methylation_status.tsv')
    for row in status:
        native=records.get((row['library_id'],row['model']))
        if native:row.update(status='completed',covered_probes=native['covered_probes'],top_class=native['top_class'],top_score=native['top_score'],interpretation='Native OncoTracer output; clinical annotation retained')
    table(data/'methylation_status.tsv',status)
    domains={(r['library_id'],r['model']):r['sample_domain'] for r in status}
    table(data/'methylation_class_scores.tsv',[dict(r,sample_domain=domains[(r['library_id'],r['model'])]) for r in scores])
    wide=read_table(data/'ont_methylome_calls.tsv')
    for row in wide:
        for model in ['MARLIN','Sturgeon']:
            native=records.get((row['library_id'],model))
            if native:
                for key in ['top_class','top_score','covered_probes']:row[model+'_'+key]=native[key]
    table(data/'ont_methylome_calls.tsv',wide)
    runenv=dict(env,PAPER_ROOT=str(render_root),FIGURE_RESOURCE_ROOT=str(PAPER.parent))
    subprocess.run([sys.executable,str(PAPER/'scripts/lib/selected_profiles.py'),'--source','current','--native-rescue',str(output/CNA/'08_ichorcna_fallback')],env=runenv,check=True)
    subprocess.run([sys.executable,str(PAPER/'scripts/lib/make_figure1.py'),'--native-proof',str(output/'native_parity.json')],env=runenv,check=True)
    subprocess.run([sys.executable,str(PAPER/'scripts/lib/validate_figure1.py'),'--native-proof',str(output/'native_parity.json'),'--source-paper',str(PAPER)],env=runenv,check=True)
    # Keep one published figure in Fig1. Native parity renderings are audit evidence.
    artifacts=[stamp(dest/('Figure_1.'+ext)) for ext in ['pdf','svg','png']]
    write_json(output/'reproduction.json',dict(status='complete',native_parity=stamp(output/'native_parity.json'),figure_data=str(data),outputs=artifacts,source_commit=json.loads(PROVENANCE.read_text())['source_commit']))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only',action='store_true');parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--oncotracer',type=Path);parser.add_argument('--output',type=Path,default=ROOT)
    args=parser.parse_args()
    if not 1<=args.workers<=3:parser.error('Use 1..3 workers')
    output=args.output.resolve();output.mkdir(parents=True,exist_ok=True)
    lock=(output/'.reproduce.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    source, pinned = frozen_runtime(PROVENANCE)
    executable = args.oncotracer.resolve() if args.oncotracer else pinned
    jobs=configs(output)
    env=dict(os.environ,XDG_CONFIG_HOME=str(output/'host-config'),ONCOTRACER_CORE_PREFIX='LocalDisk66e19dbc80814b23/.local/share/oncotracer/2.1.0/envs/core',
        ONCOTRACER_ICHORCNA_PREFIX='LocalDisk66e19dbc80814b23/.local/share/oncotracer/2.1.0/envs/ichorcna',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    cli=[sys.executable,str(executable)]
    if not args.verify_only:
        logdir=output/'candidate_logs';logdir.mkdir(exist_ok=True)
        def run(sample):
            command=cli+['run','--backend','host','--root',str(source),'--config',str(output/CONFIG/(sample+'.yml')),'--methylation-only','--cpu']
            print(sample,'native OncoTracer',flush=True)
            with (logdir/(sample+'.log')).open('a') as handle:subprocess.run(command,stdout=handle,stderr=subprocess.STDOUT,env=env,check=True)
        order=sorted(jobs,key=lambda sample:sum(p.stat().st_size for p in (PAPER/'raw_data/ONT'/sample/'modified_bam').glob('*.bam')),reverse=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:list(pool.map(run,order))
        primary=PAPER/'oncotracer_outputs/ONT_Fresh/results/01_samurai_ont'
        with (output/'cna_rescue.log').open('a') as handle:
            subprocess.run(cli+['rescue-cna','--root',str(source),'--primary-status',str(primary/'qdnaseq/qdnaseq_sample_status.json'),
                 '--bam-manifest',str(primary/'input/native.bam.samplesheet.csv'),'--outdir',str(output/CNA),
                 '--cna-profile','sensitive','--binsize','50','--threads','16','--workers','4'],stdout=handle,stderr=subprocess.STDOUT,env=env,check=True)
    records,scores,proof=audit(output,jobs,executable)
    if (output/'docker_validation/results/08_ichorcna_fallback/summary.json').is_file():
        from validate_oncotracer_docker import validate
        validate(output)
        proof['docker_parity']=stamp(output/'docker_native_parity.json')
        write_json(output/'native_parity.json',proof)
    render(output,records,scores,env)
    print('Verified native OncoTracer audit:',output/'render/Fig1/Figure_1.pdf',flush=True)

if __name__=='__main__':main()
