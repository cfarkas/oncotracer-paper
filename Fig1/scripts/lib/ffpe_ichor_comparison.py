#!/usr/bin/env python3
"""Audit zero-call FFPE profiles and compare native ichorCNA at two resolutions."""
import argparse, importlib.util, json, math, statistics, subprocess, sys, types, zipfile
from pathlib import Path
from frozen_oncotracer import frozen_runtime
from paper_data import PAPER, DATA, PROV, read_table, table, write_json, stamp, sha
HERE=Path(__file__).resolve().parent
ROOT=PAPER/'analyses/Fig1/ichorcna_ffpe'
SAMPLES=['LocalLocal74b4dfe7f9a2428b','LocalLocal246e24cd8654f996','LocalLocal07eb0677405a5e13']

def primary_audit():
    provenance = PAPER/'run_settings/oncotracer-candidate-dc773e2/native-provenance.json'
    _, executable = frozen_runtime(provenance)
    with zipfile.ZipFile(executable) as archive:
        names=[n for n in archive.namelist() if n.endswith('cna_codification/scripts/cna_to_cytogenomic_notation.py')]
        if len(names)!=1:raise ValueError('Ambiguous archived primary caller')
        code=archive.read(names[0])
    source=ROOT/'primary_caller_source.py'
    if source.exists() and source.read_bytes()!=code:raise ValueError('Primary source changed')
    source.write_bytes(code)
    spec=importlib.util.spec_from_file_location('primary_caller',source); module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    args=types.SimpleNamespace(loss=-.30,gain=.25,deep_loss=-1.,amp=.70,min_bins=3,min_mb=1.,max_gap_bp=500000)
    logfile=PAPER/'oncotracer_outputs/Illumina_FFPE/logs/recorded-20261105T115723893848Z.log'
    commands=[line.strip() for line in logfile.open() if '[cna-codification]' in line and 'cna_to_cytogenomic_notation.py --qdnaseq' in line]
    if len(commands)!=1 or any(flag in commands[0] for flag in ['--min-mb','--min-bins','--loss','--gain','--max-gap-bp']): raise ValueError('Recorded invocation does not use audited defaults')
    rows=[];decisions=[];inputs=[]
    for sample in SAMPLES:
        path=PAPER/'oncotracer_outputs/Illumina_FFPE/results/02_bam_refinement/diagnostics/illumina_qdnaseq_50kb/04_final_results/cna_cytogenomic_input/qdnaseq_bins'/(sample+'_markdup_bins.bed')
        raw=module.read_qdnaseq_bed(path,args);n=len(raw);events=module.merge_qdnaseq_rows(raw,args.max_gap_bp)
        for e in events:
            reasons=[]
            if e['n_bins']<args.min_bins:reasons.append('fewer_than_3_bins')
            if e['end']-e['start0']<1e6:reasons.append('shorter_than_1Mb')
            decisions.append(dict(sample=sample,chrom=e['chrom'],start=e['start0']+1,end=e['end'],state=e['state'],bins=e['n_bins'],size_mb=(e['end']-e['start0'])/1e6,mean_log2=statistics.mean(e['log2_values']),rejection=';'.join(reasons)))
        accepted=module.finalize_events(events,sample,path,'qdnaseq',{},args)
        if accepted:raise ValueError('Expected zero-call FFPE changed: '+sample)
        rows.append(dict(sample=sample,bins_crossing_amplitude_threshold=n,merged_candidates=len(events),candidates_failing_min_bins=sum(e['n_bins']<3 for e in events),candidates_failing_min_size=sum(e['end']-e['start0']<1000000 for e in events),accepted_events=len(accepted),maximum_candidate_mb=max((e['end']-e['start0'])/1e6 for e in events)))
        inputs.append(stamp(path))
    table(ROOT/'primary_rejection_summary.tsv',rows);table(ROOT/'primary_rejected_regions.tsv',decisions)
    write_json(ROOT/'primary_policy.json',dict(defaults=vars(args),executable=dict(sha256=sha(executable),bytes=executable.stat().st_size,provenance=stamp(provenance)),extracted_source=stamp(source),recorded_command=commands[0],inputs=inputs))
    return rows

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--reuse-only',action='store_true');parser.add_argument('--workers',type=int,default=3);args=parser.parse_args()
    ROOT.mkdir(exist_ok=True);primary=primary_audit()
    for resolution in [500000,1000000]:
        cmd=[sys.executable,str(HERE/'run_ichor_fallback.py'),'--collection','FFPE','--samples',*SAMPLES,'--workers',str(args.workers),'--bin-size',str(resolution)]
        if args.reuse_only:cmd.append('--reuse-only')
        subprocess.run(cmd,check=True)
    subprocess.run([sys.executable,str(HERE/'evaluate_ichor_fallback.py'),'--collection','FFPE'],check=True)
    other={r['sample']:r for r in read_table(ROOT/'summary.tsv')};rows=[]
    for p in primary:
        s=p['sample'];q=other[s]
        native=read_table(ROOT/s/'fit'/(s+'.seg.txt'))
        nonneutral=[r for r in native if r['call']!='NEUT']
        parameters=(ROOT/s/'fit'/(s+'.params.txt')).read_text().splitlines()[1].split('\t')
        raw=dict(ichor_native_nonneutral_segments=len(nonneutral),ichor_native_segment_abs_log2_median=statistics.median(abs(float(r['seg.median.logR'])) for r in nonneutral) if nonneutral else 0,ichor_model_tumor_fraction=parameters[1],ichor_model_ploidy=parameters[2],broad_support_minimum_abs_log2=.2,broad_support_minimum_mb=10)
        rows.append(dict(library_id='FFPE:'+s,**p,**raw,ichor_status=q['assessment'],ichor_supported_broad_regions=q['accepted_events'],ichor_500kb_noise=q['adjacent_log2_difference_median'],ichor_1Mb_QC=q['second_resolution_QC'],ichor_reason=q['reason'],primary_figure_result_preserved=True))
    table(DATA/'ffpe_ichorcna_comparison.tsv',rows)
    write_json(PROV/'ffpe_ichorcna_comparison.json',dict(script=stamp(Path(__file__)),primary_policy=stamp(ROOT/'primary_policy.json'),primary_rejections=stamp(ROOT/'primary_rejected_regions.tsv'),comparison_policy=stamp(ROOT/'qc_policy.json'),comparison_summary=stamp(ROOT/'summary.tsv'),output=stamp(DATA/'ffpe_ichorcna_comparison.tsv'),native_receipts=[stamp(PAPER/'analyses/Fig1'/directory/s/'execution_receipt.json') for directory in ['ichorcna_ffpe','ichorcna_ffpe_1000kb'] for s in SAMPLES],interpretation='Exploratory unpaired FFPE comparison, without a matched normal panel. The technical resolution check reuses the same reads. Primary QDNAseq results and FFPE map membership remain defined by their original common policy. Coarse ichorCNA checks do not adjudicate sub-megabase candidates.'))
    for row in rows:print(row,flush=True)
if __name__=='__main__':main()
