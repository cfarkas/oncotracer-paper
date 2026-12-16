#!/usr/bin/env python3
"""Assess coarse ichorCNA output and test its broad regions at a second bin size."""
import collections
import json
import math
import argparse
from pathlib import Path
import numpy as np
from paper_data import PAPER, read_table, table, write_json, stamp

ROOT = PAPER / 'analyses/Fig1/ichorcna_fallback'
SECOND = PAPER / 'analyses/Fig1/ichorcna_fallback_1000kb'
POLICY = {
    'version': 'ONT_ichor_exploratory_relative_20261109_v1',
    'maximum_adjacent_log2_difference_median': .35,
    'minimum_finite_bin_fraction': .90,
    'minimum_region_bp': 10000000,
    'minimum_region_finite_bins': 20,
    'minimum_region_coverage_fraction': .8,
    'minimum_abs_log2': .2,
    'block_size_bins': 5,
    'bootstrap_iterations': 2000,
    'bootstrap_seed': 2026,
    'minimum_blocks': 4,
    'interval_percent': 95,
    'second_resolution_bp': 1000000,
    'second_resolution_required_for_figure_fallback': True,
    'second_resolution_minimum_coverage_fraction': .8,
    'second_resolution_minimum_abs_log2': .2,
    'second_resolution_minimum_finite_bins': 8,
    'merge_bookended_same_direction_regions': True,
    'interpretation': 'Exploratory broad relative-to-sample-baseline CNA support. The 1-Mb check reuses the same reads; it is technical resolution sensitivity, not independent validation. No absolute ploidy or diagnostic accuracy claim. Same rules for tumor and control inputs.'
}
FIELDS = ['library_id','sample','state','chrom','start','end','mean_log2','size_mb','native_segments','second_resolution_checked']

def support(values, expected_bins, start, end):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    n = len(values)
    out = dict(finite_bins=n, covered_fraction=n/max(1,expected_bins),
               mean_log2=float(np.median(values)) if n else None,
               ci_low=None, ci_high=None, odd_median=None, even_median=None,
               retained=False, reason='')
    if end-start+1 < POLICY['minimum_region_bp'] or n < POLICY['minimum_region_finite_bins']:
        out['reason'] = 'too_short_or_few_bins'; return out
    if out['covered_fraction'] < POLICY['minimum_region_coverage_fraction']:
        out['reason'] = 'insufficient_genomic_coverage'; return out
    if abs(out['mean_log2']) < POLICY['minimum_abs_log2']:
        out['reason'] = 'below_relative_log2_threshold'; return out
    size = POLICY['block_size_bins']
    blocks = np.array([np.median(values[i:i+size]) for i in range(0,n-size+1,size)])
    if len(blocks) < POLICY['minimum_blocks']:
        out['reason'] = 'too_few_blocks'; return out
    rng = np.random.default_rng(POLICY['bootstrap_seed'])
    boot = np.median(rng.choice(blocks,(POLICY['bootstrap_iterations'],len(blocks))),axis=1)
    lo, hi = np.quantile(boot,[.025,.975])
    out.update(ci_low=float(lo),ci_high=float(hi),odd_median=float(np.median(values[::2])),even_median=float(np.median(values[1::2])))
    sign = np.sign(out['mean_log2'])
    if lo <= 0 <= hi or np.sign(out['odd_median']) != sign or np.sign(out['even_median']) != sign:
        out['reason'] = 'unstable_between_bins_or_blocks'; return out
    out.update(retained=True,reason='consistent_broad_relative_depth_change')
    return out

def read_depth(path):
    rows = read_table(path)
    bychr = collections.defaultdict(list)
    profile = []
    for r in rows:
        try: value = float(r['log2_TNratio_corrected'])
        except ValueError: value = float('nan')
        chrom, start, end = r['chr'], int(r['start']), int(r['end'])
        bychr[chrom].append((start,end,value))
        if math.isfinite(value): profile.append((chrom,start-1,end,value))
    delta = [abs(b[2]-a[2]) for values in bychr.values() for a,b in zip(values,values[1:])
             if b[0] == a[1]+1 and math.isfinite(a[2]) and math.isfinite(b[2])]
    finite = len(profile)/max(1,len(rows))
    noise = float(np.median(delta)) if delta else float('inf')
    passed = finite >= POLICY['minimum_finite_bin_fraction'] and math.isfinite(noise) and noise <= POLICY['maximum_adjacent_log2_difference_median']
    return bychr, profile, dict(finite_bin_fraction=finite,adjacent_log2_difference_median=noise,passed=passed)

def sensitivity(values, start, end, sign):
    # Use complete 1-Mb bins wholly inside the original 500-kb region; a boundary
    # shift cannot let one large bin dominate a short segment.
    rows = [(a,b,v) for a,b,v in values if start <= a and b <= end and math.isfinite(v)]
    array = np.array([v for a,b,v in rows]); covered = sum(b-a+1 for a,b,v in rows)/(end-start+1)
    median = float(np.median(array)) if len(array) else None
    odds = float(np.median(array[::2])) if len(array) else None
    evens = float(np.median(array[1::2])) if len(array)>1 else None
    passed = bool(len(array)>=POLICY['second_resolution_minimum_finite_bins'] and covered>=POLICY['second_resolution_minimum_coverage_fraction']
                  and abs(median)>=POLICY['second_resolution_minimum_abs_log2'] and np.sign(median)==sign
                  and np.sign(odds)==sign and np.sign(evens)==sign)
    return dict(second_finite_bins=len(array),second_covered_fraction=covered,second_median_log2=median,second_odd_median=odds,second_even_median=evens,second_passed=passed)

def merge_events(events, bychr):
    merged = []
    for e in sorted(events,key=lambda v:(int(v['chrom']),int(v['start']))):
        e = dict(e,native_segments=1)
        if merged and e['chrom']==merged[-1]['chrom'] and e['state']==merged[-1]['state'] and int(e['start'])==int(merged[-1]['end'])+1:
            merged[-1]['end']=e['end']; merged[-1]['native_segments']+=1
        else: merged.append(e)
    for e in merged:
        values = [v for a,b,v in bychr['chr'+e['chrom']] if e['start']<=a and b<=e['end'] and math.isfinite(v)]
        e.update(mean_log2=float(np.median(values)),size_mb=(e['end']-e['start']+1)/1e6)
    return merged

def main():
    global ROOT, SECOND, POLICY
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--collection',choices=['ONT','FFPE'],default='ONT')
    args = parser.parse_args()
    if args.collection == 'FFPE':
        ROOT = PAPER/'analyses/Fig1/ichorcna_ffpe'
        SECOND = PAPER/'analyses/Fig1/ichorcna_ffpe_1000kb'
        POLICY = dict(POLICY,version='FFPE_ichor_exploratory_relative_20261110_v1')
    summary = []
    for status in sorted(ROOT.glob('*/status.json')):
        result=json.loads(status.read_text()); sample=result['sample']; d=status.parent; key=args.collection+':'+sample
        out=dict(library_id=key,sample=sample,role=result['role'],assessment='not_assessable',reason=result.get('reason',''),
                 input_status=result['status'],usable_reads=result['usable_reads'],mean_depth_x=result['mean_autosomal_depth'],
                 finite_bin_fraction='',adjacent_log2_difference_median='',second_resolution_QC='',accepted_events='',
                 preliminary_500kb_segments='',profile_bed='',events_tsv='',receipt='')
        if result['status'] != 'fit_complete_requires_output_QC':
            if result['status']=='running_ichorCNA':out['assessment']='pending'
            summary.append(out); continue
        depth=d/'fit'/(sample+'.correctedDepth.txt'); segments=d/'fit'/(sample+'.seg.txt')
        bychr,profile,metrics=read_depth(depth)
        out.update({k:metrics[k] for k in ['finite_bin_fraction','adjacent_log2_difference_median']})
        if not metrics['passed']:
            out['reason']='500-kb normalized-depth noise or missingness exceeds QC'; summary.append(out); continue
        second_status=SECOND/sample/'status.json'; second=None; second_metrics=None; secondary_inputs=[]
        if second_status.exists() and json.loads(second_status.read_text())['status']=='fit_complete_requires_output_QC':
            second_path=second_status.parent/'fit'/(sample+'.correctedDepth.txt')
            second,_,second_metrics=read_depth(second_path)
            secondary_inputs=[stamp(second_status),stamp(second_path)]
        needs_second=result['role'] in {'CNS_fallback','FFPE_method_comparison'}
        out['second_resolution_QC']='passed' if second_metrics and second_metrics['passed'] else 'failed' if second_metrics else 'not_run'
        if needs_second and not(second_metrics and second_metrics['passed']):
            out['assessment']='pending' if second_metrics is None else 'not_assessable'
            out['reason']='1-Mb sensitivity result is required and must pass profile QC';summary.append(out);continue
        events=[]; decisions=[]; preliminary=0
        for seg in read_table(segments):
            chrom,lo,hi=seg['chrom'],int(seg['start']),int(seg['end'])
            values=[v for a,b,v in bychr[chrom] if lo<=a and b<=hi]
            evidence=support(values,math.ceil((hi-lo+1)/500000),lo,hi)
            extra=dict(second_finite_bins='',second_covered_fraction='',second_median_log2='',second_odd_median='',second_even_median='',second_passed='')
            if evidence['retained']:
                preliminary+=1
                if second is not None:
                    extra=sensitivity(second[chrom],lo,hi,np.sign(evidence['mean_log2']))
                    if not extra['second_passed']:evidence.update(retained=False,reason='not_stable_at_1Mb_resolution')
            decisions.append(dict(chrom=chrom,start=lo,end=hi,native_copy_number=seg['copy.number'],native_call=seg['call'],**evidence,**extra))
            if evidence['retained']:
                events.append(dict(library_id=key,sample=sample,state='gain' if evidence['mean_log2']>0 else 'loss',chrom=chrom.removeprefix('chr'),start=lo,end=hi,mean_log2=evidence['mean_log2'],size_mb=(hi-lo+1)/1e6,second_resolution_checked=second is not None))
        events=merge_events(events,bychr)
        bed=d/'figure_profile.bed'; bed.write_text(''.join(f'{c}\t{a}\t{b}\t{sample}\t{v}\n' for c,a,b,v in profile))
        ev=d/'supported_relative_events.tsv';table(ev,events,fields=FIELDS);table(d/'segment_support.tsv',decisions)
        receipt=d/'output_qc.json';write_json(receipt,dict(policy=POLICY,script=stamp(Path(__file__)),input_status=stamp(status),
          inputs=[stamp(depth),stamp(segments),stamp(d/'fit'/(sample+'.params.txt'))]+secondary_inputs,
          outputs=[stamp(bed),stamp(ev),stamp(d/'segment_support.tsv')],profile_QC=metrics,second_resolution_QC=second_metrics,
          preliminary_500kb_segments=preliminary,relative_CNA_regions=len(events),assessment='assessable_coarse_relative_profile',independent_clinical_validation=False))
        out.update(assessment='assessable',reason='Coarse relative profile; 1-Mb sensitivity passed' if needs_second else '500-kb method comparator; primary figure result is preserved',
                   preliminary_500kb_segments=preliminary,accepted_events=len(events),profile_bed=str(bed),events_tsv=str(ev),receipt=str(receipt));summary.append(out)
    table(ROOT/'summary.tsv',summary);write_json(ROOT/'qc_policy.json',POLICY)
    for r in summary:print(r['sample'],r['assessment'],r['accepted_events'],r['reason'],flush=True)

if __name__=='__main__':main()
