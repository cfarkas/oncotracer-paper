#!/usr/bin/env python3
"""Run pinned Rockfish on POD5 + move-tagged BAM and export auditable CpG calls.

Rockfish predicts 5mC at CGs in forward-read coordinates. This wrapper maps each
prediction through the exact same BAM, checks the reference CpG, applies shared
alignment/base-quality filters, and counts distinct observed dyads. No missing
CpG is imputed. Run with the Rockfish environment created by setup_rockfish.py.
"""
from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
TOOLS = ROOT / 'Fig4/cpg_calling/tools/rockfish'
COMMIT = 'a9fb2ce122edd9654cd5789b84b38bde1de8f185'


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for part in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(part)
    return digest.hexdigest()


def file_info(path, hash_file=True):
    path = Path(path).resolve()
    stat = path.stat()
    return {'path': str(path), 'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns,
            **({'sha256': sha256(path)} if hash_file else {})}


def utc_now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + '\n')


def preflight(args):
    import pod5
    import pysam
    counts = collections.Counter()
    read_ids = set()
    with pysam.AlignmentFile(args.bam, 'rb', check_sq=False) as bam:
        for read in bam:
            counts['bam_records'] += 1
            if read.is_secondary or read.is_supplementary:
                counts['non_primary_records'] += 1
                continue
            counts['primary_records'] += 1
            if read.query_name in read_ids:
                raise ValueError(f'Duplicate primary BAM read ID: {read.query_name}')
            read_ids.add(read.query_name)
            if not read.has_tag('mv') or not read.has_tag('ts'):
                counts['primary_records_missing_mv_or_ts'] += 1
            else:
                mv = read.get_tag('mv')
                if not mv or mv[0] <= 0:
                    counts['invalid_move_stride'] += 1
                else:
                    counts[f'move_stride_{mv[0]}'] += 1
                if any(v not in (0, 1) for v in mv[1:]):
                    counts['move_table_values_not_binary'] += 1
                if sum(mv[1:]) != read.query_length:
                    counts['move_count_sequence_length_mismatch'] += 1
    if not counts['primary_records']:
        raise ValueError('The input BAM has no primary records.')
    for key in ['primary_records_missing_mv_or_ts', 'invalid_move_stride',
                'move_table_values_not_binary', 'move_count_sequence_length_mismatch']:
        if counts[key]:
            raise ValueError(f'Rockfish prerequisites failed: {key}={counts[key]}. '
                             'Use a matched SUP basecall with --emit-moves.')
    pod5_paths = sorted(args.pod5.rglob('*.pod5')) if args.pod5.is_dir() else [args.pod5]
    if not pod5_paths:
        raise ValueError('No POD5 input files found.')
    pod5_info = []
    sample_rates = collections.Counter()
    for path in pod5_paths:
        with pod5.Reader(path) as reader:
            n = 0
            for record in reader.reads():
                sample_rates[str(record.run_info.sample_rate)] += 1
                n += 1
            pod5_info.append({**file_info(path), 'reads': n})
    if set(sample_rates) != {'5000'}:
        raise ValueError(f'Official model is 5kHz; input sample rates: {dict(sample_rates)}')
    return {'bam_counts': dict(counts), 'pod5_files': pod5_info,
            'pod5_sample_rates': dict(sample_rates)}


def export_predictions(args, prediction_path, outdir):
    import pysam
    database = outdir / 'rockfish_mapping.sqlite'
    if database.exists():
        database.unlink()
    conn = sqlite3.connect(database)
    conn.execute('PRAGMA journal_mode=OFF')
    conn.execute('PRAGMA synchronous=OFF')
    conn.execute('CREATE TABLE predictions (read_id TEXT, pos INTEGER, prob REAL, '
                 'mapped INTEGER DEFAULT 0, PRIMARY KEY(read_id,pos)) WITHOUT ROWID')
    counts = collections.Counter()
    with open(prediction_path) as handle:
        reader = csv.DictReader(handle, delimiter='\t')
        if reader.fieldnames != ['read_id', 'pos', 'prob']:
            raise ValueError(f'Unexpected Rockfish columns: {reader.fieldnames}')
        batch = []
        for row in reader:
            p = float(row['prob'])
            if not math.isfinite(p) or not 0 <= p <= 1:
                raise ValueError(f'Invalid probability for read {row["read_id"]}')
            batch.append((row['read_id'], int(row['pos']), p))
            counts['raw_predictions'] += 1
            if len(batch) == 50000:
                conn.executemany('INSERT INTO predictions(read_id,pos,prob) VALUES(?,?,?)', batch)
                batch.clear()
        conn.executemany('INSERT INTO predictions(read_id,pos,prob) VALUES(?,?,?)', batch)
    conn.commit()
    conn.execute('CREATE TABLE qualified (contig TEXT, cpg_start INTEGER, strand TEXT, '
                 'prob REAL, confidence REAL, read_id TEXT)')
    fields = ['sample','method','read_id','parent_read_id','contig','position_0based',
              'canonical_cpg_start_0based','strand','read_position_0based',
              'aligned_query_position_0based','prob_methylated','prob_unmodified',
              'mapq','baseq','confidence','high_confidence','methylated_at_0_5',
              'passes_core_qc','exclusion_reason']
    calls_path = outdir / 'rockfish_per_read_calls.tsv.gz'
    read_audit_path = outdir / 'rockfish_read_audit.tsv.gz'
    reasons = collections.Counter()
    with pysam.FastaFile(str(args.reference)) as ref, \
         pysam.AlignmentFile(args.bam, 'rb', check_sq=False) as bam, \
         gzip.open(calls_path, 'wt') as out, gzip.open(read_audit_path, 'wt') as aud:
        writer = csv.DictWriter(out, delimiter='\t', fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        audit = csv.writer(aud, delimiter='\t', lineterminator='\n')
        audit.writerow(['sample','read_id','parent_read_id','raw_predictions','core_qc_predictions',
                        'high_confidence_predictions','read_status'])
        seen = set()
        for read in bam:
            if read.is_secondary or read.is_supplementary:
                continue
            rid = read.query_name
            if rid in seen:
                raise ValueError(f'Duplicate primary BAM read ID: {rid}')
            seen.add(rid)
            rows = conn.execute('SELECT pos,prob FROM predictions WHERE read_id=? ORDER BY pos', (rid,)).fetchall()
            parent_id = read.get_tag('pi') if read.has_tag('pi') else rid
            forward = read.get_forward_sequence() or ''
            qmap = read.get_reference_positions(full_length=True) if not read.is_unmapped else []
            qualities = read.query_qualities
            passed, confident = 0, 0
            for pos, prob in rows:
                qpos = len(forward) - 1 - pos if read.is_reverse else pos
                rpos = qmap[qpos] if 0 <= qpos < len(qmap) else None
                cpg = (rpos - 1 if read.is_reverse else rpos) if rpos is not None else None
                baseq = int(qualities[qpos]) if qualities is not None and 0 <= qpos < len(qualities) else None
                failures = []
                if read.flag & args.exclude_flags:
                    failures.append('excluded_alignment_flags')
                if read.mapping_quality < args.mapq:
                    failures.append('low_mapping_quality')
                if baseq is None or baseq < args.baseq:
                    failures.append('low_or_missing_base_quality')
                if forward[pos:pos+2].upper() != 'CG' or pos < 0:
                    failures.append('not_forward_read_CG')
                if rpos is None:
                    failures.append('no_reference_position')
                elif cpg < 0 or ref.fetch(read.reference_name, cpg, cpg+2).upper() != 'CG':
                    failures.append('not_reference_CpG')
                confidence = max(prob, 1-prob)
                hc = confidence >= args.confidence
                passed += not failures
                confident += not failures and hc
                for reason in failures:
                    reasons[reason] += 1
                writer.writerow(dict(zip(fields, [args.sample,'Rockfish',rid,parent_id,
                    read.reference_name or '',rpos if rpos is not None else '',
                    cpg if cpg is not None else '', '-' if read.is_reverse else '+',pos,qpos,
                    f'{prob:.9g}',f'{1-prob:.9g}',read.mapping_quality,
                    baseq if baseq is not None else '',f'{confidence:.9g}',int(hc),int(prob>=0.5),
                    int(not failures),';'.join(failures)])))
                if not failures:
                    conn.execute('INSERT INTO qualified VALUES(?,?,?,?,?,?)',
                                 (read.reference_name,cpg,'-' if read.is_reverse else '+',prob,confidence,rid))
            if rows:
                counts['reads_with_predictions'] += 1
                conn.execute('UPDATE predictions SET mapped=1 WHERE read_id=?', (rid,))
            else:
                counts['primary_reads_without_predictions'] += 1
            counts['core_qc_predictions'] += passed
            counts['high_confidence_predictions'] += confident
            counts['mapped_predictions'] += len(rows)
            audit.writerow([args.sample,rid,parent_id,len(rows),passed,confident,
                            'predicted' if rows else 'no_prediction'])
        conn.commit()
    orphan = outdir / 'rockfish_orphan_predictions.tsv.gz'
    with gzip.open(orphan, 'wt') as handle:
        writer = csv.writer(handle, delimiter='\t', lineterminator='\n')
        writer.writerow(['sample','read_id','read_position_0based','prob_methylated'])
        for rid,pos,prob in conn.execute('SELECT read_id,pos,prob FROM predictions WHERE mapped=0'):
            writer.writerow([args.sample,rid,pos,prob])
            counts['predictions_without_primary_alignment'] += 1
    conn.execute('CREATE INDEX qualified_site ON qualified(contig,cpg_start)')
    site_path = outdir / 'rockfish_cpg_sites.tsv.gz'
    with gzip.open(site_path, 'wt') as handle:
        writer = csv.writer(handle, delimiter='\t', lineterminator='\n')
        writer.writerow(['sample','method','contig','cpg_start_0based','cpg_end_0based',
                         'n_read_calls','n_high_confidence_calls','n_methylated_high_confidence',
                         'mean_probability','methylation_fraction_high_confidence','n_strands'])
        sql = ('SELECT contig,cpg_start,count(*),sum(confidence>=?), '
               'sum(confidence>=? AND prob>=0.5),avg(prob),count(DISTINCT strand) '
               'FROM qualified GROUP BY contig,cpg_start ORDER BY contig,cpg_start')
        for ctg,pos,n,nh,nm,mean,ns in conn.execute(sql,(args.confidence,args.confidence)):
            writer.writerow([args.sample,'Rockfish',ctg,pos,pos+2,n,nh,nm,f'{mean:.9g}',
                             f'{nm/nh:.9g}' if nh else '',ns])
            counts['distinct_observed_core_qc_cpg_dyads'] += 1
            counts['distinct_high_confidence_cpg_dyads'] += nh > 0
    counts['raw_predicted_reads'] = conn.execute('SELECT count(DISTINCT read_id) FROM predictions').fetchone()[0]
    conn.close()
    if not args.keep_database:
        database.unlink()
    result = {'counts':dict(counts), 'exclusion_reason_counts_nonexclusive':dict(reasons),
              'coordinate_convention':'0-based genomic coordinates; opposite strands collapsed to reference CG start',
              'probability_definition':'Binary 5mC probability from pretrained Rockfish; no separate 5hmC channel',
              'threshold': args.confidence, 'min_mapq':args.mapq, 'min_baseq':args.baseq,
              'exclude_flags':args.exclude_flags,
              'site_recovery_definition':'Distinct reference CpG dyads with >=1 measured, quality-qualified read prediction',
              'files':[file_info(p) for p in [calls_path,read_audit_path,orphan,site_path]]}
    write_json(outdir / 'rockfish_export_summary.json',result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sample',required=True)
    parser.add_argument('--pod5',type=Path,required=True)
    parser.add_argument('--bam',type=Path,required=True,help='Matched primary alignments with Dorado mv/ts tags')
    parser.add_argument('--reference',type=Path,required=True,help='Reference FASTA with .fai index')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--model',type=Path,default=TOOLS/'models/rf_5kHz.ckpt')
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--batch-size',type=int,default=256)
    parser.add_argument('--device',default='0',help='CUDA device ID(s), or cpu')
    parser.add_argument('--mapq',type=int,default=20)
    parser.add_argument('--baseq',type=int,default=20)
    parser.add_argument('--exclude-flags',type=int,default=3844)
    parser.add_argument('--confidence',type=float,default=0.8)
    parser.add_argument('--export-only',type=Path,help='Reuse an existing raw predictions.tsv')
    parser.add_argument('--preflight-only',action='store_true')
    parser.add_argument('--keep-database',action='store_true')
    args = parser.parse_args()
    if not 0.5 <= args.confidence <= 1:
        parser.error('--confidence must be between 0.5 and 1')
    for name in ['pod5','bam','reference','model']:
        path = getattr(args,name).resolve()
        if not path.exists():
            parser.error(f'{name} does not exist: {path}')
        setattr(args,name,path)
    args.output = args.output.resolve()
    if args.output == args.pod5 or args.output in args.pod5.parents or args.pod5 in args.output.parents:
        parser.error('Output must not overwrite raw POD5 input.')
    args.output.mkdir(parents=True,exist_ok=True)
    prior_predictions = args.output/'rockfish_predictions.tsv'
    if prior_predictions.exists() and not args.export_only and not args.preflight_only:
        parser.error(f'Predictions already exist; use --export-only or a new output directory: {prior_predictions}')
    metadata = {'status':'preflight','started_utc':utc_now(), 'tool':'Rockfish',
                'wrapper':file_info(__file__),'source_commit':COMMIT,'source_url':'https://github.com/lbcb-sci/rockfish/tree/r10.4.1',
                'parameters':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
                'bam':file_info(args.bam), 'reference':file_info(args.reference,False),
                'reference_fai':file_info(str(args.reference)+'.fai'), 'model':file_info(args.model)}
    provenance = args.output/'rockfish_run_provenance.json'
    write_json(provenance,metadata)
    try:
        metadata['preflight'] = preflight(args)
        metadata['status'] = 'preflight_passed'
        write_json(provenance,metadata)
        if args.preflight_only:
            return
        predictions = args.export_only.resolve() if args.export_only else args.output/'rockfish_predictions.tsv'
        if not args.export_only:
            if predictions.exists():
                raise FileExistsError(f'Output exists; use --export-only or another output directory: {predictions}')
            cmd = [str(TOOLS/'env/bin/python'),'-m','rockfish','inference','-i',str(args.pod5),'-r',
                   '--bam_path',str(args.bam),'--model_path',str(args.model),'-t',str(args.workers),
                   '-b',str(args.batch_size),'-o',str(predictions)]
            if args.device != 'cpu':
                cmd.extend(['-d',args.device])
            metadata['command'] = cmd
            env = dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
                       PYTHONDONTWRITEBYTECODE='1',WANDB_MODE='disabled',MPLBACKEND='Agg')
            metadata['status'] = 'running'
            write_json(provenance,metadata)
            with open(args.output/'rockfish_inference.log','w') as log:
                subprocess.run(cmd,check=True,env=env,stdout=log,stderr=subprocess.STDOUT)
        metadata['predictions'] = file_info(predictions)
        metadata['export'] = export_predictions(args,predictions,args.output)
        inference_log = args.output/'rockfish_inference.log'
        if inference_log.exists():
            log_text = inference_log.read_text(errors='replace')
            metadata['upstream_feature_error_messages'] = log_text.count('Cannot process read ')
            metadata['inference_log'] = file_info(inference_log)
        if metadata['export']['counts'].get('raw_predictions',0) == 0:
            raise RuntimeError('Rockfish produced no predictions; see inference log and read audit.')
        metadata['status'] = 'complete'
        metadata['completed_utc'] = utc_now()
    except Exception as exc:
        metadata['status'] = 'failed'
        metadata['error'] = repr(exc)
        raise
    finally:
        write_json(provenance,metadata)
    print(json.dumps(metadata['export']['counts'],sort_keys=True))


if __name__ == '__main__':
    main()
