#!/usr/bin/env python3
"""Finalize a successful whole-library call after auditing duplicate raw UUIDs.

Dorado can emit a molecule twice when identical POD5 reads occur in two source
files. Only records differing in the source-file (fn) tag may be collapsed.
ADC signal, calibration, acquisition and channel identity must also agree.
All pre-collapse outputs are preserved. No score-based read selection is used.
Run using cpg_calling/tools/pod5_env/bin/python.
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import time
import pod5
import pysam

BASE = Path(__file__).resolve().parents[1]


def stamp(path, full=True):
    path = Path(path).resolve(); st = path.stat()
    value = dict(path=str(path), bytes=st.st_size, mtime_ns=st.st_mtime_ns)
    if full:
        h = hashlib.sha256()
        with path.open('rb') as f:
            for block in iter(lambda: f.read(8388608), b''): h.update(block)
        value['sha256'] = h.hexdigest()
    return value


def normalized_record(read):
    # Exact SAM record equality after dropping only the source-file tag.
    fields = read.to_string().split('\t')
    return '\t'.join(fields[:11] + sorted(x for x in fields[11:] if not x.startswith('fn:Z:')))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--sample', required=True)
    p.add_argument('--label', required=True)
    args = p.parse_args()
    if '/' in args.label or '/' in args.sample or args.label.startswith('.'):
        p.error('Invalid sample/label')
    out = BASE / 'full' / args.label / args.sample
    receipt = out / 'completed.json'
    if receipt.exists():
        value = json.loads(receipt.read_text())
        for identity in value['outputs']:
            if stamp(identity['path']) != identity: raise RuntimeError('Changed final output')
        print(args.sample, 'existing completion verified; no changes'); return
    with (BASE.parent / 'source_data/library_inventory.tsv').open() as f:
        record = next(r for r in csv.DictReader(f, delimiter='\t') if r['sample'] == args.sample)
    original = Path(record['bam']); raw = original.parents[1] / 'pod5_pass'
    target = out / (args.sample + '.candidate.mod.sorted.bam')
    original_ids = out / 'original_parent_read_ids.txt'
    requested = set(original_ids.read_text().splitlines())
    log = (out / 'dorado.log').read_text()
    if not log.rstrip().endswith('[info] > Finished'):
        raise RuntimeError('Dorado did not report a successful end')
    command = ['dorado'] + shlex.split(re.search(r'Running: (.*)', log).group(1))
    if command[1] != 'basecaller' or Path(command[3]).resolve() != raw.resolve():
        raise RuntimeError('Unexpected producing command')
    if Path(command[command.index('--read-ids') + 1]).resolve() != original_ids.resolve():
        raise RuntimeError('Unexpected read selection')
    if '--disable-read-splitting' not in command:
        raise RuntimeError('Requires unsplit molecule output')
    base_model = Path(command[2]); mod_model = Path(command[command.index('--modified-bases-models') + 1])
    version = subprocess.run(['dorado', '--version'], check=True, text=True, capture_output=True)
    version = (version.stdout + version.stderr).strip().splitlines()[-1]
    if version != '1.1.1+3c7eef9': raise RuntimeError('Unvalidated Dorado version')
    subprocess.run(['samtools', 'quickcheck', str(target)], check=True)
    primary = {}; duplicates = set(); n_primary = 0
    with pysam.AlignmentFile(target) as reader:
        for r in reader:
            if r.is_secondary or r.is_supplementary: continue
            n_primary += 1
            if r.query_name in primary: duplicates.add(r.query_name)
            else: primary[r.query_name] = r.get_tag('fn') if r.has_tag('fn') else ''
    if not duplicates: raise RuntimeError('No duplicate primary molecules; do not use this recovery')
    if n_primary != int(re.search(r'Simplex reads basecalled: (\d+)', log).group(1)):
        raise RuntimeError('BAM primary count differs from successful Dorado log')
    if not set(primary) <= requested: raise RuntimeError('Unexpected molecule UUID')
    # Compare complete alignment sets per source file, including supplementary
    # records. A duplicated molecule must have one primary per source and the
    # exact same multiset of calls/alignments in every source file.
    by_file = defaultdict(lambda: defaultdict(Counter))
    primaries = defaultdict(Counter)
    filenames = {}; extra_records = n_primary - len(primary)
    with pysam.AlignmentFile(target) as reader:
        for r in reader:
            if r.query_name not in duplicates: continue
            if not r.has_tag('fn'): raise RuntimeError('Duplicate lacks source filename')
            filename = r.get_tag('fn')
            by_file[r.query_name][filename][normalized_record(r)] += 1
            if not r.is_secondary and not r.is_supplementary:
                primaries[r.query_name][filename] += 1
            filenames.setdefault(r.query_name, set()).add(filename)
    for rid, sources in by_file.items():
        if len(sources) < 2 or any(n != 1 for n in primaries[rid].values()):
            raise RuntimeError('Unexpected within-file duplicate primary: ' + rid)
        if set(primaries[rid]) != set(sources):
            raise RuntimeError('Source lacks corresponding primary: ' + rid)
        reference = next(iter(sources.values()))
        if any(value != reference for value in sources.values()):
            raise RuntimeError('Discordant duplicate alignment sets: ' + rid)
    signals = {rid: [] for rid in duplicates}
    for path in sorted(raw.rglob('*.pod5')):
        with pod5.Reader(path) as reader:
            present = duplicates.intersection(reader.read_ids)
            for r in reader.reads(selection=sorted(present)) if present else []:
                identity = dict(signal_sha256=hashlib.sha256(r.signal.tobytes()).hexdigest(),
                    samples=r.num_samples, calibration_offset=r.calibration.offset,
                    calibration_scale=r.calibration.scale, sample_rate=r.run_info.sample_rate,
                    acquisition_id=r.run_info.acquisition_id, channel=r.pore.channel,
                    well=r.pore.well, start_sample=r.start_sample, read_number=r.read_number)
                signals[str(r.read_id)].append(dict(source=stamp(path, False), identity=identity))
    for rid, values in signals.items():
        if len(values) < 2 or any(v['identity'] != values[0]['identity'] for v in values):
            raise RuntimeError('Raw signal identity mismatch: ' + rid)
        if filenames[rid] != {Path(v['source']['path']).name for v in values}:
            raise RuntimeError('BAM/raw source-file disagreement: ' + rid)
    n_original = 0; n_child = 0; expected = set()
    with pysam.AlignmentFile(original) as reader:
        for r in reader:
            if r.is_secondary or r.is_supplementary: continue
            n_original += 1
            if r.has_tag('pi'): expected.add(r.get_tag('pi')); n_child += 1
            else: expected.add(r.query_name)
    if expected != requested: raise RuntimeError('Original parent selection changed')
    archive = out / 'pre_molecule_deduplication'; archive.mkdir(exist_ok=True)
    if any(archive.iterdir()): raise RuntimeError('Recovery archive already populated; inspect before resume')
    temporary = out / (target.name + '.unique.tmp.bam'); seen = set()
    selected = {rid: min(values) for rid, values in filenames.items()}
    with pysam.AlignmentFile(target) as reader, pysam.AlignmentFile(temporary, 'wb', template=reader) as writer:
        for r in reader:
            if r.query_name in duplicates:
                if r.get_tag('fn') != selected[r.query_name]: continue
                if not r.is_secondary and not r.is_supplementary: seen.add(r.query_name)
            writer.write(r)
    if seen != duplicates: raise RuntimeError('Missing duplicate representative')
    subprocess.run(['samtools', 'index', '-@', '4', str(temporary)], check=True)
    subprocess.run(['samtools', 'quickcheck', str(temporary)], check=True)
    unique = set()
    with pysam.AlignmentFile(temporary) as reader:
        for r in reader:
            if r.is_secondary or r.is_supplementary: continue
            if r.query_name in unique: raise RuntimeError('Duplicate survived collapse')
            unique.add(r.query_name)
    if unique != set(primary): raise RuntimeError('Unique molecule set changed')
    # Preserve the producing script and all pre-collapse BAM files.
    frozen = BASE / 'provenance/frozen_sources'; frozen.mkdir(parents=True, exist_ok=True)
    producing_script = BASE / 'scripts/03_recall_full_libraries.py'
    script_identity = stamp(producing_script)
    frozen_script = frozen / (script_identity['sha256'] + '.py')
    if not frozen_script.exists(): shutil.copy2(producing_script, frozen_script)
    for path in [target, Path(str(target) + '.bai'), out / 'candidate.unsorted.bam']:
        if path.exists(): shutil.move(str(path), str(archive / path.name))
    os.replace(temporary, target); os.replace(str(temporary) + '.bai', str(target) + '.bai')
    missing = out / 'requested_molecules_not_emitted.txt'
    missing.write_text('\n'.join(sorted(requested - unique)) + '\n')
    audit_path = out / 'molecule_deduplication.json'
    audit = dict(status='verified_identical_raw_molecules_collapsed', sample=args.sample,
        primary_before=n_primary, primary_after=len(unique), duplicates_removed=extra_records,
        unique_duplicate_uuids=len(duplicates), only_call_difference='source filename fn tag',
        representative_rule='Lexicographically first source filename; no quality or methylation selection',
        raw_signals=signals, kept_source_filename=selected, script=stamp(__file__),
        producing_script_snapshot=stamp(frozen_script),
        original_outputs=[stamp(path) for path in sorted(archive.iterdir())],
        dorado_log=stamp(out / 'dorado.log'), originals_modified=False)
    audit_path.write_text(json.dumps(audit, indent=2) + '\n')
    source = dict(original_bam=stamp(original, False), raw_files=[stamp(p, False) for p in sorted(raw.rglob('*.pod5'))],
        models=[stamp(f) for model in [base_model, mod_model] for f in sorted(model.rglob('*')) if f.is_file()],
        dorado_version=version, reference_index=stamp(BASE / 'inputs/hg38_lr_hq.json'),
        command=command, script=script_identity)
    value = dict(status='completed_candidate_not_promoted', sample=args.sample, inputs=source,
        original_primary_records=n_original, original_split_child_records=n_child,
        requested_raw_molecules=len(requested), emitted_primary_records=len(unique),
        requested_molecules_not_emitted=len(requested-unique), molecule_identity_subset_verified=True,
        calling_elapsed_seconds=int(re.search(r'Finished in \(ms\): (\d+)', log).group(1)) / 1000,
        finalized_unix=time.time(), outputs=[stamp(p) for p in [target, Path(str(target)+'.bai'), original_ids, missing, audit_path]],
        recovery=audit, scope='Whole original-library parent molecules, SUP/CpG callset; repeated identical raw molecules counted once',
        originals_modified=False)
    tmp = receipt.with_suffix('.json.tmp'); tmp.write_text(json.dumps(value, indent=2) + '\n'); os.replace(tmp, receipt)
    print(args.sample, 'completed with', len(unique), 'unique molecules;', extra_records, 'identical copies removed', flush=True)

if __name__ == '__main__': main()
