#!/usr/bin/env python3
"""Native MARLIN coordinate join and coverage-weighted strand aggregation.

Matches MARLIN_realtime/2_process_pileup.R: exact chromosome/start joins,
one beta per probe ID, summing modified/valid counts across both strands.
"""
import argparse, gzip, math
from collections import defaultdict


def open_text(path):
    return gzip.open(path, 'rt') if str(path).endswith('.gz') else open(path)


def chrom_key(chrom):
    chrom = str(chrom).removeprefix('chr')
    return 'MT' if chrom == 'M' else chrom


def convert(mode, input_file, probes_file, output_file):
    probes = {}
    coordinates = defaultdict(list)
    seen = set()
    with open_text(probes_file) as handle:
        for line in handle:
            if not line.strip() or line.startswith('#'): continue
            chrom, start, end, probe = line.rstrip().split('\t')[:4]
            start, end = int(start), int(end)
            key = (chrom_key(chrom), start)
            if (key, probe) in seen: raise ValueError('Duplicate probe-coordinate annotation')
            seen.add((key, probe))
            if probe not in probes:
                probes[probe] = [chrom, start, end, 0., 0.]
            else:
                row = probes[probe]
                if chrom_key(row[0]) != key[0]: raise ValueError('Probe maps to multiple chromosomes')
                row[1], row[2] = min(row[1], start), max(row[2], end)
            coordinates[key].append(probe)
    beta_by_probe = {}
    n_rows = n_matched = 0
    with open_text(input_file) as handle:
        for line in handle:
            if not line.strip() or line.startswith(('#', 'track', 'browser')): continue
            fields = line.rstrip().split('\t')
            if mode == 'marlin_bed':
                if len(fields) < 5: raise ValueError('Malformed MARLIN BED')
                probe = fields[4]
                if probe in beta_by_probe: raise ValueError('Duplicate probe ID in MARLIN BED: '+probe)
                value = fields[3]
                beta = float(value) if value not in ('NA', '.', '', 'nan', 'NaN') else None
                if beta is not None and (not math.isfinite(beta) or not 0 <= beta <= 1): raise ValueError('Invalid beta')
                beta_by_probe[probe] = beta
            else:
                if len(fields) < 12: raise ValueError('Expected native modkit bedMethyl columns')
                key = (chrom_key(fields[0]), int(fields[1]))
                valid, modified = float(fields[9]), float(fields[11])
                if not all(map(math.isfinite, (valid, modified))) or not 0 <= modified <= valid: raise ValueError('Invalid modkit coverage')
                hits = coordinates.get(key, [])
                n_rows += 1
                n_matched += bool(hits)
                for probe in hits:
                    probes[probe][3] += modified
                    probes[probe][4] += valid
    covered = 0
    with open(output_file, 'w') as out:
        for probe, (chrom, start, end, modified, valid) in probes.items():
            beta = beta_by_probe.get(probe) if mode == 'marlin_bed' else modified / valid if valid else None
            value = 'NA' if beta is None else format(beta, '.17g')
            covered += beta is not None
            out.write(f'{chrom}\t{start}\t{end}\t{value}\t{probe}\n')
    print(f'Input rows: {n_rows}; exact coordinate matches: {n_matched}; unique covered probes: {covered}; unique total probes: {len(probes)}', flush=True)
    if not covered: raise ValueError('No covered MARLIN probes')
    return covered


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', required=True, choices=['pileup', 'bedmethyl', 'marlin_bed'])
    for flag in ['input', 'probes', 'output']: parser.add_argument('--'+flag, required=True)
    args = parser.parse_args()
    convert(args.mode, args.input, args.probes, args.output)

if __name__ == '__main__': main()
