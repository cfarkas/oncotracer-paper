#!/usr/bin/env python3
"""Check the read-to-reference mapping and recovery denominator on synthetic reads."""
import csv
import gzip
import re
import tempfile
from argparse import Namespace
from pathlib import Path

import pysam
from run_rockfish import export_predictions


def main():
    with tempfile.TemporaryDirectory(prefix='rockfish_coordinate_test_') as tmp:
        directory = Path(tmp)
        reference = directory / 'ref.fa'
        reference.write_text('>chrTest\nNNNNNAAAACGTTTACGAAANNNNN\n')
        pysam.faidx(str(reference))
        bam = directory / 'reads.bam'
        header = {'HD': {'VN': '1.6'}, 'SQ': [{'SN': 'chrTest', 'LN': 25}]}
        predictions = []
        cases = [('forward', False, False, False), ('reverse', True, False, False),
                 ('lowq', False, True, False), ('insertion', False, False, True)]
        with pysam.AlignmentFile(bam, 'wb', header=header) as out:
            for rid, reverse, lowq, insertion in cases:
                read = pysam.AlignedSegment()
                read.query_name = rid
                read.query_sequence = 'AAAACCGTTTACGAAA' if insertion else 'AAAACGTTTACGAAA'
                read.flag = 16 if reverse else 0
                read.reference_id = 0
                read.reference_start = 5
                read.mapping_quality = 60
                read.cigar = [(0, 5), (1, 1), (0, 10)] if insertion else [(0, 15)]
                read.query_qualities = pysam.qualitystring_to_array(
                    ('!' if lowq else 'I') * len(read.query_sequence))
                out.write(read)
                for match in re.finditer('CG', read.get_forward_sequence()):
                    predictions.append((rid, match.start(), 0.9))
        predictions.append(('orphan', 3, 0.9))
        path = directory / 'predictions.tsv'
        path.write_text('read_id\tpos\tprob\n' + ''.join(
            f'{read}\t{position}\t{probability}\n' for read, position, probability in predictions))
        args = Namespace(sample='test', bam=bam, reference=reference, mapq=20, baseq=20,
                         exclude_flags=3844, confidence=0.8, keep_database=False)
        result = export_predictions(args, path, directory)
        with gzip.open(directory / 'rockfish_per_read_calls.tsv.gz', 'rt') as handle:
            calls = list(csv.DictReader(handle, delimiter='\t'))
        for rid in ['forward', 'reverse']:
            assert {int(r['canonical_cpg_start_0based']) for r in calls if r['read_id'] == rid} == {9, 15}
        assert result['counts']['distinct_high_confidence_cpg_dyads'] == 2
        assert result['counts']['core_qc_predictions'] == 5
        assert result['counts']['predictions_without_primary_alignment'] == 1
        assert result['exclusion_reason_counts_nonexclusive']['low_or_missing_base_quality'] == 2
        assert result['exclusion_reason_counts_nonexclusive']['no_reference_position'] == 1
    print('PASS: reverse-strand dyad mapping; base-quality and insertion exclusions; '
          'distinct-site counting; orphan prediction audit.')


if __name__ == '__main__':
    main()
