#!/usr/bin/env python3
"""Workbook and evidence-integrity helpers for native Supp1 classifications."""
from __future__ import annotations
import argparse, collections, csv, datetime as dt, hashlib, html, json, sqlite3
from pathlib import Path
from fusion_scoring import POLICY, score_event

PAPER = Path(__file__).resolve().parents[3]
LABELS = ('good_candidate', 'strong_candidate')
COHORT_NAMES = {'ONT': 'ONT', 'FFPE': 'FFPE', 'Illumina_fresh': 'Fresh Illumina'}
GEOMETRY = ('alignment_start_a_1based', 'alignment_end_a_1based',
            'alignment_start_b_1based', 'alignment_end_b_1based',
            'alignment_strand_a', 'alignment_strand_b')

def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()

def verified_rows(path, expected, delimiter=','):
    """Stream and hash the same bytes; reject mutations and incomplete exports."""
    path = Path(path)
    before = path.stat()
    digest, count = hashlib.sha256(), 0
    with path.open('rb') as handle:
        def lines():
            for line in handle:
                digest.update(line)
                yield line.decode('utf-8')
        for row in csv.DictReader(lines(), delimiter=delimiter):
            count += 1
            yield row
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError(f'Input changed during reading: {path}')
    if digest.hexdigest() != expected['sha256']:
        raise ValueError(f'Checksum mismatch: {path}')
    if 'rows' in expected and count != expected['rows']:
        raise ValueError(f'Row count mismatch: {path}')

def same_breakpoint(a, b, window=500):
    """Same pair, chromosomes and sides; bounded combined span on both ends."""
    if any(a[k] != b[k] for k in ('gene_pair', 'chrom_a', 'side_a', 'chrom_b', 'side_b')):
        return False
    for side in 'ab':
        lo = f'breakend_{side}_min_1based'
        hi = f'breakend_{side}_max_1based'
        if max(int(a[hi]), int(b[hi])) - min(int(a[lo]), int(b[lo])) > window:
            return False
    return True

def comparison_groups(candidate, comparisons, window=500):
    others = [r for r in comparisons if r['library_id'] != candidate['library_id']]
    matched = [r for r in others if same_breakpoint(candidate, r, window)]
    split = [r for r in matched if int(r['split_templates']) > 0]
    return {
        'control_breakpoint_any_split': [r for r in split if r['role'] == 'control'],
        'control_breakpoint_supported': [r for r in split if r['role'] == 'control' and r['support_class'] == 'split_read_supported_candidate'],
        'other_library_breakpoint_any_split': split,
        'same_specimen_other_platform_any_split': [r for r in split if candidate.get('specimen_id') and r.get('specimen_id') == candidate['specimen_id'] and r['collection'] != candidate['collection']],
        'other_platform_breakpoint_any_split': [r for r in split if r['collection'] != candidate['collection']],
        'same_gene_pair_control_any_split': [r for r in others if r['gene_pair'] == candidate['gene_pair'] and r['role'] == 'control' and int(r['split_templates']) > 0],
    }

def evidence_summary(rows, candidate):
    split = [r for r in rows if r['evidence_type'] == 'split_read']
    template = lambda r: (r['read_group'], r['read_name'])
    all_templates = {template(r) for r in rows}
    split_templates = {template(r) for r in split}
    pair_templates = {template(r) for r in rows if r['evidence_type'] == 'discordant_pair'}
    for name, observed in [('unique_templates', all_templates), ('split_templates', split_templates), ('discordant_pair_templates', pair_templates)]:
        if len(observed) != int(candidate[name]):
            raise ValueError(f'Evidence/template-count mismatch: {candidate["event_id"]} {name}')
    return {
        'distinct_split_alignment_geometries': len({tuple(r[k] for k in GEOMETRY) for r in split}),
        'minimum_split_mapq': min(min(int(r['mapq_a']), int(r['mapq_b'])) for r in split),
        'minimum_split_anchor_bases': min(min(int(r['anchor_bases_a']), int(r['anchor_bases_b'])) for r in split),
        'junction_sources': ';'.join(sorted({r['junction_source'] for r in split})),
    }

def write_tsv(path, rows, fields=None):
    with Path(path).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or list(rows[0]), delimiter='\t', extrasaction='raise')
        writer.writeheader()
        writer.writerows(rows)

def value_list(rows):
    return '; '.join(f'{r["library_id"]} [split={r["split_templates"]}; {r["event_id"]}]' for r in rows)

def candidate_names(rows, label):
    return '; '.join(f'{r["gene_pair"]} (split={r["split_templates"]}, score={r["score"]})' for r in rows if r['report_label'] == label)

def display_breakpoint(r):
    return ' / '.join(f'chr{r[f"chrom_{s}"]}:{r[f"breakend_{s}_min_1based"]}-{r[f"breakend_{s}_max_1based"]} {r[f"side_{s}"]}' for s in 'ab')

def workbook(path, tables, methods):
    import openpyxl
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    wb = openpyxl.Workbook()
    ws = wb.active; ws.title = 'Read me'
    for key, value in methods.items():
        ws.append([key, json.dumps(value, ensure_ascii=False) if isinstance(value, (dict,list)) else value])
    for title, rows in tables:
        sheet = wb.create_sheet(title)
        if not rows:
            continue
        fields = list(rows[0]);sheet.append(fields)
        for row in rows:
            sheet.append([row[k] for k in fields])
        sheet.freeze_panes = 'C2';sheet.auto_filter.ref = sheet.dimensions
    for sheet in wb:
        sheet.freeze_panes = 'A2' if sheet.title == 'Read me' else 'C2'
        for cell in sheet[1]:
            cell.font = Font(bold=True,color='000000');cell.fill = PatternFill('solid',fgColor='DCE6F1')
        for column in sheet.columns:
            maximum = max((len(str(c.value or '')) for c in column), default=12)
            sheet.column_dimensions[get_column_letter(column[0].column)].width = min(72, max(16, maximum + 2))
            for cell in column:
                cell.alignment = Alignment(vertical='top',wrap_text=True)
                if isinstance(cell.value,str) and cell.value.startswith(('=','+','-','@')):
                    cell.data_type = 's'
    wb.save(path)

def main():
    from fusion_report import report
    report('current')

if __name__=='__main__':main()
