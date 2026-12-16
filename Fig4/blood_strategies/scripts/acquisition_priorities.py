#!/usr/bin/env python
"""Targeted reference acquisition for failing blood/marrow cell types.

Ranks cell types by reference support (studies, donors) and benchmark error, lists candidate GEO series
from the blood collection catalog (read-only), and writes a series request for the existing collector
(scripts/gather_blood_methylomes.py --series-file).  --download starts that collector only when no
collector or download manager is running (Fig4/commands.txt: never run two collectors at once).
New studies must be curated and audited before training; one study per class is reserved for evaluation
whenever two or more new studies exist.
"""
import argparse
import sqlite3
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import core  # noqa: E402

CATALOG = core.FIG4 / 'blood_menet' / 'collection.sqlite'
COLLECTOR = core.FIG4 / 'scripts' / 'gather_blood_methylomes.py'
ACTIVE_PATTERNS = ('gather_blood_methylomes', 'methylome_download_manager', 'download_reference_expansion',
                   'download_malignant_collection', 'menet_download_training')
# Screened candidates: accession -> (target classes, assay note, recommended use)
CANDIDATES = {
    'GSE128267': (['Erythroid progenitor'], 'ERRBS, sorted erythropoiesis stages', 'training: second erythroid study enables leave-one-study-out evaluation'),
    'GSE59858': (['Memory CD4 T cell', 'Naive CD4 T cell'], 'sorted CD4 memory/naive subsets', 'training'),
    'GSE286948': (['Regulatory T cell'], 'sorted regulatory T cells', 'reserved evaluation if a second Treg study is admitted; otherwise training'),
    'GSE104579': (['Megakaryocyte', 'HSC/MPP'], 'label review required', 'curation required before assignment'),
    'GSE70519': (['Eosinophil', 'Basophil'], 'hydroxymethylation assay: chemistry differs from 5mC references', 'not suitable without chemistry-matched calls'),
    'GSE125499': (['Naive B cell', 'Memory B cell'], 'CLL study; only labelled healthy B-cell controls are usable', 'curation required (healthy controls only)'),
    'GSE66121': (['Naive B cell', 'Memory B cell'], 'CLL study; only labelled healthy B-cell controls are usable', 'curation required (healthy controls only)'),
}
KEYWORDS = {
    'Erythroid progenitor': ['erythro', 'erythroid'], 'Megakaryocyte': ['megakaryo', 'platelet'],
    'Basophil': ['basophil'], 'Eosinophil': ['eosinophil'], 'HSC/MPP': ['hematopoietic stem', 'hspc', 'cd34'],
    'Lymphoid progenitor': ['lymphoid progenitor', 'clp'], 'Myeloid progenitor': ['myeloid progenitor', 'cmp', 'gmp'],
    'Regulatory T cell': ['regulatory t', 'treg'], 'Memory CD4 T cell': ['cd4 t cell memory', 'memory cd4'],
    'Naive B cell': ['naive b', 'naïve b'], 'Memory B cell': ['memory b'],
}
EXCLUDE = ['leukemia', 'lymphoma', 'cancer', 'tumor', 'mouse', 'murine', 'cell line', 'cord blood', 'whole blood', 'pbmc']


def active_collectors():
    lines = subprocess.run(['ps', '-eo', 'pid,args'], capture_output=True, text=True, check=True).stdout.splitlines()[1:]
    return [line.strip()[:160] for line in lines if any(p in line for p in ACTIVE_PATTERNS) and 'acquisition_priorities' not in line]


def support_table(ref, classes):
    usable = core.eligible(ref)
    rows = []
    for c in classes:
        ids = np.flatnonzero(usable & (ref['fine'] == c))
        folds = sorted(set(ref['fold'][ids][ref['role'][ids] == 'train']))
        represented = sum(1 for f in range(3) if np.any((ref['fine'] == c) & usable & (ref['fold'] != f)))
        rows.append(dict(cell_type=c, studies=len(set(ref['study'][ids])), profiles=len(ids), groups=len(set(ref['group'][ids])),
                         study_list=','.join(sorted(set(ref['study'][ids]))), outer_folds_with_test_profiles=len(folds),
                         outer_folds_representable=represented))
    return pd.DataFrame(rows)


def benchmark_errors(run):
    path = run / 'source_data' / 'per_type.tsv'
    if not path.exists():
        return None
    t = pd.read_csv(path, sep='\t')
    t = t[(t.regime == 'read') & (t.partition == 'outer_pooled')]
    return t.pivot_table(index='cell_type', columns='method', values=['positive_MAE_pp', 'absent_FPR_pct'])


def catalog_candidates(classes):
    con = sqlite3.connect(f'file:{CATALOG}?mode=ro', uri=True)
    series = pd.read_sql_query('SELECT accession, title, sample_count, status FROM series', con)
    files = pd.read_sql_query('SELECT accession, status, COUNT(*) AS n, SUM(COALESCE(expected_bytes, 0)) AS expected_bytes, '
                              'SUM(COALESCE(bytes, 0)) AS bytes FROM files GROUP BY accession, status', con)
    con.close()
    status = files.groupby('accession').apply(lambda g: '; '.join(f'{s}:{n}' for s, n in zip(g.status, g.n)), include_groups=False)
    rows = []
    for _, s in series.iterrows():
        title = str(s.title).lower()
        curated = s.accession in CANDIDATES
        hits = [c for c, words in KEYWORDS.items() if any(w in title for w in words)]
        if not curated and (not hits or any(w in title for w in EXCLUDE)):
            continue
        targets, assay, use = CANDIDATES.get(s.accession, (hits, 'keyword match: label review required', 'screen'))
        f = files[files.accession == s.accession]
        rows.append(dict(accession=s.accession, title=s.title, samples=s.sample_count, series_status=s.status,
                         target_cell_types=', '.join(targets), assay_note=assay, recommended_use=use, curated=curated,
                         file_status=status.get(s.accession, ''), deferred_files=int(f[f.status == 'budget_deferred'].n.sum()),
                         downloaded_files=int(f[f.status == 'downloaded'].n.sum()),
                         downloaded_GB=round(float(f[f.status == 'downloaded'].bytes.sum()) / 1e9, 2)))
    return pd.DataFrame(rows).sort_values(['curated', 'deferred_files'], ascending=[False, False])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--run', type=Path, default=core.FIG4 / 'blood_strategies' / 'run_20261128')
    parser.add_argument('--output', type=Path, default=core.FIG4 / 'blood_strategies' / 'acquisition')
    parser.add_argument('--download', action='store_true', help='start the blood collector for requested series (only if idle)')
    parser.add_argument('--max-bytes', type=int, default=None, help='payload ceiling passed to the collector')
    args = parser.parse_args()
    ref = core.load_references()
    classes = core.class_list(ref)
    support = support_table(ref, classes)
    errors = benchmark_errors(args.run.resolve())
    if errors is not None:
        for method in ('NNLS_same_pool', 'BRM'):
            if ('positive_MAE_pp', method) in errors.columns:
                support[f'outer_positive_MAE_pp_{method}'] = support.cell_type.map(errors[('positive_MAE_pp', method)])
                support[f'outer_absent_FPR_pct_{method}'] = support.cell_type.map(errors[('absent_FPR_pct', method)])
    # Priority: single-study classes cannot be represented when their study is held out; then error.
    error = support.filter(like='outer_positive_MAE_pp_NNLS_same_pool').iloc[:, 0] if errors is not None else 0
    support['priority_score'] = (2.0 / support.studies) + (3 - support.outer_folds_representable) / 3 + np.nan_to_num(error) / 100
    support = support.sort_values('priority_score', ascending=False)
    candidates = catalog_candidates(classes)
    args.output.mkdir(parents=True, exist_ok=True)
    support.to_csv(args.output / 'class_priorities.tsv', sep='\t', index=False, float_format='%.4g')
    candidates.to_csv(args.output / 'candidate_series.tsv', sep='\t', index=False)
    request = candidates[candidates.curated & (candidates.deferred_files > 0)
                         & ~candidates.recommended_use.str.startswith('not suitable')].accession.tolist()
    (args.output / 'series_request.txt').write_text('\n'.join(request) + '\n')
    active = active_collectors()
    print(support[['cell_type', 'studies', 'groups', 'outer_folds_representable', 'priority_score']].to_string(index=False))
    print('\nRequested deferred series:', ', '.join(request) or 'none')
    command = [sys.executable, str(COLLECTOR), '--series-file', str(args.output / 'series_request.txt')]
    if args.max_bytes:
        command += ['--max-bytes', str(args.max_bytes)]
    core.write_json(args.output / 'acquisition_request.json', dict(
        created_at=core.now(), requested_series=request, collector_command=command, active_collectors_at_creation=active,
        catalog=str(CATALOG), rule='New studies require label/donor curation and audit before training; '
                                   'when a class gains two or more new studies, one is reserved for independent evaluation.'))
    if args.download:
        if active:
            print('\nRefusing to download: collectors are active:\n  ' + '\n  '.join(active))
            return 3
        if not request:
            print('Nothing to download.')
            return 0
        print('Starting collector:', ' '.join(command))
        return subprocess.run(command, check=False).returncode
    print('\nTo download when no collector is active:\n  ' + ' '.join(command))
    return 0


if __name__ == '__main__':
    sys.exit(main())
