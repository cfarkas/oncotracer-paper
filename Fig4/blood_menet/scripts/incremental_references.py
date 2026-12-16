"""Audited append-only reference snapshots; downloads are not admission."""
import collections
import hashlib
import json
import sqlite3
import shutil
from pathlib import Path
import numpy as np
from refined_common import ROOT, load_npz, now, stamp, verify, write_json, write_tsv

SEED = ROOT / 'blood_menet/fine_reference_expansion_20261125'
BASE = ROOT / 'blood_menet/retrained_20261123'
REGISTRY = ROOT / 'blood_menet/reference_registry'
COMPLETE = {'downloaded', 'archived', 'reused_existing', 'reused_original'}
COLLECTIONS = {
    'blood': ROOT / 'blood_menet',
    'malignant': ROOT / 'blood_menet/malignant_20261122',
    'normal_blood': ROOT / 'reference_expansion_20261123/normal_blood',
    'brain': ROOT / 'reference_expansion_20261123/brain',
    'additional': ROOT / 'reference_expansion_20261123/additional',
}
FIELDS = ['id', 'broad', 'fine', 'study', 'group', 'fold', 'role', 'kind']
CHECKS = ['cell_labels', 'donor_identity', 'publication_overlap', 'genome_mapping',
          'assay_qc', 'normal_primary_cells', 'technical_replicates']


def catalog():
    """Read live catalogs in read-only transactions without changing transfers."""
    rows = []
    for name, folder in COLLECTIONS.items():
        path = folder / 'collection.sqlite'
        if not path.exists():
            continue
        with sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True) as db:
            db.row_factory = sqlite3.Row
            allowed = None
            if name == 'blood':
                r = db.execute("SELECT value FROM settings WHERE name='allowed_series'").fetchone()
                if r:
                    allowed = set(json.loads(r[0]))
            for r in db.execute('SELECT accession,url,destination,status,bytes,sha256 FROM files'):
                if allowed is not None and r['accession'] not in allowed:
                    continue
                rows.append(dict(collection=name, study=r['accession'], url=r['url'],
                                 path=r['destination'], status=r['status'],
                                 bytes=int(r['bytes'] or 0), sha256=r['sha256'] or ''))
    path = ROOT / 'blood_menet/reference_correction_20261124/raw_data/erythroid_download_manifest.json'
    if path.exists():
        for r in json.loads(path.read_text()).get('files', []):
            f = r.get('file', {})
            status = r.get('status', '')
            if status == 'verified_existing' and f.get('sha256'):
                status = 'downloaded'
            rows.append(dict(collection='erythroid', study=r.get('study', r.get('accession', '')),
                             url=r.get('url', ''), path=f.get('path', r.get('path', '')),
                             status=status, bytes=int(f.get('bytes', r.get('bytes', 0))),
                             sha256=f.get('sha256', r.get('sha256', ''))))
    return rows


def profile_digest(beta, observations):
    h = hashlib.sha256()
    h.update(np.nan_to_num(beta, nan=-1).astype('<f4').tobytes())
    h.update(observations.astype('<f4').tobytes())
    return h.hexdigest()


def validate_matrix(ref, allow_filtered_counts=False):
    required = {'features', 'beta', 'observations', *FIELDS}
    if not required <= set(ref):
        raise ValueError('Missing matrix keys: ' + str(required - set(ref)))
    b, n = ref['beta'], ref['observations']
    if b.ndim != 2 or b.shape != n.shape or b.shape[1] != len(ref['features']):
        raise ValueError('Reference dimensions differ')
    if any(ref[k].ndim != 1 or len(ref[k]) != len(b) for k in FIELDS):
        raise ValueError('Reference metadata dimensions differ')
    if len(set(ref['id'])) != len(b) or len(set(ref['features'])) != b.shape[1]:
        raise ValueError('Duplicated profile IDs or features')
    if not np.isfinite(n).all() or (n < 0).any() or np.isinf(b).any():
        raise ValueError('Invalid observations or methylation')
    if (np.any(np.isfinite(b) & (n <= 0)) or
            (not allow_filtered_counts and np.any(~np.isfinite(b) & (n > 0)))):
        raise ValueError('Missingness must agree with observed counts')
    if ((b[np.isfinite(b)] < 0) | (b[np.isfinite(b)] > 1)).any():
        raise ValueError('Methylation outside [0,1]')


def protected_studies(ref):
    return set(map(str, ref['study'])) | {'GSE166844', 'GSE103541', 'GSE68456', 'GSE35069'}


def validate_bundle(path, base, downloads, admitted_studies, seen_ids, seen_groups, seen_profiles):
    info = json.loads(Path(path).read_text())
    if (info.get('schema_version') != 1 or info.get('status') != 'ready'
            or info.get('domain') != 'blood' or info.get('assembly') != 'hg38'):
        raise ValueError('Ready bundles require schema 1, blood domain and hg38: ' + str(path))
    review = info.get('review', {})
    if not review.get('reviewer') or not review.get('date') or not review.get('evidence'):
        raise ValueError('Review needs reviewer, date and evidence')
    if any(review.get(k) is not True for k in CHECKS):
        raise ValueError('Reference admission review is incomplete')
    verify(info['matrix'])
    for item in review['evidence']:
        verify(item)
    verified = {(r['url'], r['sha256']) for r in downloads if r['status'] in COMPLETE}
    if not info.get('sources') or any((s['url'], s['sha256']) not in verified for s in info['sources']):
        raise ValueError('A bundle source is not a completed, verified download')
    ref = load_npz(info['matrix']['path'])
    validate_matrix(ref)
    if not np.array_equal(ref['features'], base['features']):
        raise ValueError('Bundle features differ from fixed hg38 region order')
    labels = set(base['fine'][base['fine'] != ''])
    if set(ref['fine']) - labels or (ref['fine'] == '').any():
        raise ValueError('Unknown or missing fine label; new taxonomy needs a new benchmark')
    parents = {str(f): str(b) for f, b in zip(base['fine'], base['broad']) if f}
    if any(parents[str(f)] != str(b) for f, b in zip(ref['fine'], ref['broad'])):
        raise ValueError('Fine labels have inconsistent broad parents')
    studies = set(map(str, ref['study']))
    families = set(info.get('publication_family_studies', []))
    source_studies = {r['study'] for r in downloads
                      if (r['url'], r['sha256']) in {(x['url'], x['sha256']) for x in info['sources']}}
    if not source_studies <= families:
        raise ValueError('Source accession is outside the reviewed publication family')
    if not studies or not studies <= families or families & admitted_studies:
        raise ValueError('Publication family overlaps existing/reserved data, or is unspecified')
    if set(ref['id']) & seen_ids or set(ref['group']) & seen_groups:
        raise ValueError('Sample or donor group overlaps an existing reference')
    if any(not str(g).startswith(str(s) + ':') or str(g) == str(s) + ':'
           for g, s in zip(ref['group'], ref['study'])):
        raise ValueError('Every donor group needs a stable study:donor identifier')
    if not (ref['role'] == 'auxiliary_fine_reference').all() or not (ref['fold'].astype(int) == -2).all():
        raise ValueError('New bundles must be fitting-only; held-out samples stay frozen')
    hashes = [profile_digest(b, n) for b, n in zip(ref['beta'], ref['observations'])]
    if len(set(hashes)) != len(hashes) or set(hashes) & seen_profiles:
        raise ValueError('Duplicated methylation profile, possibly renamed or republished')
    return ref, info, hashes


def prepare(output, registry=REGISTRY):
    """Freeze admitted bundles; rerunning never mutates an existing snapshot."""
    output, registry = Path(output).resolve(), Path(registry).resolve()
    receipt = output / 'provenance/incremental_reference_preparation.json'
    if receipt.exists():
        data = json.loads(receipt.read_text())
        for s in data['inputs'] + data['outputs']:
            verify(s)
        return data
    for d in ['inputs', 'provenance', 'source_data', 'logs', 'models', 'figures']:
        (output / d).mkdir(parents=True, exist_ok=True)
    print('[reference] Verifying seed checksums and frozen donor split',flush=True)
    seed_receipt = SEED / 'provenance/fine_reference_preparation.json'
    for r in json.loads(seed_receipt.read_text())['outputs']:
        verify(r)
    print('[reference] Loading the prepared seed matrix',flush=True)
    ref = load_npz(SEED / 'inputs/references.npz')
    # The frozen Farlik matrix retains positive pre-QC counts for excluded beta
    # values. Preserve that historical input exactly; new bundles use strict masks.
    validate_matrix(ref, allow_filtered_counts=True)
    base_length = len(ref['id'])
    inputs = [stamp(seed_receipt), stamp(SEED / 'inputs/references.npz'), stamp(BASE / 'inputs/patients.npz')]
    print('[reference] Scanning all download collection catalogs',flush=True)
    downloads = catalog()
    print(f'[reference] {len(downloads):,} catalog entries; checking new ready bundles',flush=True)
    rows, bundles = [], []
    studies = protected_studies(ref)
    seen_ids, seen_groups = set(ref['id']), set(ref['group'])
    seen_profiles = {profile_digest(b, n) for b, n in zip(ref['beta'], ref['observations'])}
    seed_studies = set(map(str, ref['study']))
    source_keys = set()
    for path in sorted(registry.glob('*.json')):
        print('[reference] Inspecting bundle '+path.name,flush=True)
        info = json.loads(path.read_text())
        if info.get('status') != 'ready':
            rows.append(dict(bundle=str(path), status='pending_review', profiles=0))
            continue
        extra, info, hashes = validate_bundle(path, ref, downloads, studies, seen_ids, seen_groups, seen_profiles)
        for key in ['beta', 'observations', *FIELDS]:
            ref[key] = np.concatenate([ref[key], extra[key]])
        studies.update(info['publication_family_studies'])
        seen_ids.update(extra['id']); seen_groups.update(extra['group']); seen_profiles.update(hashes)
        source_keys.update((s['url'], s['sha256']) for s in info['sources'])
        frozen = output / 'provenance/registry' / (stamp(path)['sha256'] + '.json')
        frozen.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, frozen)
        inputs.extend([stamp(frozen), info['matrix'], *info['review']['evidence']])
        bundles.append(str(path))
        rows.append(dict(bundle=str(path), status='admitted', profiles=len(extra['id'])))
    for r in downloads:
        if r['status'] not in COMPLETE:
            reason = 'download_incomplete'
        elif (r['url'], r['sha256']) in source_keys:
            reason = 'source_for_admitted_bundle'
        elif r['study'] in seed_studies:
            reason = 'seed_study_object; see profile-level admission, not all files used'
        elif r['collection'] == 'brain':
            reason = 'CNS_reference; separate model required'
        else:
            reason = 'awaiting_labeled_reference_preparation_and_review'
        r['training_status'] = reason
    write_tsv(output / 'inputs/download_inventory.tsv', downloads)
    write_tsv(output / 'inputs/bundle_inventory.tsv', rows, fields=['bundle', 'status', 'profiles'])
    print('[reference] Writing the immutable reference and admission snapshot',flush=True)
    target = output / 'inputs/references.npz'
    temporary = target.with_suffix('.preparing.npz')
    if len(ref['id']) == base_length:
        shutil.copy2(SEED / 'inputs/references.npz', temporary)
    else:
        np.savez_compressed(temporary, **ref)
    temporary.replace(target)
    write_tsv(output / 'inputs/reference_profiles.tsv',
              [{k: str(ref[k][i]) for k in FIELDS} for i in range(len(ref['id']))])
    fitting = np.isin(ref['role'], ['train', 'auxiliary_fine_reference']) & (ref['fine'] != '')
    data = dict(created_at=now(), registry=str(registry), inputs=inputs,
                outputs=[stamp(output / 'inputs' / name) for name in
                         ['references.npz', 'reference_profiles.tsv', 'download_inventory.tsv', 'bundle_inventory.tsv']],
                fitting_profiles=int(fitting.sum()), fitting_studies=sorted(set(map(str, ref['study'][fitting]))),
                fine_types=sorted(set(map(str, ref['fine'][fitting]))),
                added_profiles=len(ref['id']) - base_length, admitted_bundles=bundles,
                download_objects=len(downloads), all_downloaded_objects_are_training_data=False,
                pending_by_reason=dict(collections.Counter(r['training_status'] for r in downloads)),
                original_evaluation_unchanged=True, CNS_retrained=False,
                scope='Normal blood/marrow; previously examined study/donor development folds')
    write_json(receipt, data)
    return data


def archive_code(output, dependencies):
    """Keep exact fitting code even when the live workflow later changes."""
    records = []
    for item in dependencies:
        source = Path(item['path'])
        if source.suffix != '.py':
            continue
        verify(item)
        destination = Path(output)/'provenance/code'/item['sha256']/source.name
        destination.parent.mkdir(parents=True,exist_ok=True)
        if not destination.exists():
            shutil.copy2(source,destination)
        archived = stamp(destination)
        if archived['sha256'] != item['sha256']:
            raise ValueError('Archived fitting code differs')
        records.append(dict(original_path=str(source),**archived))
    return records
