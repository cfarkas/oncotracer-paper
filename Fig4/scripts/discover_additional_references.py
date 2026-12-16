#!/usr/bin/env python3
"""Resume a GEO reference search; candidate records require assay and donor review."""
import argparse
import datetime
import json
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from reference_expansion_common import FIG4, write_json, write_tsv, now

QUERIES = {
    'sorted_blood': '"Homo sapiens"[Organism] AND methylation AND ("sorted cells" OR "purified cells" OR "naive T" OR "memory T" OR "naive B" OR "memory B" OR erythroblast) AND GSE[Entry Type]',
    'brain_single_nucleus': '"Homo sapiens"[Organism] AND ("single nucleus" OR "single cell" OR snmC OR snmCT) AND methylation AND (brain OR cortex OR glia) AND GSE[Entry Type]',
}


def api_error(result):
    return result.get('error') or result.get('ERROR') or result.get('eutilsresult', {}).get('ERROR')


def request(endpoint, params):
    url = 'https://eutils.ncbi.nlm.nih.gov/entrez/eutils/' + endpoint + '?' + urllib.parse.urlencode(params)
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={'User-Agent': 'MethylomeResearchCollection/1.0'})
            with urllib.request.urlopen(req, timeout=40) as response:
                data = response.read(64_000_001)
            if len(data) > 64_000_000:
                raise ValueError('Metadata response exceeds 64 MB; reduce the batch size')
            if params.get('retmode') == 'xml':
                return data.decode()
            result = json.loads(data)
            error = api_error(result)
            # Oversized JSON needs smaller requests, rather than identical retries.
            if error and 'max size' not in str(error).lower():
                raise ValueError(str(error))
            time.sleep(.4)
            return result
        except Exception:
            if attempt == 3:
                raise
            time.sleep(min(10, 2 ** attempt))


def xml_record(data, uid):
    root = ET.fromstring(data)
    for doc in root.findall('.//DocSum'):
        if doc.findtext('Id') == uid:
            return {item.get('Name'): item.text or '' for item in doc.findall('Item')}
    raise ValueError('Single-record XML response is missing the requested identifier')


def summaries(ids, folder, label, events, errors):
    """Reuse saved successes; split oversized batches and recover individual failures."""
    path = folder / ('summary_' + label + '.json')
    try:
        result = json.loads(path.read_text()) if path.exists() else request('esummary.fcgi', dict(db='gds', id=','.join(ids), retmode='json'))
        write_json(path, result)
        block = result.get('result', {})
        found = {uid: block[uid] for uid in ids if uid in block and not block[uid].get('error')}
        missing = [uid for uid in ids if uid not in found]
        if not missing:
            return found
        if len(ids) > 1:
            events.append(dict(batch=label, action='split_batch', reason=api_error(result) or 'Missing summary identifiers', missing=len(missing)))
            if len(missing) == 1:
                found.update(summaries(missing, folder, label + '_missing', events, errors))
            else:
                middle = len(missing) // 2
                for suffix, subset in [('a', missing[:middle]), ('b', missing[middle:])]:
                    found.update(summaries(subset, folder, label + '_' + suffix, events, errors))
            return found
        # The NCBI JSON converter can reject even one very large single-cell study.
        xml_path = folder / ('summary_' + label + '.xml')
        data = xml_path.read_text() if xml_path.exists() else request('esummary.fcgi', dict(db='gds', id=ids[0], retmode='xml'))
        xml_path.write_text(data)
        found[ids[0]] = xml_record(data, ids[0])
        events.append(dict(batch=label, action='single_record_xml', uid=ids[0]))
        return found
    except Exception as exc:
        errors.append(dict(batch=label, uids=ids, error=str(exc)))
        return {}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--max-records-per-query', type=int, default=400)
    ap.add_argument('--refresh', action='store_true', help='Start a new snapshot instead of resuming the latest search')
    args = ap.parse_args()
    if args.max_records_per_query < 1:
        ap.error('Positive record count required')
    root = FIG4 / 'download_recovery_20261124'
    existing = sorted(root.glob('discovery_*'))
    folder = existing[-1] if existing and not args.refresh else root / ('discovery_' + datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    folder.mkdir(parents=True, exist_ok=True)
    ids, errors, queries, events = set(), [], [], []
    for name, query in QUERIES.items():
        try:
            path = folder / (name + '.json')
            result = json.loads(path.read_text()) if path.exists() else request('esearch.fcgi', dict(db='gds', term=query, retmode='json', retmax=args.max_records_per_query))
            block = result['esearchresult']
            write_json(path, result)
            ids.update(block['idlist'])
            queries.append(dict(name=name, query=query, total_matches=int(block['count']), retrieved=len(block['idlist']), truncated=int(block['count']) > len(block['idlist'])))
        except Exception as exc:
            errors.append(dict(query=name, error=str(exc)))
    records = {}
    ids = sorted(ids)
    for start in range(0, len(ids), 40):
        records.update(summaries(ids[start:start+40], folder, str(start), events, errors))
    rows = []
    for uid, r in sorted(records.items()):
        accession = r.get('accession') or r.get('Accession')
        if not accession:
            errors.append(dict(uid=uid, error='No GEO accession in summary'))
            continue
        rows.append(dict(accession=accession, title=r.get('title'), repository_samples=r.get('n_samples'), summary=r.get('summary'),
                         status='unreviewed; not queued or fitted', source_url='https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=' + accession))
    import csv
    with (folder / 'GEO_candidates.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['accession', 'title', 'repository_samples', 'summary', 'status', 'source_url'])
        writer.writeheader()
        writer.writerows(rows)
    write_json(folder / 'discovery.json', dict(created_at=now(), queries=queries, unique_requested_identifiers=len(ids), records=len(rows),
        errors=errors, recovery_events=events, missing_identifiers=sorted(set(ids)-set(records)),
        complete=len(rows)==len(ids) and not errors,
        curation='Only reviewed sources enter prepare --collection additional. Related accessions, repeated donors and non-methylation assays must be excluded or grouped.'))
    print('Saved', len(rows), 'of', len(ids), 'candidate GEO records to', folder, '; unresolved errors:', len(errors), flush=True)
    if errors:
        print('Run discover again to resume unresolved requests; saved successful metadata are retained.', flush=True)
    if not rows and errors:
        raise SystemExit(2)

if __name__ == '__main__':
    main()
