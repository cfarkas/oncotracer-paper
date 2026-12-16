"""Recover Tian adult brain ALLC counts from the same cell's public GEO deposit."""
import concurrent.futures
import csv
import fcntl
import gzip
import hashlib
import io
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

PARENT = 'GSE215353'
FILE_NAME = re.compile(r'(GSM[0-9]+)_(HBA_[A-Za-z0-9_.-]+)\.allc\.tsv\.gz')
INDEX = 'geo_allc_index.json'


def listing(series):
    url = f'https://ftp.ncbi.nlm.nih.gov/geo/series/{series[:-3]}nnn/{series}/suppl/filelist.txt'
    request = urllib.request.Request(url, headers={'User-Agent': 'MethylomeResearchCollection/1.0'})
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            data = response.read(16 * 1024**2 + 1)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return b'', url
        raise
    if len(data) > 16 * 1024**2 or not data.startswith(b'#Archive/File\tName\t'):
        raise ValueError('Unexpected GEO file listing: ' + url)
    return data, url


def index_path(base):
    return base / 'recovery' / INDEX


def build_index(base, manifest, stop=None):
    """Read author-linked child series, caching successful listings and exact cell matches."""
    base = Path(base)
    source = base.parent / 'discovery/tian_geo.txt'
    children = sorted(set(re.findall(r'^!Series_overall_design = (GSE\d+)\s', source.read_text(), re.M)))
    if not children:
        raise ValueError('Missing child series in the archived GSE215353 GEO record')
    cells = {e['sample'] for e in manifest['files'] if e.get('kind') == 'NEMO_ALLC' and e['accession'] == PARENT}
    identity = hashlib.sha256(('\n'.join(sorted(cells))+'\n'+'\n'.join(children)).encode()).hexdigest()
    path = index_path(base)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix('.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        index = json.loads(path.read_text()) if path.is_file() else {}
        if index.get('selection') != identity:
            index = dict(selection=identity, parent=PARENT, series={}, matches={}, errors={})
        pending = [s for s in children if s not in index['series']
                   and index['errors'].get(s, {}).get('retry_at', 0) <= time.time()]
        if not pending:
            return

        def read(series):
            if stop is not None and stop.is_set():
                return series, None, None
            try:
                data, url = listing(series)
                found = {}
                for row in csv.DictReader(io.StringIO(data.decode('utf-8')), delimiter='\t'):
                    if row['#Archive/File'] != 'File':
                        continue
                    m = FILE_NAME.fullmatch(row['Name'])
                    if m and m[2] in cells:
                        value = [m[1], int(row['Size'])]
                        if m[2] in found and found[m[2]] != value:
                            raise ValueError('Conflicting sample records in ' + url)
                        found[m[2]] = value
                return series, (hashlib.sha256(data).hexdigest(), found), None
            except (OSError, ValueError, KeyError) as exc:
                return series, None, str(exc)

        def save():
            temp = path.with_name(path.name + '.' + str(os.getpid()) + '.tmp')
            temp.write_text(json.dumps(index, separators=(',', ':')) + '\n')
            temp.replace(path)

        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            for i, (series, result, error) in enumerate(pool.map(read, pending), 1):
                if error:
                    index['errors'][series] = dict(error=error, retry_at=time.time() + 900)
                elif result is not None:
                    digest, found = result
                    index['series'][series] = digest
                    index['errors'].pop(series, None)
                    for cell, (gsm, size) in found.items():
                        current = index['matches'].get(cell)
                        if current is None:
                            index['matches'][cell] = [series, gsm, size]
                        elif current and current[1:] != [gsm, size]:
                            index['matches'][cell] = []  # Conflicting biological identities are ineligible.
                if i % 12 == 0:
                    save()
        save()


def choices(base, db):
    path = index_path(base)
    if not path.is_file():
        return []
    index = json.loads(path.read_text())
    rows = db.execute("""SELECT * FROM files WHERE accession=? AND status='source_unavailable'
                         AND error LIKE '%403%' AND reserved_bytes=0""", (PARENT,))
    result = []
    for row in rows:
        match = index['matches'].get(row['sample'])
        if not match:
            continue
        series, gsm, size = match
        name = f"{gsm}_{row['sample']}.allc.tsv.gz"
        if (series not in index['series'] or not re.fullmatch(r'GSE\d+', series)
                or not FILE_NAME.fullmatch(name) or not (0 < size <= row['expected_bytes'])):
            continue
        original = Path(row['destination'])
        partial = Path(str(original) + '.part')
        if original.exists() or (partial.exists() and partial.stat().st_size):
            continue
        result.append((row, series, gsm, size, name, index['series'][series]))
    return result


def active_entries(db):
    if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='geo_allc_sources'").fetchone():
        return []
    return [json.loads(row[0]) for row in db.execute('SELECT entry_json FROM geo_allc_sources')]


def activate(base, db, manifest, destination):
    """Caller owns the collector lock. Register each alternate and retire its failed transfer atomically."""
    originals = {e['url']: e for e in manifest['files'] if e.get('kind') == 'NEMO_ALLC'}
    db.execute('BEGIN IMMEDIATE')
    db.execute('''CREATE TABLE IF NOT EXISTS geo_allc_sources
                  (original_url TEXT PRIMARY KEY, geo_url TEXT UNIQUE NOT NULL, entry_json TEXT NOT NULL)''')
    for row, series, gsm, size, name, listing_sha in choices(base, db):
        original = originals.get(row['url'])
        if not original or original['sample'] != row['sample']:
            continue
        geo_url = f'https://ftp.ncbi.nlm.nih.gov/geo/samples/{gsm[:-3]}nnn/{gsm}/suppl/{name}'
        rel = Path('GEO') / PARENT / series / name
        dest = (destination / rel).resolve()
        if not dest.is_relative_to(destination.resolve()):
            raise ValueError('GEO alternative escapes the collection directory')
        annotations = dict(original['annotations'], geo_series=series, geo_sample=gsm,
                           original_archive=original['url'], geo_listing_sha256=listing_sha)
        entry = dict(original, kind='GEO_ALLC', url=geo_url, expected_bytes=size, publisher_md5='',
                     relative_path=str(rel), annotations=annotations)
        db.execute('INSERT INTO geo_allc_sources VALUES(?,?,?)', (row['url'], geo_url, json.dumps(entry)))
        db.execute('''INSERT INTO files(url,accession,sample,title,annotations,assay,priority,destination,
                      expected_bytes,reserved_bytes,status,error) VALUES(?,?,?,?,?,?,?,?,?,0,'queued','')''',
                   (geo_url, PARENT, row['sample'], row['title'], json.dumps(annotations), row['assay'],
                    row['priority'], str(dest), size))
        db.execute("UPDATE files SET status='alternate_selected' WHERE url=?", (row['url'],))
    return active_entries(db)


def check_allc(path):
    """Check genomic coordinate and methylated/total count fields in the GEO gzip payload."""
    with gzip.open(path, 'rt', encoding='ascii') as handle:
        for _ in range(8):
            line = handle.readline(4097)
            if not line:
                if _ == 0:
                    raise ValueError('Empty GEO ALLC count file')
                break
            fields = line.rstrip('\r\n').split('\t')
            if (len(line) > 4096 or len(fields) < 6 or not fields[0] or int(fields[1]) <= 0
                    or fields[2] not in ('+', '-') or not re.fullmatch(r'[ACGTN]+', fields[3])
                    or not 0 <= int(fields[4]) <= int(fields[5])):
                raise ValueError('Invalid GEO ALLC coordinate or methylation counts')
