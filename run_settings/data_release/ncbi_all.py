"""Build a private, complete NCBI review set. Nothing here transfers data.

The specimen identifies a biospecimen. The subject links multiple specimens
to one donor when the source records agree. Missing links stay blank, without
dropping the library or inventing an independent participant.
"""
from collections import Counter
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

import numpy as np
import pandas as pd

from inventory import OUT, ROOT, require, save, table

EGA = OUT / 'ega_local'
DEST = OUT / 'ncbi_all'
MEASURES = ['canonical', '5mC', '5hmC']
TYPES = {'fastq_pass':'ONT', 'fastq_fail':'ONT', 'R1':'Illumina', 'R2':'Illumina',
         'pod5_pass':'ONT', 'pod5_fail':'ONT', 'bam_pass':'ONT'}


def keyed(path, key):
    with path.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f, delimiter=',' if path.suffix == '.csv' else '\t'))
    index = {r[key]: r for r in rows}
    require(len(rows) == len(index) and '' not in index, 'Missing or duplicate key in '+path.name)
    return index


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def file_index(libs, acquisitions):
    original = keyed(OUT/'originals.tsv','name')
    hashes = keyed(OUT/'original_checksums.tsv','name')
    files = keyed(EGA/'metadata/files.tsv','file')
    encrypted = keyed(EGA/'encrypted_files.tsv','file')
    checks = json.loads((EGA/'verification.json').read_text())
    require(checks['local_check_complete'] and checks['checked_files'] == len(original)
            and set(original) == set(hashes)
            and {name+'.c4gh' for name in original} == set(files) == set(encrypted),
            'File inventory does not match verified EGA staging')
    flags = {r['name'] for r in table(OUT/'header_flags.tsv')}
    require(flags <= set(original),'Unmatched header review record')
    rows = []
    for name, src in sorted(original.items()):
        # The controlled SRA manifest describes the source file. An encrypted
        # EGA file is not an SRA submission and is never copied to this folder.
        lib, sid, kind = src['library'], src['specimen'], src['kind']
        ev, enc, sha = files[name+'.c4gh'], encrypted[name+'.c4gh'], hashes[name]
        acq = acquisitions[ev['local_acquisition']]
        stat = (ROOT/src['original']).stat()
        require(re.fullmatch(r'[A-Za-z0-9_.-]+', name) and name.startswith(lib)
                and lib == ev['library_name'] == acq['library_name']
                and sid == ev['sample_alias'] == libs[lib]['specimen'] == acq['sample_alias']
                and kind == ev['role'] and TYPES[kind] == src['platform'] == libs[lib]['platform'],
                'File, specimen or platform mismatch')
        require(src['bytes'] == sha['bytes'] == ev['bytes'] == str(stat.st_size)
                and src['mtime_ns'] == sha['mtime_ns'] == str(stat.st_mtime_ns)
                and ev['source_md5'] == enc['source_md5'] == sha['md5']
                and re.fullmatch('[0-9a-f]{64}', sha['sha256']), 'Recheck changed source before staging')
        primary = kind in ('fastq_pass','R1','R2')
        require((ev['use'] == 'primary') == primary, 'Primary file class changed')
        rows.append(dict(sample_id=sid, library_id=lib, acquisition=ev['local_acquisition'],
                         platform=src['platform'], role=kind, original_alias=name, bytes=stat.st_size,
                         source_md5=sha['md5'], source_sha256=sha['sha256'],
                         assessment='primary_fastq' if primary else 'ask_archive',
                         header_review='flagged' if name in flags else 'review_pending'))
    require(sum(r['bytes'] for r in rows) == checks['verified_source_bytes'], 'Incorrect byte total')
    require(set(libs) == {r['library_id'] for r in rows} and
            set(acquisitions) == {r['acquisition'] for r in rows}, 'Incomplete acquisition list')
    for aid, acq in acquisitions.items():
        roles = Counter(r['role'] for r in rows if r['acquisition'] == aid)
        if libs[acq['library_name']]['platform'] == 'Illumina':
            require(roles == {'R1':1,'R2':1}, 'Illumina files must be paired')
        else:
            require(roles['fastq_pass'] >= 1, 'Missing ONT reads')
    return rows


def reference():
    ref = Path((OUT/'reference.txt').read_text().strip())
    with Path(str(ref)+'.fai').open() as f:
        lengths = {r[0]:int(r[1]) for r in csv.reader(f,delimiter='\t')}
    lengths = {f'chr{i}':lengths[f'chr{i}'] for i in range(1,23)}
    require(lengths['chr1'] == 248956422 and lengths['chr22'] == 50818468,'Reference changed')
    return lengths


def derivative(source, dest, lengths, counts, is_cpg):
    # Only numerical counts and public reference coordinates. In particular,
    # do not retain a source filename, timestamp or comment in a gzip header.
    width, metrics = (1000, MEASURES) if is_cpg else (100000, ['aligned_bases'])
    frame = pd.read_csv(source, sep='\t', dtype={'chrom':'category'})
    require(list(frame) == ['chrom','start','end',*metrics] and
            frame.chrom.isin(lengths).all() and all(frame[x].dtype.kind in 'iu' for x in frame.columns[1:]),
            'Unexpected columns or invalid data type')
    start = frame.start.to_numpy()
    size = frame.chrom.map(lengths).to_numpy()
    c = frame.chrom.map({k:i for i,k in enumerate(lengths)}).to_numpy(dtype='int64')
    require(((start >= 0) & (start < size) & (start % width == 0)).all() and
            np.array_equal(frame.end,np.minimum(start+width,size)) and
            (np.diff(c * 1_000_000_000 + start) > 0).all(), 'Invalid interval ordering or coordinates')
    v = frame[metrics].to_numpy(dtype=np.int64)
    require((v >= 0).all(), 'Negative count')
    if is_cpg:
        require(len(frame) == int(counts['bins']) and (v.sum(axis=1) >= 5).all()
                and v.sum() == int(counts['kept']) <= int(counts['called']), 'CpG counts changed')
    else:
        require(len(frame) == sum((n+width-1)//width for n in lengths.values())
                and v.sum() == int(counts['aligned_bases']), 'Depth count mismatch')
        receipt = json.loads((source.parent/'verified.json').read_text())
        require(receipt['files'][source.name] == digest(source), 'Depth checksum changed')
    payload = gzip.open(source,'rb').read() if is_cpg else source.read_bytes()
    allowed = re.compile(rb'chr(?:[1-9]|1[0-9]|2[0-2])(?:\t[0-9]+){'+str(2+len(metrics)).encode()+rb'}')
    require(payload.count(b'\n') == len(frame)+1 and
            all(allowed.fullmatch(line) for line in payload.splitlines()[1:]),
            'Unexpected fields in decompressed data')
    with dest.open('wb') as raw, gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0,compresslevel=3) as gz:
        gz.write(payload)
    with gzip.open(dest,'rb') as gz:
        require(gz.read() == payload,'Copy did not preserve the measurements')
    return dict(file=dest.name, data_type='CpG_counts_1kb' if is_cpg else 'depth_100kb',
                rows=len(frame), total=int(v.sum()), bytes=dest.stat().st_size, sha256=digest(dest))


def build(tmp):
    libs = keyed(OUT/'library_review.tsv','library')
    samples = keyed(EGA/'metadata/samples_review.csv','alias')
    acq = keyed(EGA/'metadata/acquisitions_review.csv','local_acquisition')
    exp = keyed(EGA/'metadata/experiments_review.csv','library_name')
    review = keyed(OUT/'protocol_audit/consent_review.tsv','specimen')
    qc = keyed(OUT/'track_counts.tsv','library')
    depth = keyed(OUT/'projections.tsv','library')
    require(set(libs) == set(exp) == set(depth) and set(samples) == set(review) ==
            {r['specimen'] for r in libs.values()} and
            set(qc) == {k for k,r in libs.items() if r['platform'] == 'ONT'}, 'Library tables differ')
    require(all(re.fullmatch('L[0-9a-f]{14}',k) for k in libs) and
            all(re.fullmatch('S[0-9a-f]{14}',k) for k in samples), 'Unrecognized aliases')
    files = file_index(libs,acq)
    save(tmp/'all_original_files.tsv',files)
    specimen_rows = []
    for sid, sm in sorted(samples.items()):
        donor = sm['subject_id']
        require((not donor or re.fullmatch('U[0-9a-f]{24}',donor))
                and bool(donor) == (review[sid]['donor_link'] == 'matching_records'),
                'Donor alias or verification mismatch')
        specimen_rows.append(dict(SAMPLE_ID=sid,SUBJECT_ID=donor,
                                  donor_link=review[sid]['donor_link'],material=sm['organism_part'],
                                  libraries=sum(r['specimen']==sid for r in libs.values()),
                                  record_check=review[sid]['review'],deposit_permission='unverified'))
    save(tmp/'specimens_for_review.tsv',specimen_rows)
    lengths = reference()
    measures = tmp/'measurements'
    measures.mkdir(mode=0o700)
    products, library_rows = [], []
    for lib, row in sorted(libs.items()):
        ont = row['platform']=='ONT'
        record = exp[lib]
        require(record['platform'] == ('Oxford Nanopore' if ont else 'Illumina') and
                record['library_layout'] == ('SINGLE' if ont else 'PAIRED'), 'Experiment mismatch')
        lab_files = [f for f in files if f['library_id']==lib]
        depth_file = lib+'.depth100kb.tsv'
        cpg = lib+'.cpg1kb.tsv.gz' if ont else ''
        specs = [(OUT/'derived'/lib/depth_file,depth_file+'.gz',depth[lib],False)]
        if ont:
            specs.append((OUT/'methylation'/cpg,cpg,qc[lib],True))
        for src,target,count,is_cpg in specs:
            result = derivative(src,measures/target,lengths,count,is_cpg)
            products.append(dict(library_id=lib,**result))
        library_rows.append(dict(library_id=lib,sample_id=row['specimen'],platform=row['platform'],
                                 layout=record['library_layout'],model_evidence=record['model_evidence'],
                                 acquisitions=len(set(f['acquisition'] for f in lab_files)),
                                 fastq_primary=sum(f['assessment']=='primary_fastq' for f in lab_files),
                                 original_files=len(lab_files),depth=depth_file+'.gz',methylation=cpg,
                                 public_release='hold'))
    save(tmp/'libraries_for_review.tsv',library_rows)
    save(tmp/'processed_files.tsv',products)
    summary = dict(status='PRIVATE PREPARATION ONLY',uploaded_files=0, network_transfer=False,
                   libraries=len(libs),platforms=dict(Counter(r['platform'] for r in libs.values())),
                   acquisitions=len(acq),specimens=len(samples),
                   linked_specimens=sum(bool(r['SUBJECT_ID']) for r in specimen_rows),
                   known_donors=len({r['SUBJECT_ID'] for r in specimen_rows if r['SUBJECT_ID']}),
                   unresolved_specimens=sum(not r['SUBJECT_ID'] for r in specimen_rows),
                   unlinked_by_platform={platform:sum(not samples[r['specimen']]['subject_id'] for r in libs.values()
                                                         if r['platform']==platform) for platform in ['ONT','Illumina']},
                   original_files=len(files),original_bytes=sum(r['bytes'] for r in files),
                   original_types=dict(Counter(r['role'] for r in files)),
                   original_plan=dict(Counter(r['assessment'] for r in files)),
                   processed_files=len(products),processed_bytes=sum(p['bytes'] for p in products),
                   processed_types=dict(Counter(p['data_type'] for p in products)),
                   cpg_bins=sum(p['rows'] for p in products if p['data_type']=='CpG_counts_1kb'),
                   cpg_observations=sum(int(x['kept']) for x in qc.values()))
    require(summary['processed_files']==len(libs)+len(qc),'Incomplete measurements')
    (tmp/'report.json').write_text(json.dumps(summary,indent=2)+'\n')
    return summary


if __name__ == '__main__':
    os.umask(0o077)
    DEST.mkdir(mode=0o700,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DEST) as work:
        temp = Path(work)
        result = build(temp)
        target = DEST/'measurements'
        target.mkdir(mode=0o700,exist_ok=True)
        require({p.name for p in target.iterdir()} <= {p.name for p in (temp/'measurements').iterdir()},
                'Unrelated files in output directory')
        for p in (temp/'measurements').iterdir():
            p.replace(target/p.name)
        for p in temp.glob('*.tsv'):
            p.replace(DEST/p.name)
        (temp/'report.json').replace(DEST/'report.json')
        print(json.dumps(result,indent=2))
