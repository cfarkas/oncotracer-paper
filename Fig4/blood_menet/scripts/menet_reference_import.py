"""Prepare explicitly annotated downloaded references; never guess cell identities."""
import csv, gzip, hashlib, json, re, shutil, sqlite3, subprocess
from pathlib import Path
import numpy as np
import incremental_references as registry
from refined_common import ROOT, load_npz, stamp, verify, write_json, write_tsv, now

FIELDS=registry.FIELDS
SOURCE_STUDY='GSE311289'
SOURCE_NAME='GSE311289_Normalized_beta_values.csv.gz'


def geo(path):
    series={};samples={};current=None
    with gzip.open(path,'rt') as handle:
        for line in handle:
            if line.startswith('^SAMPLE = '):
                current=line.strip().split(' = ',1)[1];samples[current]={}
            elif line.startswith('!Sample_') and current:
                key,value=line.rstrip('\n').split(' = ',1);samples[current].setdefault(key[8:],[]).append(value)
            elif line.startswith('!Series_'):
                key,value=line.rstrip('\n').split(' = ',1);series.setdefault(key[8:],[]).append(value)
    return series,samples


def metadata_path(study):
    for directory in [ROOT/'reference_expansion_20261123/metadata',ROOT/'blood_menet/metadata']:
        path=directory/(study+'_family.soft.gz')
        if path.is_file():return path
    raise ValueError('Missing GEO metadata for reference-family audit: '+study)


def memory_cd8_samples(samples,header):
    """TCM/TEM subsets remain memory CD8; no new subtype is invented."""
    rows=[]
    for sid,record in sorted(samples.items()):
        title=' '.join(record.get('title',[]))
        match=re.fullmatch(r'Sorted CD8 CXCR3[+-] (TCM|TEM) from healthy donor (R\d+)(?: \[\d+\])?',title)
        if not match or record.get('organism_ch1')!=['Homo sapiens']:
            raise ValueError('Unrecognized healthy sorted-memory sample: '+sid)
        processing=' '.join(record.get('data_processing',[])).lower()
        if 'functional normalization' not in processing or 'beta values' not in processing:
            raise ValueError('Author-normalized beta values not documented: '+sid)
        if 'FACS sorted CD8 T cells' not in ' '.join(record.get('extract_protocol_ch1',[])):
            raise ValueError('Primary sorted-cell provenance missing: '+sid)
        arrays=[x for x in record.get('description',[]) if re.fullmatch(r'\d+_R\d+C\d+',x)]
        if len(arrays)!=1 or header.count(arrays[0])!=1:
            raise ValueError('Ambiguous source matrix column: '+sid)
        rows.append(dict(id=sid,array=arrays[0],donor=match[2],subset=match[1],title=title,
                         fine='Memory CD8 T cell'))
    if len({r['array'] for r in rows})!=len(rows):raise ValueError('Repeated array identity')
    if set(header[1:])!={r['array'] for r in rows}:raise ValueError('Matrix has unannotated sample columns')
    return rows


def collapse_donor_probes(values,rows,probe_features,width):
    """Each genomic CpG contributes once per donor, including EPIC replicate probes."""
    donors=sorted(set(r['donor'] for r in rows));beta=[];counts=[]
    for donor in donors:
        ids=[i for i,r in enumerate(rows) if r['donor']==donor]
        v=values[ids];valid=np.isfinite(v);den=valid.sum(0)
        p=np.divide(np.nansum(v,axis=0),den,out=np.full(v.shape[1],np.nan),where=den>0)
        good=np.isfinite(p);n=np.bincount(probe_features[good],minlength=width)
        total=np.bincount(probe_features[good],weights=p[good],minlength=width)
        beta.append(np.divide(total,n,out=np.full(width,np.nan),where=n>0));counts.append(n)
    return donors,np.asarray(beta,np.float32),np.asarray(counts,np.float32)


def resolve_payload(source, destination):
    """Read a verified original or extract exactly its catalogued 7-Zip member."""
    raw=Path(source['path'])
    if raw.is_file():
        if stamp(raw)['sha256']!=source['sha256']:raise ValueError('Downloaded matrix checksum mismatch')
        return raw
    collection=registry.COLLECTIONS.get(source['collection'])
    if collection is None:return None
    with sqlite3.connect((collection/'collection.sqlite').resolve().as_uri()+'?mode=ro',uri=True) as db:
        db.row_factory=sqlite3.Row
        if not db.execute("SELECT name FROM sqlite_master WHERE name='archives'").fetchone():return None
        record=db.execute("SELECT * FROM archives WHERE url=? AND state IN ('verified','restored')",(source['url'],)).fetchone()
    if record is None:return None
    record=dict(record)
    if record['source_sha256']!=source['sha256']:raise ValueError('Archive source identity differs')
    archive=Path(record['archive_path'])
    verify(dict(path=str(archive),bytes=record['archive_bytes'],sha256=record['archive_sha256']))
    member=record['member']
    if Path(member).is_absolute() or '..' in Path(member).parts or any(c in member for c in '*?\n\r'):
        raise ValueError('Unsafe archive member')
    exe=shutil.which('7zz') or shutil.which('7z') or shutil.which('7za')
    if not exe:raise ValueError('A verified source needs extraction; install 7z or 7zz')
    target=Path(destination)/'extracted'/source['sha256']/Path(source['path']).name
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        verify(dict(path=str(target),bytes=record['source_bytes'],sha256=source['sha256']));return target
    temporary=target.with_name(target.name+'.extracting')
    print('[references] Extracting verified 7-Zip member '+member,flush=True)
    try:
        with temporary.open('wb') as output:
            subprocess.run([exe,'e','-so','-mmt=2','--',str(archive),member],stdout=output,stderr=subprocess.PIPE,check=True)
        verify(dict(path=str(temporary),bytes=record['source_bytes'],sha256=source['sha256']))
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


def prepare_known_downloads(destination=None, registry_dir=None):
    """Refresh ready bundles, then let the registry enforce the common admission policy."""
    import pandas as pd
    destination=Path(destination or ROOT/'blood_menet/prepared_downloads').resolve()
    destination.mkdir(parents=True,exist_ok=True)
    downloads=registry.catalog();matches=[r for r in downloads if r['study']==SOURCE_STUDY and r['url'].endswith(SOURCE_NAME) and r['status'] in registry.COMPLETE]
    bundle=Path(registry_dir or registry.REGISTRY)/(SOURCE_STUDY+'_memory_cd8.json')
    if bundle.exists():
        old=json.loads(bundle.read_text());verify(old['matrix'])
        for entry in old['review']['evidence']:verify(entry)
        if not any((r['url'],r['sha256']) in {(x['url'],x['sha256']) for x in old['sources']} for r in matches):
            raise ValueError('Prepared source no longer matches a completed catalog entry')
        print('[references] Reusing verified GSE311289 donor profiles',flush=True)
        return [dict(study=SOURCE_STUDY,status='ready',bundle=str(bundle))]
    if not matches:
        result=[dict(study=SOURCE_STUDY,status='pending_download',reason='Normalized beta matrix is not recorded as complete')]
        write_json(destination/'preparation_status.json',dict(updated_at=now(),datasets=result));return result
    if len({r['sha256'] for r in matches})!=1:raise ValueError('Conflicting source checksums')
    source=next((r for r in matches if Path(r['path']).is_file()),matches[0])
    raw=resolve_payload(source,destination)
    if raw is None:
        result=[dict(study=SOURCE_STUDY,status='pending_extraction',reason='Original matrix unavailable; restore its verified member from the 7zip archive before preparation')]
        write_json(destination/'preparation_status.json',dict(updated_at=now(),datasets=result));return result
    raw_id=stamp(raw)
    if raw_id['sha256']!=source['sha256']:raise ValueError('Downloaded matrix checksum mismatch')
    metadata=metadata_path(SOURCE_STUDY);series,samples=geo(metadata)
    with gzip.open(raw,'rt') as handle:header=next(csv.reader(handle))
    rows=memory_cd8_samples(samples,header)
    with np.load(registry.SEED/'inputs/references.npz',allow_pickle=False) as z:
        features=z['features'];seed_ids=set(z['id']);seed_studies=set(z['study'])
        parents={str(f):str(b) for f,b in zip(z['fine'],z['broad']) if f}
    audit=[];publications=set(series.get('pubmed_id',[]));arrays={r['array'] for r in rows}
    for study in sorted(seed_studies|{'GSE35069','GSE166844','GSE103541','GSE68456'}):
        path=metadata_path(study);old,records=geo(path)
        common_ids=set(samples)&set(records);common_pub=publications&set(old.get('pubmed_id',[]))
        old_arrays=set(re.findall(r'\d{10,}_R\d+C\d+',' '.join(str(x) for x in records.values())))
        if common_ids or common_pub or arrays&old_arrays:
            raise ValueError('Publication/sample/array overlap with '+study)
        audit.append(dict(study=study,metadata=stamp(path),shared_sample_ids=[],shared_publications=[],shared_arrays=[]))
    if seed_ids&set(samples):raise ValueError('Sample is already in the seed')
    mapping_path=ROOT/'blood_menet/refined_20261121/cache/probe_coordinates.npz';mapping=load_npz(mapping_path)
    if len(set(mapping['probe']))!=len(mapping['probe']):raise ValueError('Ambiguous probe mapping')
    coordinates=np.array([str(c)+':'+str(int(p)) for c,p in zip(mapping['chrom'],mapping['anchor'])])
    keys,first,inverse=np.unique(coordinates,return_index=True,return_inverse=True)
    probe_features=mapping['feature'][first].astype(int)
    if not np.array_equal(probe_features[inverse],mapping['feature']):raise ValueError('A CpG maps to inconsistent regions')
    # Verify feature-coordinate identity, rather than trusting an ordinal column join.
    for j in first:
        f=str(features[int(mapping['feature'][j])]);chrom,start=f.split(':')[:2];start=int(start.split('-')[0])
        if chrom!=str(mapping['chrom'][j]) or not start<=int(mapping['anchor'][j])<start+1000:
            raise ValueError('Probe mapping does not match the frozen hg38 feature universe')
    lookup=dict(zip(map(str,mapping['probe']),map(int,inverse)))
    sums=np.zeros((len(rows),len(keys)),np.float64);observed=np.zeros_like(sums,dtype=np.uint16)
    source_rows=0;invalid=np.zeros(len(rows),int);matched=0
    columns=[r['array'] for r in rows]
    print('[references] Reading normalized memory-CD8 arrays and collapsing replicate probes',flush=True)
    for chunk in pd.read_csv(raw,chunksize=20000):
        probes=chunk.iloc[:,0].astype(str).str.replace(r'_.*$','',regex=True)
        loc=probes.map(lookup);use=loc.notna();ix=loc[use].to_numpy(int)
        for j,column in enumerate(columns):
            v=pd.to_numeric(chunk.loc[use,column],errors='coerce').to_numpy(float)
            bad=np.isfinite(v)&((v<0)|(v>1));invalid[j]+=bad.sum();good=np.isfinite(v)&~bad
            np.add.at(sums[j],ix[good],v[good]);np.add.at(observed[j],ix[good],1)
        source_rows+=len(chunk);matched+=len(ix)
        if source_rows%100000==0:print(f'[references] {source_rows:,} probe rows processed',flush=True)
    values=np.divide(sums,observed,out=np.full_like(sums,np.nan),where=observed>0)
    donors,beta,counts=collapse_donor_probes(values,rows,probe_features,len(features))
    if np.max(invalid)>100 or np.min((counts>0).sum(1))<20000:raise ValueError('Reference coverage/beta QC failed')
    directory=destination/SOURCE_STUDY;directory.mkdir(exist_ok=True)
    ref=dict(features=features,beta=beta,observations=counts,
             id=np.array([SOURCE_STUDY+':'+d+':MemoryCD8' for d in donors]),
             broad=np.array([parents['Memory CD8 T cell']]*len(donors)),fine=np.array(['Memory CD8 T cell']*len(donors)),
             study=np.array([SOURCE_STUDY]*len(donors)),group=np.array([SOURCE_STUDY+':'+d for d in donors]),
             fold=np.full(len(donors),-2),role=np.array(['auxiliary_fine_reference']*len(donors)),
             kind=np.array(['healthy_sorted_memory_CD8_donor_pool']*len(donors)))
    registry.validate_matrix(ref);matrix=directory/'references.npz';np.savez_compressed(matrix,**ref)
    write_tsv(directory/'sample_annotations.tsv',rows)
    report=directory/'curation.json'
    write_json(report,dict(prepared_at=now(),source=raw_id,metadata=stamp(metadata),mapping=stamp(mapping_path),
        sample_annotations=stamp(directory/'sample_annotations.tsv'),script=stamp(__file__),
        input_arrays=len(rows),output_donors=len(donors),source_probe_rows=source_rows,mapped_probe_rows=matched,
        invalid_beta_excluded=invalid.tolist(),publication_audit=audit,publications=sorted(publications),
        unique_observed_regions=(counts>0).sum(1).tolist(),normal_primary_cells=True,age_status='Not inferred',
        technical_replicates='EPIC replicate probes averaged per genomic CpG; donor subsets averaged before regional aggregation',
        fine_label_scope='TCM/TEM and CXCR3 subsets pooled to the existing Memory CD8 class',
        qc='Author functional normalization; beta range and mapped coverage checked; no source detection-P values supplied',
        observations='Unique observed genomic CpGs per region, not sequencing depth; missing remains NaN/zero'))
    declaration=dict(schema_version=1,status='ready',domain='blood',assembly='hg38',matrix=stamp(matrix),
        publication_family_studies=[SOURCE_STUDY],sources=[dict(url=source['url'],sha256=source['sha256'])],
        review=dict(reviewer='Audited metadata/mapping adapter: menet_reference_import.py',date=now()[:10],
                    evidence=[stamp(report),stamp(metadata),stamp(directory/'sample_annotations.tsv'),stamp(mapping_path),stamp(__file__)],
                    **{k:True for k in registry.CHECKS}))
    write_json(bundle,declaration)
    result=[dict(study=SOURCE_STUDY,status='ready',profiles=len(donors),bundle=str(bundle))]
    write_json(destination/'preparation_status.json',dict(updated_at=now(),datasets=result))
    print(f'[references] Prepared {len(donors)} donor-level memory-CD8 references from {len(rows)} arrays',flush=True)
    return result
