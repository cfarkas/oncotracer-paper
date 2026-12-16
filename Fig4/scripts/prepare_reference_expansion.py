#!/usr/bin/env python3
"""Freeze normal-reference queues: independent blood studies and <=2 TB human brain.

Collection eligibility is not training admission. Metadata, cell identities,
publication families and byte selection are retained for donor-held-out fitting.
"""
import argparse, collections, concurrent.futures, csv, gzip, hashlib, io, json, re
import sys, tarfile, urllib.request, time
from pathlib import Path
from reference_expansion_common import *
import gather_blood_methylomes as core

DISC=EXPANSION/'discovery'; META=EXPANSION/'metadata'
BAG_URL='https://data.nemoarchive.org/publication_release/Ecker_Human_Methylome_2023-bag-2025-03-12/Analysis_bag_2_Ecker_Human_Methylome_2023_Analysis_Counts.tgz'
SALK='https://neomorph.salk.edu/hba/tables/'
UCSC='https://cells.ucsc.edu/brain-epigenome/human-brain-m3c/meta.tsv'
# Public processed objects only. Mixed matrices retain explicit eligible-GSM masks.
NORMAL={
 'GSE39981': ('purified_leukocytes_27k','adult_candidate','RAW.tar'),
 'GSE45459': ('normal_fetal_B_development','fetal_reference_only','RAW.tar'),
 'GSE166844': ('purified_blood_30_donors','adult_candidate','Variance_processed_signals.csv.gz'),
 'GSE103541': ('purified_blood_28_donors','adult_candidate','NormalisedData.csv.gz'),
 'GSE184269': ('GESTALT_immune_EPIC','adult_candidate','Matrix_processed_FINAL.txt.gz'),
 'GSE59858': ('CD4_memory_targeted_bisulfite','resting_primary_candidate','RAW.tar'),
 'GSE98837': ('CD8_memory_WGBS','adult_candidate','RAW.tar'),
 'GSE311289': ('CD8_CXCR3_memory_EPIC','adult_candidate','Normalized_beta_values.csv.gz'),
 'GSE286948': ('blood_skin_Treg_WGBS','blood_only_candidate','read_counts'),
}
BRAIN={
 'GSE107729': ('Mendizabal_2019_FANS','control_only_candidate','RAW.tar'),
 'GSE191200': ('deWitte_microglia','control_only_candidate','RAW.tar'),
 'GSE166845': ('cultured_astrocyte_hypoglycemia','cultured_control_sensitivity_only','Hypo_processed_signals.csv.gz'),
 'GSE213950': ('Heffel_2024_brain_development','adult_single_nucleus_candidate','adult_allc.tar.gz'),
}

def cache_url(url,path,cap=300_000_000):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    if not path.exists():
        part=path.with_name(path.name+'.part')
        with core.request(url,timeout=45) as src,part.open('wb') as dst:
            count=0
            while b:=src.read(1024**2):
                count+=len(b)
                if count>cap: raise ValueError('Metadata exceeds bound: '+url)
                dst.write(b)
        part.replace(path)
    write_json(path.with_name(path.name+'.retrieval.json'),dict(url=url,sha256=sha(path),bytes=path.stat().st_size,checked_at=now()))
    return path

def geo_metadata(acc):
    old=FIG4/'blood_menet/metadata'/(acc+'_family.soft.gz')
    local=META/(acc+'_family.soft.gz')
    if old.is_file():
        if not local.exists(): local.write_bytes(old.read_bytes())
        return local
    if local.is_file(): return local
    series=META/(acc+'_series.soft.gz')
    if not series.exists():
        u=f'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={acc}&targ=self&view=brief&form=text'
        with core.request(u,timeout=45) as f:d=f.read(4_000_001)
        if len(d)>4_000_000 or not d.lstrip().startswith(b'^SERIES'):raise ValueError('Invalid GEO series metadata')
        series.write_bytes(gzip.compress(d,mtime=0))
    data=gzip.decompress(series.read_bytes());ids=re.findall(rb'!Series_sample_id = (GSM\d+)',data)
    # Query samples individually: targ=all can include enormous GPL annotation tables.
    def sample(acc):
        p=META/'samples'/(acc.decode()+'.soft.gz');p.parent.mkdir(exist_ok=True)
        if not p.exists():
            u=f'https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={acc.decode()}&targ=self&view=brief&form=text'
            with core.request(u,timeout=45) as f:d=f.read(500_001)
            if len(d)>500_000 or not d.lstrip().startswith(b'^SAMPLE'):raise ValueError('Invalid GEO sample metadata')
            p.write_bytes(gzip.compress(d,mtime=0))
        return gzip.decompress(p.read_bytes())
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:records=list(ex.map(sample,ids))
    local.write_bytes(gzip.compress(data+b'\n'+b'\n'.join(records),mtime=0));return local

def sample_role(acc,x):
    f=characteristics(x);context=text(x,'title','source_name_ch1','characteristics_ch1')
    source=text(x,'source_name_ch1');eligible=True;reason='primary reference candidate; donor/assay audit required'
    if x.get('organism_ch1')!=['Homo sapiens']:eligible=False;reason='not explicitly human'
    if acc=='GSE39981':eligible=eligible and f.get('sample type','')=='MACS purified leukocyte subtype'
    elif acc=='GSE166844':eligible=eligible and not re.search('buccal|nasal|whole.?blood',context,re.I)
    elif acc=='GSE103541':eligible=eligible and not re.search(r'Patient ?0\b',context,re.I)
    elif acc=='GSE184269':eligible=eligible and source not in ['Whole Blood','Peripheral blood']
    elif acc=='GSE59858':eligible=eligible and f.get('activation','').lower()=='none';reason='resting only; targeted coverage'
    elif acc=='GSE286948':eligible=eligible and f.get('tissue','').lower()=='blood';reason='blood only; controlled-access reads excluded'
    elif acc=='GSE191200':eligible=eligible and re.fullmatch('control|healthy|normal',f.get('diagnosis',''),re.I) is not None;reason='control donor only; disease microglia excluded'
    elif acc=='GSE107729':
        dx='; '.join(v for k,v in f.items() if re.search('diagnos|disease|status',k))
        eligible=eligible and dx.strip().lower() in {'control','healthy','normal','ctl'}
        reason='control donor only; schizophrenia excluded'
    elif acc=='GSE166845':eligible=eligible and f.get('treatment','').lower()=='control';reason='cultured primary astrocyte control; sensitivity only, not adult in-vivo training'
    elif acc=='GSE213950':
        age=f.get('developmental stage/age','');years=re.fullmatch(r'(\d+(?:\.\d+)?) ?(?:yo|years?|yrs?)',age,re.I)
        eligible=eligible and (bool(years and float(years[1])>=18) or age.lower()=='adult')
        reason='adult only; public count files, cell annotation join required'
    if not eligible:reason='excluded from reference subset: '+reason
    return dict(accession=acc,sample=text(x,'accession'),title=text(x,'title'),source=source,
        characteristics=json.dumps(f,sort_keys=True),eligible_for_reference_review=eligible,
        training_approved=False,reason=reason)

def remote_size(u):
    path=DISC/'remote_sizes.json';cache=json.loads(path.read_text()) if path.exists() else {}
    if cache.get(u,{}).get('bytes',0)>0:return int(cache[u]['bytes'])
    with core.request(u,headers={'Range':'bytes=0-0'},timeout=40) as f:
        cr=f.headers.get('Content-Range','');n=int(cr.rsplit('/',1)[1]) if '/' in cr else int(f.headers.get('Content-Length') or 0)
    if n<=0:raise ValueError('No exact source byte size: '+u)
    cache[u]=dict(bytes=n,checked_at=now());write_json(path,cache);return n

def old_identities():
    out={}
    if not OLD_DB.exists():return out
    with readonly(OLD_DB) as c:
        archives={r['url']:dict(r) for r in c.execute('SELECT * FROM archives')}
        for r in c.execute("SELECT * FROM files WHERE status IN ('downloaded','archived','reused_existing')"):
            ident=existing_identity(dict(r),archives)
            if ident:out[r['url']]=ident
    return out

def geo_files(specs):
    files=[];samples=[];studies=[]
    for acc,(family,role,pattern) in specs.items():
        p=geo_metadata(acc);series,ss=core.parse_soft(p)
        rr=[sample_role(acc,x) for x in ss];samples.extend(rr)
        eligible=[x['sample'] for x in rr if x['eligible_for_reference_review']]
        studies.append(dict(accession=acc,title=text(series,'title'),publication_family=family,
            role=role,repository_samples=len(ss),eligible_samples_for_review=len(eligible),
            source_url='https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc='+acc,
            metadata_sha256=sha(p),training_approved=False))
        for u in series.get('supplementary_file',[]):
            if pattern not in u:continue
            u=safe_url(u);name=Path(urllib.parse.urlparse(u).path).name
            files.append(dict(url=u,accession=acc,sample=acc,title=text(series,'title'),
                annotations=dict(publication_family=family,role=role,eligible_sample_ids=eligible,
                    mixed_source_requires_column_or_member_filter=True,training_approved=False,
                    requires_cell_annotation_join=acc=='GSE213950',
                    annotation_overlap_warning='Exclude reused Lee2019 labels from claims of independent validation' if acc=='GSE213950' else ''),
                priority=0,expected_bytes=remote_size(u),publisher_md5='',kind='GEO_processed',
                assay=text(series,'type'),relative_path=f'GEO/{acc}/{name}',bundle=acc))
        print(acc,'samples',len(ss),'eligible for review',len(eligible),flush=True)
    return files,samples,studies

def bag_members(path):
    """Read only declared tag files; never extract archive paths to the filesystem."""
    with tarfile.open(path) as t:
        by_name={Path(m.name).name:m for m in t.getmembers() if m.isfile()}
        needed=['fetch.txt','manifest-md5.txt','tagmanifest-sha256.txt']
        if any(n not in by_name for n in needed):raise ValueError('Incomplete NeMO BDBag')
        data={n:t.extractfile(by_name[n]).read() for n in needed}
        for line in data['tagmanifest-sha256.txt'].decode().splitlines():
            expected,name=line.split(None,1)
            if name in data and hashlib.sha256(data[name]).hexdigest()!=expected:raise ValueError('BDBag tag checksum mismatch')
        return data

def hierarchical_order(rows,keys):
    """Round robin major type, subtype, donor, region; deeper cells first at leaves."""
    if not keys:
        yield from sorted(rows,key=lambda r:(-float(r['reads']),r['cell_id']));return
    groups=collections.defaultdict(list)
    for r in rows:groups[r[keys[0]]].append(r)
    queues={k:iter(hierarchical_order(v,keys[1:])) for k,v in sorted(groups.items())}
    while queues:
        for k in list(queues):
            try:yield next(queues[k])
            except StopIteration:del queues[k]

def choose_budget(rows,budget):
    selected=[];spent=0;seen=set()
    for r in rows:
        identity=(r['publisher_md5'] or r['url'],r['expected_bytes'])
        if identity in seen:continue
        if spent+r['expected_bytes']>budget:continue
        selected.append(r);spent+=r['expected_bytes'];seen.add(identity)
    return selected,spent

def iter_fetch(data):
    for line in io.StringIO(data.decode()):
        url,size,path=line.rstrip('\r\n').split('\t')
        if int(size)<=0:raise ValueError('Missing positive payload size')
        yield url,int(size),path

def tian_files(budget):
    bag=cache_url(BAG_URL,DISC/'tian_counts_bdbag.tgz')
    for n in ['table-S3-donor-info.xlsx','table-S4-cell-type-taxonomy.tsv.gz','table-S5-cell-meta.csv.gz']:
        cache_url(SALK+n,DISC/n,100_000_000)
    with gzip.open(DISC/'table-S4-cell-type-taxonomy.tsv.gz','rt') as f:taxonomy={r['']:r for r in csv.DictReader(f,delimiter='\t')}
    with gzip.open(DISC/'table-S5-cell-meta.csv.gz','rt') as f:
        cells={r['']:r for r in csv.DictReader(f) if r['tech']=='mC' and r['SubType'] in taxonomy}
    tags=bag_members(bag)
    md5={line.split(None,1)[1].strip():line.split(None,1)[0] for line in tags['manifest-md5.txt'].decode().splitlines()}
    candidates=[];omitted=collections.Counter();invalid_checksums=[]
    for u,size,path in iter_fetch(tags['fetch.txt']):
        name=Path(path).name
        if not name.endswith('.allc.tsv.tar'):omitted['not_primary_allc_archive']+=1;continue
        cell=name.removesuffix('.allc.tsv.tar')
        if cell not in cells:omitted['not_annotated_mC_cell']+=1;continue
        x=cells[cell];typ=taxonomy[x['SubType']]
        if path not in md5 or not re.fullmatch('[0-9a-f]{32}',md5[path]):
            omitted['invalid_or_missing_publisher_MD5']+=1
            invalid_checksums.append(dict(url=u,cell_id=cell,publisher_checksum=md5.get(path,'')));continue
        candidates.append(dict(url=safe_url(u),expected_bytes=int(size),publisher_md5=md5[path],
            cell_id=cell,donor=x['Donor #'],region=x['Region'],major=typ['MajorType'],subtype=typ['SubType'],
            cell_class=typ['CellClass'],reads=x['FinalmCReads'],pool=x['pool']))
    chosen,total=choose_budget(hierarchical_order(candidates,['major','subtype','donor','region']),budget)
    out=[]
    for rank,r in enumerate(chosen):
        annotation={k:r[k] for k in ['cell_id','donor','region','major','subtype','cell_class','reads','pool']}
        annotation.update(publication_family='Tian_2023_human_brain',cohort='GSE215353',
            normal_reference_candidate=True,training_approved=False,coordinates_require_audit=True,
            methylation_contexts='ALLC retained; CpG and non-CpG analyzed separately',
            current_Figure4_reference_overlap='Tian reference already used; not a wholly independent validation cohort')
        out.append(dict(url=r['url'],accession='GSE215353',sample=r['cell_id'],title=r['subtype'],
            annotations=annotation,priority=10+rank,expected_bytes=r['expected_bytes'],publisher_md5=r['publisher_md5'],
            kind='NEMO_ALLC',assay='snmC-seq3',relative_path=f"NeMO/GSE215353/donor_{r['donor']}/{Path(r['url']).name}",bundle=r['cell_id']))
    info=dict(available_annotated_mC_files=len(candidates),selected_cells=len(chosen),selected_bytes=total,
        donors=dict(collections.Counter(r['donor'] for r in chosen)),regions=len({r['region'] for r in chosen}),
        major_types=len({r['major'] for r in chosen}),subtypes=len({r['subtype'] for r in chosen}),
        omissions=dict(omitted),excluded_publisher_checksums=invalid_checksums,selection='round robin major type / subtype / donor / region; descending published read count within stratum',
        publisher_bdbag_sha256=sha(bag),publisher_fetch_sha256=hashlib.sha256(tags['fetch.txt']).hexdigest())
    return out,info

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--collection',choices=['brain','normal_blood'],required=True)
    ap.add_argument('--destination',type=Path)
    ap.add_argument('--max-bytes',type=int)
    args=ap.parse_args();ceiling,folder=COLLECTIONS[args.collection]
    ceiling=args.max_bytes if args.max_bytes is not None else ceiling
    if ceiling<=0:ap.error('positive byte limit required')
    destination=args.destination or Path('LocalDiskc8b758b334f7610f/Fig4_methylome_data/Fig4/raw_data')/folder
    if not destination.is_absolute():ap.error('--destination must be absolute')
    root=EXPANSION/args.collection;root.mkdir(parents=True,exist_ok=True);DISC.mkdir(exist_ok=True);META.mkdir(exist_ok=True)
    if (root/'collection.sqlite').exists():ap.error('Catalog already launched; preserve the frozen manifest')
    specs=BRAIN if args.collection=='brain' else NORMAL
    files,samples,studies=geo_files(specs);old=old_identities();reused=[];new=[]
    for f in files:
        if f['url'] in old:reused.append(dict(**f,reuse=old[f['url']]))
        else:new.append(f)
    # Count matrices/coverage partners from a study are indivisible.
    spent=sum(x['expected_bytes'] for x in new)
    if spent>ceiling:raise ValueError('Curated companion files exceed ceiling; do not silently split matrices')
    info={}
    if args.collection=='brain':
        for f in new:
            if f['expected_bytes']>=50_000_000_000:f['priority']=1_000_000
        cache_url(UCSC,DISC/'developmental_cell_annotations.tsv',30_000_000)
        with (DISC/'developmental_cell_annotations.tsv').open() as f:
            developmental=list(csv.DictReader(f,delimiter='\t'))
        for row in developmental:
            row['publication_family']='Lee_2019_GSE130711' if row['Individual']=='Lee_2019' else 'Heffel_2024_brain_development'
            row['eligible_for_new_adult_review']=row['Age_groups']=='adult' and row['Individual']!='Lee_2019'
            row['requires_exact_join_to_downloaded_cell']=True
            row['training_approved']=False
        write_tsv(root/'developmental_cell_review.tsv',developmental)
        write_json(root/'developmental_annotation_audit.json',dict(
            annotated_adult_cells=sum(r['Age_groups']=='adult' for r in developmental),
            reused_Lee2019_annotations=sum(r['Individual']=='Lee_2019' for r in developmental),
            candidate_new_adult_annotations=sum(r['eligible_for_new_adult_review'] for r in developmental),
            note='Annotation counts are not downloaded or matched cell counts; Lee2019 is related to an existing Figure 4 reference, never an independent new cohort'))
        companions=[(SALK+n,DISC/n) for n in ['table-S3-donor-info.xlsx','table-S4-cell-type-taxonomy.tsv.gz','table-S5-cell-meta.csv.gz']]
        companions.append((UCSC,DISC/'developmental_cell_annotations.tsv'))
        for u,p in companions:
            cache_url(u,p,100_000_000)
            f=dict(url=safe_url(u),accession='GSE213950' if u==UCSC else 'GSE215353',sample='annotations',title='Published cell/donor annotations',
                annotations=dict(training_approved=False,role='annotation_companion'),priority=-10,
                expected_bytes=p.stat().st_size,expected_sha256=sha(p),publisher_md5='',kind='annotation',assay='metadata',
                relative_path='annotations/'+p.name,bundle=u)
            new.append(f);spent+=f['expected_bytes']
        if spent>ceiling:raise ValueError('No budget left for single-nucleus references')
        cells,info=tian_files(ceiling-spent);new.extend(cells);spent+=info['selected_bytes']
        studies.append(dict(accession='GSE215353',title='Single-cell DNA methylation and 3D genome architecture in the human brain',
            publication_family='Tian_2023_human_brain',role='normal_single_nucleus_candidate',repository_samples=info['available_annotated_mC_files'],
            eligible_samples_for_review=info['selected_cells'],source_url='https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE215353',
            metadata_sha256=sha(DISC/'table-S5-cell-meta.csv.gz'),training_approved=False))
    manifest=dict(schema_version=1,created_at=now(),collection=args.collection,additional_byte_ceiling=ceiling,destination=str(destination),
        scope='Normal human '+('brain methylomes and control-only sorted-cell/cultured comparators' if args.collection=='brain' else 'blood/marrow reference studies, with adult/fetal/resting subsets recorded'),
        budget_basis='Exact source payload bytes before optional 7-Zip compaction; verified old objects are reused without new-byte charges',
        selected_new_payload_bytes=spent,selected_new_files=len(new),selected_new_studies=len({f['accession'] for f in new}),
        raw_runs=0,reused_files=len(reused),reused_payload_bytes=sum(f['reuse']['source_bytes'] for f in reused),
        tian_selection=info,training_approved=False,files=new)
    write_json(root/'download_manifest.json',manifest);write_json(root/'reuse_manifest.json',dict(files=reused))
    write_tsv(root/'studies.tsv',studies);write_tsv(root/'samples.tsv',samples)
    if info:write_tsv(root/'selected_brain_cells.tsv',[dict(sample=f['sample'],bytes=f['expected_bytes'],**f['annotations']) for f in new if f['kind']=='NEMO_ALLC'])
    write_json(root/'preparation.json',dict(created_at=now(),manifest_sha256=sha(root/'download_manifest.json'),
        script_sha256=sha(__file__),selected_bytes=spent,byte_ceiling=ceiling,selected_files=len(new),
        reused_files=len(reused),training_started=False,download_started=False,
        evidence_files={str(p.relative_to(EXPANSION)):sha(p) for p in list(META.glob('*soft.gz'))+list(DISC.glob('*')) if p.is_file() and p.suffix!='.part'}))
    print(json.dumps({k:v for k,v in manifest.items() if k!='files'},indent=2),flush=True)

if __name__=='__main__':main()
