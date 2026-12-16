"""Map donor-audited adult profiles to the existing, genome-checked ONT regions."""
import csv
import gzip
import re

import numpy as np
from observations import FIG, HERE, OUT, core, store_array

INPUT = HERE / 'inputs'
DATA = FIG / 'blood_menet'
ER = DATA / 'retrained_20261125/inputs'
MATRIX = INPUT / 'GSE54647_series_matrix.txt.gz'
PLATFORM = INPUT / 'GPL18246_family.soft.gz'
MAPPING = DATA / 'refined_20261121/cache/probe_coordinates.npz'
SALAS = DATA / 'metadata/GSE167998_family.soft.gz'


def table(stream, tag):
    for line in stream:
        if line.strip() == tag:
            return
    raise ValueError(f'Missing GEO table {tag}')


def read_custom():
    with gzip.open(PLATFORM, 'rt') as f:
        table(f, '!platform_table_begin')
        probes = {r['ID'] for r in csv.DictReader(f, delimiter='\t') if r['ID'].startswith('cg')}
    with np.load(MAPPING) as z:
        lookup = {p:int(i) for p,i in zip(z['probe'],z['feature']) if p in probes}
    with gzip.open(SALAS, 'rt') as f:
        old = [line.split(' = ',1)[1] for line in f if line.startswith('!Sample_title = ')]
    # Donor IDs may recur in other cell preparations. Screen all fitted-study titles.
    old_donors = {d for l in old for d in re.findall(r'\d{4,5}',l)}
    with gzip.open(MATRIX, 'rt') as f:
        header = {}
        for row in csv.reader(f,delimiter='\t'):
            if not row:
                continue
            if row[0]=='!series_matrix_table_begin':
                break
            if row[0].startswith('!Sample_'):
                header.setdefault(row[0], []).append(row[1:])
        ids = header['!Sample_geo_accession'][0]
        chosen,rows=[],[]
        for i,title in enumerate(header['!Sample_title'][0]):
            hit = re.search(r'\((Baso|Eos)(\d+)\)',title,re.I)
            if not hit:
                continue
            cell = 'Basophil' if hit[1].lower()=='baso' else 'Eosinophil'
            repeated = hit[2] in old_donors
            assert 'disease state: normal' in [r[i] for r in header['!Sample_characteristics_ch1']]
            rows.append(dict(study='GSE54647',id=ids[i],donor=hit[2],cell_type=cell,context='MACS purified adult blood, custom GoldenGate assay',
                             role='exclude_shared_donor' if repeated else 'partial_marker_reference',
                             source='https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE54647'))
            if not repeated:
                chosen.append((ids[i],cell,hit[2]))
        reader=csv.DictReader(f,delimiter='\t')
        assert set(reader.fieldnames[1:])==set(ids)
        values = []
        features = []
        for row in reader:
            probe = row['ID_REF']
            if probe in lookup:
                features.append(lookup[probe])
                values.append([float(row[s]) for s,_,_ in chosen])
    assert len(chosen)==4 and all(c=='Basophil' for _,c,_ in chosen)
    assert len(features)==len(set(features))==89
    data = np.asarray(values,dtype='float32').T
    assert np.all((data>=0)&(data<=1))
    return np.asarray(features),data,rows


def main():
    ix,baso,rows=read_custom()
    erythroid = core.read_tsv(ER/'additional_reference_manifest.tsv')
    assert len(erythroid)==12 and all(x['developmental_stage']=='adult' and x['fine']=='' and x['role']=='auxiliary_broad_only' for x in erythroid)
    with np.load(ER/'references.npz') as z:
        pick = [list(z['id']).index(r['id']) for r in erythroid]
        eryth = z['beta'][pick]
        feature_ids = z['features']
    base=core.load_references()
    assert np.array_equal(feature_ids,base['features'])
    for r in erythroid:
        rows.append(dict(study='GSE56491',id=r['id'],donor=r['group'],cell_type='Erythroid lineage',context='Adult marrow CD34-derived cultured erythroblast',
                         role='lineage_only_decoder_variation',source=r['matrix_url']))
    esm = (base['study']=='GSE35069') & (base['fine']=='Eosinophil')
    assert esm.sum()==6 and np.all(base['role'][esm]=='external_sorted_test')
    for i in np.flatnonzero(esm):
        rows.append(dict(study='GSE35069',id=base['id'][i],donor=base['group'][i],cell_type='Eosinophil',context='Healthy adult sorted peripheral blood',
                         role='held_out_in_primary_benchmark; donor-disjoint reciprocal study experiment only',source='https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE35069'))
    assert not {r['id'] for r in rows if r['study'] in ('GSE56491','GSE54647')} & set(base['id'][core.eligible(base)])
    store_array(OUT/'adult_reference_data.npz',basophil_regions=ix,basophils=baso,adult_erythroid=eryth,
                adult_eosinophils=base['beta'][esm],eosinophil_ids=base['id'][esm])
    core.write_tsv(OUT/'adult_reference_inventory.tsv',rows)
    core.write_json(OUT/'reference_preparation.json',dict(
        study_design='Repeated donor codes excluded across the related Accomando/Salas cohorts. Adult donor descriptions are from PMID 24598480. Donor identity was not genotyped.',
        erythroid='GSE56491 is a cultured adult erythroid lineage source, not a second freshly isolated progenitor cohort. No fine labels are assigned.',
        eosinophils='Six Reinius donors remain external for the promotion comparison. A separate reciprocal experiment fits them only when testing the entire Salas study.',
        confirmed_regions=len(ix),inputs=[core.stamp(p) for p in [MATRIX,PLATFORM,MAPPING,SALAS,ER/'additional_reference_manifest.tsv',ER/'references.npz',core.REFERENCES]],
        source_urls=['https://ftp.ncbi.nlm.nih.gov/geo/series/GSE54nnn/GSE54647/matrix/GSE54647_series_matrix.txt.gz',
                     'https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPL18nnn/GPL18246/soft/GPL18246_family.soft.gz',
                     'https://doi.org/10.1186/gb-2014-15-3-r50','https://doi.org/10.1186/s13073-014-0122-2','https://doi.org/10.1371/journal.pone.0041361'],
        outputs=[core.stamp(OUT/'adult_reference_data.npz'),core.stamp(OUT/'adult_reference_inventory.tsv')]))
    print('Prepared four targeted basophils, twelve lineage-only cultured erythroblasts, and six protected eosinophils.',flush=True)

if __name__=='__main__':
    main()
