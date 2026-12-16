#!/usr/bin/env python3
"""Rebuild case links and VUS observations only from preserved raw inputs."""
import json,gzip,re
from collections import Counter,defaultdict
from common import *

def caller_supported(o):
    gt=re.split(r'[/|]',o.get('germline_GT',''))
    ad=[number(x) for x in o.get('germline_AD','').split(',')]
    direct=(o.get('alt') in gt and o.get('germline_filter')=='PASS' and
            (number(o.get('germline_DP')) or 0)>=10 and (number(o.get('germline_GQ')) or 0)>=20 and
            len(ad)==2 and ad[1] is not None and ad[1]>=3)
    sad=[number(x) for x in o.get('somatic_AD','').split(',')]
    somatic=(o.get('alt') in re.split(r'[/|]',o.get('somatic_GT','')) and o.get('somatic_filter')=='PASS' and
             (number(o.get('somatic_DP')) or 0)>=10 and len(sad)==2 and sad[1] is not None and sad[1]>=3)
    return bool(direct or somatic)

def main():
    manifest=read(ROOT/'raw_data/manifest.tsv')
    slides=[r for r in manifest if r['kind']=='whole_slide_pyramidal_TIFF']
    sample_dirs={p.name:p for p in (ROOT/'raw_data/variant_annotations').iterdir() if p.is_dir()}
    pathology={r['case_code']:r for r in read(ROOT/'raw_data/pathology/biopsy_database_sanitized.csv',',','latin1')}
    registry={}
    for record in read(ROOT/'raw_data/patient_metadata.csv',','):
        for observation in json.loads(record['ffpe_observations_json'] or '[]'):
            m=observation['metadata']
            if m['sample'] in sample_dirs:
                assert m['sample'] not in registry;registry[m['sample']]=m
    cases=[];pairs=[]
    for sample,m in registry.items():
        ss=[s for s in slides if s['case_code']==m['case_code'] and s['primary_include']=='1']
        assert ss,f'No exact retained H&E case link: {sample}'
        p=pathology[m['case_code']];diagnosis=m['diagnosis_category_1']
        case=dict(library_id='FFPE:'+sample,sample=sample,case_code=m['case_code'],pathology_family=family(diagnosis),
            diagnosis=diagnosis,short_diagnosis=short_diagnosis(diagnosis),final_diagnosis=m['final_diagnosis'],
            specimen_organ=m['specimen_organ'],age_years=m['age_years'],microscopy_report=p['microscopic_summary_en'],
            slide_ids=';'.join(sorted(s['slide_id'] for s in ss)),n_sections=len(ss),
            sequenced_block_match='not_established',patient_independence='not_established')
        cases.append(case)
        for s in ss:
            folder=Path(s['source']).parent.name
            ini=ROOT/'raw_data/scanner_metadata'/folder/'info.ini'
            match=re.search(r'^scale\s*=\s*([0-9.]+)',ini.read_text(errors='replace'),re.M)
            assert match
            pairs.append(dict(sample=sample,case_code=m['case_code'],slide_id=s['slide_id'],image=s['local'],
                source_mpp=float(match[1]),source_bytes=s['bytes'],scanner_metadata=str(ini),
                join_basis='exact_registry_year_and_biopsy_number',primary_include=1))
    cases.sort(key=lambda r:(ORDER.index(r['pathology_family']),r['sample']))
    assert len(cases)==17 and sum(r['n_sections'] for r in cases)==21
    write('source_data/cases.tsv',cases);write('source_data/case_slide_pairs.tsv',pairs)
    refs=read(ROOT/'raw_data/references/oncokb_cancer_gene_list.tsv')
    gene_ref={r['Hugo Symbol']:r for r in refs};aliases=defaultdict(set)
    for r in refs:
        for alias in r['Gene Aliases'].split(', '):
            if alias:aliases[alias].add(r['Hugo Symbol'])
    union=[];raw_union=[];summaries=[]
    for case in cases:
        sample=case['sample'];folder=sample_dirs[sample]
        observed={key(r):r for r in rows_gz(folder/f'{sample}.observed_clinvar.tsv.gz')}
        imputed={}
        for path in sorted(folder.glob('*.clinvar_nonreference.tsv.gz')):
            for r in rows_gz(path):
                k=key(r);assert k not in imputed;imputed[k]=r
        candidates={k for source in [observed,imputed] for k,r in source.items() if r['clinvar_classification'].strip().lower().replace(' ','_')=='uncertain_significance'}
        sample_rows=[]
        for k in sorted(candidates):
            o=observed.get(k,{});i=imputed.get(k,{})
            for r in [o,i]:
                if r:assert r['clinvar_classification'].strip().lower().replace(' ','_')=='uncertain_significance'
            gg=genes(o.get('gene',''))|genes(i.get('gene',''))
            mapped={g if g in gene_ref else next(iter(aliases[g])) if len(aliases[g])==1 else g for g in gg}
            listed=sorted(mapped&gene_ref.keys())
            core=[g for g in listed if gene_ref[g]['Gene Type'] in ['ONCOGENE','TSG','ONCOGENE_AND_TSG'] or gene_ref[g]['COSMIC CGC (v99)']=='Yes']
            heme=[g for g in listed if gene_ref[g]['MSK-HEME']=='Yes' or gene_ref[g]['FOUNDATION ONE HEME']=='Yes']
            direct=caller_supported(o)
            imp=(i.get('evidence_status')=='supported_imputed' or o.get('imputation_state')=='alternate_supported')
            status='Caller-supported' if direct else 'Imputation-supported only' if imp else 'Limited / ambiguous'
            row=dict(sample=sample,case_code=case['case_code'],pathology_family=case['pathology_family'],variant_id=variant_id(k),
                chrom='chr'+k[0],pos=k[1],ref=k[2],alt=k[3],genes=';'.join(sorted(mapped)),
                cancer_list_genes=';'.join(listed),core_cancer_genes=';'.join(core),hematologic_panel_genes=';'.join(heme),
                cancer_roles=';'.join(f'{g}:{gene_ref[g]["Gene Type"] or "not_assigned"}' for g in listed),
                source_clinvar_classification='Uncertain_significance',clinvar_allele_id=i.get('clinvar_allele_id') or o.get('clinvar_allele_id',''),
                source_consequence=';'.join(sorted({r.get('consequence','') for r in [o,i]}-{'','.'})),
                source_condition=i.get('condition') or o.get('condition',''),source_review=i.get('clinvar_review') or o.get('clinvar_review',''),
                source_review_stars=max(int(r.get('review_stars') or 0) for r in [o,i]),
                evidence_status=status,caller_supported=int(direct),imputation_supported=int(imp),
                observed_call_present=int(bool(o)),imputed_call_present=int(bool(i)),
                observed_evidence_tier=o.get('evidence_tier',''),imputed_evidence_status=i.get('evidence_status',''),
                germline_DP=o.get('germline_DP',''),germline_GQ=o.get('germline_GQ',''),germline_AD=o.get('germline_AD',''),
                germline_filter=o.get('germline_filter',''),somatic_DP=o.get('somatic_DP',''),somatic_AD=o.get('somatic_AD',''),somatic_VAF=o.get('somatic_VAF',''),
                imputed_GP=i.get('called_GP') or o.get('imputed_GP',''),imputed_INFO=i.get('INFO') or o.get('imputed_INFO',''),
                clinical_confirmation='not_confirmed',origin='not_established')
            sample_rows.append(row);raw_union.append(dict(sample=sample,key=k,observed=o,imputed=i))
        union.extend(sample_rows);cc=Counter(r['evidence_status'] for r in sample_rows)
        summaries.append(dict(sample=sample,pathology_family=case['pathology_family'],vus_total=len(sample_rows),
            caller_supported=cc['Caller-supported'],imputation_supported_only=cc['Imputation-supported only'],limited_ambiguous=cc['Limited / ambiguous'],
            cancer_list_vus=sum(bool(r['cancer_list_genes']) for r in sample_rows),core_cancer_vus=sum(bool(r['core_cancer_genes']) for r in sample_rows)))
        print(sample,len(sample_rows),'VUS;',summaries[-1]['core_cancer_vus'],'core-cancer observations;',dict(cc),flush=True)
    write('source_data/vus_observations.tsv',union);write('source_data/vus_counts.tsv',summaries)
    with gzip.open(ROOT/'source_data/vus_raw_union.json.gz','wt') as f:json.dump(raw_union,f)
    dump('provenance/preparation.json',dict(n_cases=len(cases),n_sections=len(pairs),n_vus_observations=len(union),
        n_unique_vus=len({r['variant_id'] for r in union}),n_cancer_gene_list=len(refs),
        n_core_cancer_observations=sum(bool(r['core_cancer_genes']) for r in union),
        source_classification='Exact Uncertain_significance in preserved ClinVar-annotated source exports; duplicates removed by sample and exact allele.',
        cancer_core_definition='OncoKB gene role ONCOGENE, TSG, or ONCOGENE_AND_TSG, or membership in the explicitly labeled COSMIC CGC v99 column.',
        cancer_list_definition='All 1,247 genes in the frozen public OncoKB cancer-gene list; panel membership alone is not validated driver evidence.',
        caller_gate='Source caller FILTER=PASS, DP>=10 and >=3 alternate reads; germline caller additionally GQ>=20. Candidate calls, not independent BAM or clinical confirmation.',
        imputation_gate='Source supported_imputed / alternate_supported: GP>=0.9, INFO>=0.3 with source consistency gates.',
        raw_manifest_sha256=digest(ROOT/'raw_data/manifest.tsv'),oncokb_sha256=digest(ROOT/'raw_data/references/oncokb_cancer_gene_list.tsv')))
if __name__=='__main__':main()
