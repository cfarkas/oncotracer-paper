#!/usr/bin/env python3
"""Validate source integrity, case links, evidence counts, annotation and outputs."""
import os,sys,subprocess,gzip,json,datetime,collections,zipfile,xml.etree.ElementTree as ET
from PIL import Image
from openpyxl import load_workbook
from common import *
from annotate import effect_group

def main():
    checks=[]
    def record(message):checks.append(message);print('PASS:',message,flush=True)
    manifest=read(ROOT/'raw_data/manifest.tsv');assert len(manifest)==44
    for r in manifest:
        p=Path(r['local']);s=Path(r['source']);a=p.stat();b=s.stat()
        assert not p.is_symlink() and (a.st_dev,a.st_ino)==(b.st_dev,b.st_ino)
        assert a.st_size==b.st_size==int(r['bytes'])
    prep=json.loads((ROOT/'provenance/preparation.json').read_text())
    assert digest(ROOT/'raw_data/manifest.tsv')==prep['raw_manifest_sha256']=='84d2e44c03a63bf646f07ce8c0f28b37327d303033e88d59b91641ef2cfb9da2'
    record('22 original TIFFs and 22 Motic containers retain source inode/size; original manifest unchanged.')
    annotation_manifest=read(ROOT/'raw_data/variant_annotations/manifest.tsv');assert len(annotation_manifest)==782
    for r in annotation_manifest:
        p=Path(r['local']);assert p.stat().st_size==int(r['bytes']) and digest(p)==r['sha256']
    for r in read(ROOT/'raw_data/variant_effects/manifest.tsv'):assert digest(r['local'])==r['sha256']
    for r in read(ROOT/'raw_data/alignments/manifest.tsv'):
        for kind in ['bam','bai']:assert Path(r['local_'+kind]).is_symlink() and Path(r['local_'+kind]).resolve()==Path(r['source_'+kind]).resolve()
    assert digest(ROOT/'raw_data/references/oncokb_cancer_gene_list.tsv')==prep['oncokb_sha256']
    refs=json.loads((ROOT/'raw_data/references/review_annotation_sources.json').read_text())
    assert digest(ROOT/'raw_data/references/clinvar_review_variants.xml')==refs['clinvar_xml_sha256']
    assert digest(ROOT/'raw_data/references/ncbi_review_genes.json')==refs['gene_summary_sha256']
    ref=json.loads((ROOT/'raw_data/references/clinvar_excerpt_source.json').read_text())
    assert digest(ROOT/'raw_data/references/clinvar_20261108_vus_excerpt.vcf.gz')==ref['local_sha256']
    assert ref['file_date']=='2026-11-08'
    record('All 782 original variant exports, effect excerpts, frozen references and BAM/BAI links pass integrity checks.')
    cases=read(ROOT/'source_data/cases.tsv');pairs=read(ROOT/'source_data/case_slide_pairs.tsv');fields=read(ROOT/'source_data/representative_fields.tsv')
    samples={r['sample'] for r in cases};assert len(cases)==len(samples)==17 and len(pairs)==21 and len(fields)==17
    assert collections.Counter(r['pathology_family'] for r in cases)=={'Follicular / small B-cell':2,'Hodgkin':3,'Large B-cell':11,'Mantle cell':1}
    assert {r['sample'] for r in fields}==samples
    cm={r['sample']:r for r in cases}
    for r in pairs:
        assert r['case_code']==cm[r['sample']]['case_code'] and r['slide_id'] in cm[r['sample']]['slide_ids'].split(';')
        assert any(m['primary_include']=='1' and m['kind']=='whole_slide_pyramidal_TIFF' and m['slide_id']==r['slide_id'] and m['case_code']==r['case_code'] for m in manifest)
    for r in fields:
        assert (r['sample'],r['slide_id'],r['case_code']) in {(p['sample'],p['slide_id'],p['case_code']) for p in pairs}
        assert r['pathologist_roi_validation']=='not_available'
    slide_python=os.environ.get('FIG3_SLIDE_PYTHON','LocalDisk66e19dbc80814b23/anaconda3/envs/lazyslide311/bin/python')
    subprocess.run([slide_python,str(ROOT/'scripts/validate_slides.py')],check=True)
    record('All 17 exact case links and 21 retained sections reconcile; 34 displayed image crops match fresh raw WSI reads.')
    rows=read(ROOT/'source_data/vus_characterization_all.tsv');core=[r for r in rows if r['core_cancer_genes']]
    assert len(rows)==18999 and len({r['variant_id'] for r in rows})==17390
    assert len({(r['sample'],r['variant_id']) for r in rows})==len(rows)
    with gzip.open(ROOT/'source_data/vus_raw_union.json.gz','rt') as f:raw=json.load(f)
    observed={(r['sample'],variant_id(tuple(r['key']))):r for r in raw}
    assert len(observed)==len(rows)
    for r in rows:
        original=observed[(r['sample'],r['variant_id'])]
        assert any(v.get('clinvar_classification','').lower().replace(' ','_')=='uncertain_significance' for v in [original['observed'],original['imputed']])
        assert r['origin']=='not_established' and r['clinical_confirmation']=='not_confirmed'
        assert effect_group(r['annotation_consequences'])==(r['effect_group'],r['sequence_impact_category'])
        if r['evidence_status']=='Imputation-supported only':
            assert float(r['imputed_GP'])>=.9 and float(r['imputed_INFO'])>=.3
    counts=read(ROOT/'source_data/vus_counts.tsv')
    assert [r['sample'] for r in counts]==[r['sample'] for r in cases]
    for c in counts:
        subset=[r for r in rows if r['sample']==c['sample']]
        assert len(subset)==int(c['vus_total'])
        assert sum(bool(r['core_cancer_genes']) for r in subset)==int(c['core_cancer_vus'])
        for field,status in [('caller_supported','Caller-supported'),('imputation_supported_only','Imputation-supported only'),('limited_ambiguous','Limited / ambiguous')]:assert sum(r['evidence_status']==status for r in subset)==int(c[field])
    assert len(core)==2227 and len({r['variant_id'] for r in core})==2085
    assert collections.Counter(r['evidence_status'] for r in core)=={'Limited / ambiguous':2105,'Imputation-supported only':122}
    effects=read(ROOT/'source_data/vus_cancer_effect_summary.tsv')
    assert sum(int(r['n_observations']) for r in effects)==len(core)
    for e in effects:assert int(e['n_observations'])==sum(r['cancer_effect_group']==e['effect_group'] and r['evidence_status']==e['evidence_status'] for r in core)
    assert sum(bool(r['gene_overlap_warning']) for r in core)==50
    prss=[r for r in core if r['variant_id']=='chr7:142752947:A>G'];assert len(prss)==7 and sum(r['evidence_status']=='Imputation-supported only' for r in prss)==3
    assert all(r['molecular_effect_genes']=='PRSS1' and not r['cancer_effect_genes'] and r['research_review_candidate']=='0' for r in prss)
    record('18,999 distinct case–alleles, 2,227 cancer-set observations, all evidence strata and plotted consequences reconcile; gene-overlap exclusion verified.')
    regression={'nonframeshift_insertion':'In-frame indel','nonframeshift_insertion;frameshift_deletion':'Frameshift','synonymous_SNV':'Synonymous','nonsynonymous_SNV':'Missense','splicing':'Splice region','splice_acceptor_region_variant':'Splice region','splice_donor_region_variant':'Splice region','splice_acceptor_variant':'Essential splice','splice_donor_variant':'Essential splice'}
    for term,expected in regression.items():assert effect_group(term)[0]==expected,(term,effect_group(term))
    record('Consequence checks distinguish frameshift/nonframeshift, synonymous/missense and essential/regional splice annotations.')
    updates=read(ROOT/'source_data/vus_classification_updates.tsv');assert len(updates)==7
    assert collections.Counter(r['latest_clinvar_classification'] for r in updates)=={'Likely_benign':2,'Conflicting_classifications_of_pathogenicity':5}
    review=read(ROOT/'source_data/vus_targeted_review.tsv');templates=read(ROOT/'source_data/vus_targeted_read_templates.tsv')
    assert len(review)==11 and len({r['variant_id'] for r in review})==11
    xml_records={e.attrib['VariationID']:e for e in ET.parse(ROOT/'raw_data/references/clinvar_review_variants.xml').getroot().findall('VariationArchive')}
    assert len({(r['sample'],r['variant_id'],r['template_hash']) for r in templates})==len(templates)
    for r in review:
        assert r['cancer_effect_genes'] and r['effect_group']=='Missense' and not r['gene_overlap_warning']
        assert r['evidence_status']=='Imputation-supported only' and r['latest_clinvar_classification']=='Uncertain_significance'
        assert number(r['population_AF_max']) is None or float(r['population_AF_max'])<.01
        assert r['clinvar_preferred_protein'] and r['imputed_GT']
        entry=xml_records[r['clinvar_url'].rstrip('/').split('/')[-1]]
        assert entry.attrib['VariationName']==r['clinvar_preferred_name']
        assert any(x.attrib.get('Assembly')=='GRCh38' and x.attrib.get('Chr')==r['chrom'].removeprefix('chr') and x.attrib.get('positionVCF')==r['pos'] and x.attrib.get('referenceAlleleVCF')==r['ref'] and x.attrib.get('alternateAlleleVCF')==r['alt'] for x in entry.findall('.//SequenceLocation'))
        tt=[t for t in templates if t['sample']==r['sample'] and t['variant_id']==r['variant_id']]
        assert len(tt)==int(r['bam_template_depth'])
        for allele,field in [('REF','bam_ref_templates'),('ALT','bam_alt_templates'),('OTHER','bam_other_templates')]:assert sum(t['allele']==allele for t in tt)==int(r[field])
        assert all(int(t['mapping_quality_min'])>=20 and int(t['base_quality_min'])>=20 for t in tt)
    assert sum(int(r['bam_alt_templates'])>0 for r in review)==4
    assert max(int(r['bam_template_depth']) for r in review)==4
    assert all(not (int(r['bam_template_depth'])>=10 and int(r['bam_alt_templates'])>=3) for r in review)
    record('All 11 transcript-resolved VUS, 22 quality-filtered read templates and 7 classification updates reconcile.')
    wb_receipt=json.loads((ROOT/'provenance/workbook.json').read_text())
    assert digest(ROOT/'Figure_3_VUS_characterization.xlsx')==wb_receipt['sha256']
    wb=load_workbook(ROOT/'Figure_3_VUS_characterization.xlsx',read_only=True,data_only=False)
    assert wb.sheetnames==list(wb_receipt['sheets'])==['Case_results','VUS_review','Cancer_effects','Cancer_VUS','Read_me']
    workbook_data={}
    for name,spec in wb_receipt['sheets'].items():
        ws=wb[name];n=0;workbook_data[name]=[]
        for row in ws.iter_rows():
            assert len(row)==spec['columns']
            assert not any(c.data_type=='f' for c in row)
            if n:workbook_data[name].append(dict(zip(spec['fields'],[c.value for c in row])))
            n+=1
        assert n==spec['rows']+1,(name,n)
    wb.close()
    case_counts={r['sample']:r for r in counts}
    for r in workbook_data['Case_results']:
        for field in ['vus_total','core_cancer_vus','caller_supported','imputation_supported_only','limited_ambiguous']:
            assert r[field]==int(case_counts[r['sample']][field])
    assert sum(r['classification_changes'] for r in workbook_data['Case_results'])==7
    core_by={(r['sample'],r['variant_id']):r for r in core}
    assert {(r['sample'],r['variant_id']) for r in workbook_data['Cancer_VUS']}==set(core_by)
    for r in workbook_data['Cancer_VUS']:
        original=core_by[r['sample'],r['variant_id']]
        for field in ['core_cancer_genes','cancer_effect_genes','cancer_effect_group','gene_overlap_warning','evidence_status','latest_clinvar_classification','classification_update']:
            assert (r[field] or '')==original[field]
        assert r['included_in_review']==('Yes' if original['research_review_candidate']=='1' else 'No')
    review_by={(r['sample'],r['variant_id']):r for r in review}
    assert {(r['sample'],r['variant_id']) for r in workbook_data['VUS_review']}==set(review_by)
    for r in workbook_data['VUS_review']:
        original=review_by[r['sample'],r['variant_id']]
        for field in ['bam_ref_templates','bam_alt_templates','bam_template_depth']:assert r[field]==int(original[field])
        for field in ['clinvar_preferred_name','variant_functional_effect','evidence_status','latest_clinvar_classification']:assert r[field]==original[field]
        if not original['population_AF_max']:assert r['population_AF_max']=='NA'
    assert sum(r['total'] for r in workbook_data['Cancer_effects'])==len(core)==2227
    for r in workbook_data['Cancer_effects']:
        assert r['total']==r['limited']+r['imputed']+r['caller']
        assert r['total']==sum(c['cancer_effect_group']==r['effect'] for c in core)
    render=json.loads((ROOT/'provenance/render.json').read_text())
    for name,sha in render['output_hashes'].items():assert digest(ROOT/name)==sha
    style=render.get('style',{})
    if style:
        assert not style['nonblack_text'] and not style['clipped_text'] and not style['histology_label_collisions'] and not style['table_text_overflow']
        assert all(r['weight']=='bold' and r['color']=='black' for r in style['number_labels'])
        assert len(style['scale_backings'])==34 and all(r['padding_pt']==1.2 for r in style['scale_backings'])
        assert len(style['evidence_keys']['B'])==3 and len(style['evidence_keys']['C'])==2
    with Image.open(ROOT/'Figure_3.png') as im:assert im.size==tuple(round(x*render['png_dpi']) for x in render['figure_size_inches'])
    info=subprocess.run(['pdfinfo',str(ROOT/'VUS_characterization_report.pdf')],check=True,capture_output=True,text=True).stdout
    assert 'Pages:           5' in info
    record(f"{len(wb_receipt['sheets'])} focused workbook sheets, figure dimensions/output hashes and the 5-page review report pass validation.")
    allowed={'raw_data','scripts','source_data','histology','legends','provenance','logs','Figure_3.pdf','Figure_3.svg','Figure_3.png','Figure_3_VUS_characterization.xlsx','VUS_characterization_report.pdf','README.txt','make_figure3.sh','run.sh'}
    published={'subpanels','Figure_3_legend.txt'}
    entries={p.name for p in ROOT.iterdir()}
    assert allowed <= entries <= allowed | published, (entries-allowed-published, allowed-entries)
    hashes={str(p.relative_to(ROOT)):digest(p) for p in sorted((ROOT/'scripts').glob('*.py'))}
    hashes.update({str(p.relative_to(ROOT)):digest(p) for p in [ROOT/'make_figure3.sh',ROOT/'run.sh',ROOT/'README.txt',ROOT/'legends/Figure_3_legend.txt']})
    record('Figure 3 contains only preserved raw inputs and the current H&E/VUS deliverables and reproduction files.')
    dump('provenance/validation.json',dict(status='PASS',validated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),checks=checks,code_and_document_hashes=hashes))
    print(f'PASS: {len(checks)} validation groups completed.')
if __name__=='__main__':main()
