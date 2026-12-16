#!/usr/bin/env python3
"""Export five focused sheets supporting Figure 3's main results."""
import json
from collections import Counter
from openpyxl import Workbook
from openpyxl.cell import WriteOnlyCell
from openpyxl.comments import Comment
from openpyxl.styles import Font,PatternFill,Alignment
from openpyxl.utils import get_column_letter
from common import *

NUMERIC={'vus_total','core_cancer_vus','caller_supported','imputation_supported_only','limited_ambiguous',
'classification_changes','imputed_GP','imputed_INFO','germline_DP','somatic_DP','population_AF_max',
'bam_ref_templates','bam_alt_templates','bam_template_depth','limited','imputed','caller','total'}
LABELS={
'sample':'Case','case_code':'Pathology case','diagnosis':'Reported diagnosis','specimen_organ':'Specimen organ',
'representative_slide':'Displayed H&E slide','vus_total':'VUS candidates (source snapshot)',
'core_cancer_vus':'Cancer-set VUS candidates','caller_supported':'Caller-supported',
'imputation_supported_only':'Imputation-supported only','limited_ambiguous':'Limited / ambiguous',
'classification_changes':'Changed ClinVar classifications','gene':'Gene','variant_id':'Variant (GRCh38)',
'clinvar_preferred_name':'Transcript / cDNA / protein','cancer_roles':'Cancer-gene role',
'biological_function':'Gene function','effect_group':'Sequence consequence','variant_functional_effect':'Variant functional effect',
'evidence_status':'Genotype evidence','imputed_genotype':'Imputed genotype','imputed_GP':'Imputation GP','imputed_INFO':'Imputation INFO',
'bam_ref_templates':'REF templates','bam_alt_templates':'ALT templates','bam_template_depth':'Template depth',
'bam_read_assessment':'Read evidence assessment','population_AF_max':'Population AF (maximum)',
'latest_clinvar_classification':'Current ClinVar classification','latest_review_status':'ClinVar review status',
'clinvar_url':'ClinVar record','effect':'Consequence group','limited':'Limited / ambiguous',
'imputed':'Imputation-supported only','caller':'Caller-supported','total':'Total case–allele observations',
'core_cancer_genes':'Overlapping cancer-set genes','cancer_effect_genes':'Genes assigned the sequence effect',
'cancer_effect_group':'Cancer-set consequence group','sequence_annotation':'Sequence annotation',
'germline_DP':'Germline-caller depth','germline_AD':'Germline-caller REF,ALT reads',
'somatic_DP':'Somatic-caller depth','somatic_AD':'Somatic-caller REF,ALT reads',
'population_frequency_flag':'Population frequency availability','classification_update':'Classification audit',
'gene_overlap_warning':'Gene-attribution qualification','included_in_review':'Included in focused review',
'item':'Topic','value':'Definition / interpretation'}

CASE_FIELDS=['sample','case_code','diagnosis','specimen_organ','representative_slide','vus_total','core_cancer_vus',
    'caller_supported','imputation_supported_only','limited_ambiguous','classification_changes']
REVIEW_FIELDS=['sample','gene','diagnosis','variant_id','clinvar_preferred_name','cancer_roles','biological_function',
    'effect_group','variant_functional_effect','evidence_status','imputed_genotype','imputed_GP','imputed_INFO',
    'bam_ref_templates','bam_alt_templates','bam_template_depth','bam_read_assessment','population_AF_max',
    'latest_clinvar_classification','latest_review_status','clinvar_url']
CANCER_FIELDS=['sample','diagnosis','variant_id','core_cancer_genes','cancer_effect_genes','cancer_effect_group',
    'gene_overlap_warning','sequence_annotation','cancer_roles','evidence_status','imputed_GP','imputed_INFO',
    'germline_DP','germline_AD','somatic_DP','somatic_AD','population_AF_max','population_frequency_flag',
    'latest_clinvar_classification','classification_update','included_in_review','clinvar_url']


def main():
    wb=Workbook(write_only=True);receipt={}
    def sheet(name,rows,fields,tab_color='3572A5'):
        ws=wb.create_sheet(name);ws.freeze_panes='B2';ws.sheet_view.showGridLines=False
        ws.sheet_properties.tabColor=tab_color
        ws.auto_filter.ref=f'A1:{get_column_letter(len(fields))}{len(rows)+1}'
        if name=='Read_me':ws.auto_filter.ref=None
        for i,k in enumerate(fields,1):
            width=19
            if k in ['sample','gene','case_code']:width=16
            if k=='variant_id':width=31
            if k in ['diagnosis','sequence_annotation','clinvar_preferred_name','biological_function','variant_functional_effect','gene_overlap_warning','bam_read_assessment']:width=44
            if k in ['evidence_status','latest_clinvar_classification','latest_review_status','classification_update','cancer_roles','core_cancer_genes','cancer_effect_genes']:width=30
            if k=='clinvar_url':width=53
            if k=='item':width=26
            if k=='value':width=105
            ws.column_dimensions[get_column_letter(i)].width=width
        head=[]
        for field in fields:
            c=WriteOnlyCell(ws,LABELS[field]);c.font=Font(bold=True,color='FFFFFF');c.fill=PatternFill('solid',fgColor='3572A5')
            c.alignment=Alignment(wrap_text=True,vertical='center');c.comment=Comment('Source field: '+field,'Figure 3');head.append(c)
        ws.append(head);ws.row_dimensions[1].height=44
        for ri,row in enumerate(rows,2):
            values=[]
            if name=='Read_me':ws.row_dimensions[ri].height=56
            elif name=='VUS_review':ws.row_dimensions[ri].height=58
            else:ws.row_dimensions[ri].height=30
            for field in fields:
                v=row.get(field,'');n=number(v) if field in NUMERIC else None
                if n is not None:v=int(n) if n.is_integer() else n
                elif field=='population_AF_max' and not v:v='NA'
                c=WriteOnlyCell(ws,v)
                if isinstance(v,str):
                    assert len(v)<=32767
                    c.data_type='s'
                c.font=Font(name='Calibri',size=11,color='000000',bold=(n is not None or field in ['sample','gene']))
                if ri%2==0:c.fill=PatternFill('solid',fgColor='F2F6F8')
                c.alignment=Alignment(vertical='top',wrap_text=True)
                if field=='clinvar_url' and v:c.hyperlink=v;c.font=Font(color='157EA4',underline='single')
                if field=='population_AF_max' and n is not None:c.number_format='0.0000%'
                values.append(c)
            ws.append(values)
        receipt[name]={'rows':len(rows),'columns':len(fields),'fields':fields}

    cases=read(ROOT/'source_data/cases.tsv');cm={r['sample']:r for r in cases}
    counts={r['sample']:r for r in read(ROOT/'source_data/vus_counts.tsv')}
    images={r['sample']:r for r in read(ROOT/'source_data/representative_fields.tsv')}
    updates=Counter(r['sample'] for r in read(ROOT/'source_data/vus_classification_updates.tsv'))
    display=json.loads((ROOT/'provenance/render.json').read_text()).get('style',{}).get('display_case_order',list(cm))
    assert set(display)==set(cm)
    case_rows=[]
    for sample in display:
        c=cm[sample]
        case_rows.append(dict(sample=sample,case_code=c['case_code'],diagnosis=c['short_diagnosis'],specimen_organ=c['specimen_organ'],
            representative_slide=images[sample]['slide_id'],classification_changes=updates[sample],
            **{k:counts[sample][k] for k in ['vus_total','core_cancer_vus','caller_supported','imputation_supported_only','limited_ambiguous']}))
    sheet('Case_results',case_rows,CASE_FIELDS)

    review=read(ROOT/'source_data/vus_targeted_review.tsv')
    review_rows=[dict(r,gene=r['cancer_effect_genes'],diagnosis=cm[r['sample']]['short_diagnosis']) for r in sorted(review,key=lambda r:r['cancer_effect_genes'])]
    sheet('VUS_review',review_rows,REVIEW_FIELDS,'AF4F80')

    effect_rows=read(ROOT/'source_data/vus_cancer_effect_summary.tsv')
    effects=[]
    for effect in ['Missense','Noncoding','Synonymous','Stop gained','Essential splice','In-frame indel','Frameshift','Start / stop lost','Other gene / unresolved']:
        cc={r['evidence_status']:int(r['n_observations']) for r in effect_rows if r['effect_group']==effect}
        row=dict(effect=effect,limited=cc.get('Limited / ambiguous',0),imputed=cc.get('Imputation-supported only',0),caller=cc.get('Caller-supported',0))
        row['total']=row['limited']+row['imputed']+row['caller'];effects.append(row)
    sheet('Cancer_effects',effects,['effect','limited','imputed','caller','total'])

    cancer=[r for r in read(ROOT/'source_data/vus_cancer_characterization.tsv') if r['core_cancer_genes']]
    cancer.sort(key=lambda r:(r['research_review_candidate']!='1',r['evidence_status']=='Limited / ambiguous',r['sample'],r['variant_id']))
    cancer_rows=[dict(r,diagnosis=cm[r['sample']]['short_diagnosis'],sequence_annotation=r['clinvar_preferred_name'] or r['full_transcript_annotation'] or r['genomic_HGVS'],
        included_in_review='Yes' if r['research_review_candidate']=='1' else 'No') for r in cancer]
    sheet('Cancer_VUS',cancer_rows,CANCER_FIELDS)

    notes=[
        ('Contents','Case_results: cases and counts (A/B). VUS_review: 11 focused variants (D). Cancer_effects: plotted consequences (C). Cancer_VUS: all 2,227 observations in the defined cancer-gene set, including weak calls and gene-overlap qualifications.'),
        ('Original VUS counts','The 18,999 case–allele observations (17,390 distinct alleles) use the exact Uncertain_significance label in the preserved 25 Oct 2026 source snapshot. These are candidates, not confirmed pathogenic variants or tumor mutation burden.'),
        ('Genotype evidence','Caller-supported: source FILTER=PASS, DP>=10 and ALT reads>=3; germline caller also GQ>=20. Imputation-supported only: source support status with GP>=0.9 and INFO>=0.3. Other candidates remain Limited / ambiguous.'),
        ('Cancer-gene definition','Frozen OncoKB ONCOGENE/TSG/dual role, or membership in its COSMIC CGC v99 column. Panel-only genes outside that set are excluded from this workbook. Positional overlaps are retained with explicit gene-attribution qualifications; they are not assumed protein effects in the cancer gene.'),
        ('Focused review','All 11 review variants are imputed missense candidates. REF/ALT counts are distinct templates from the original BAMs, MQ>=20/BQ>=20. Depth ranges 0–4; none meets depth>=10 plus ALT>=3. Zero coverage is not a reference genotype.'),
        ('Functional interpretation','Cancer-gene membership and a sequence change do not establish oncogenicity, functional gain/loss, lymphoma causality or treatment relevance. Functional effect and germline/somatic origin remain unresolved; every candidate is unconfirmed.'),
        ('Classification and frequency','Current ClinVar fields use 8 Nov 2026. Seven source VUS have changed classification; per-case counts flag these and Cancer_VUS keeps current classifications for its included alleles. AF is the maximum available ESP/ExAC/1000 Genomes value; NA means unavailable, not rare.'),
        ('Histology pairing','The displayed H&E field is linked by exact biopsy year/number. Pathologist ROI validation, sequenced-block identity and patient independence are not established. Diagnoses are report-derived.'),
        ('Complete data and sources','Full cohort variants, the seven classification-update records, original annotations, image coordinates and read-template audits remain in source_data/. Methods and primary-source citations: legends/Figure_3_legend.txt. Detailed 11-variant interpretation: VUS_characterization_report.pdf.')]
    sheet('Read_me',[dict(item=k,value=v) for k,v in notes],['item','value'],'777D82')
    assert len(case_rows)==17 and len(review_rows)==11 and len(cancer_rows)==2227
    assert sum(r['total'] for r in effects)==2227 and sum(int(r['vus_total']) for r in case_rows)==18999
    dest=ROOT/'Figure_3_VUS_characterization.xlsx';wb.save(dest)
    dump('provenance/workbook.json',dict(sheets=receipt,sha256=digest(dest),scope='Five figure-focused sheets; full technical/audit/source tables remain in source_data.',
        cancer_scope='Defined cancer-gene set only; panel-only genes outside the figure definition are excluded.',n_sheets=5))
    print(f'Saved {dest.name}: 5 focused sheets; 17 cases, 11 review variants, 2,227 cancer-set observations.')
if __name__=='__main__':main()
