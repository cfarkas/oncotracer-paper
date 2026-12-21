"""Render a private NCBI planning workbook from the verified full inventory."""
import json
import os
import tempfile
from pathlib import Path

import xlsxwriter
from openpyxl import load_workbook

from inventory import OUT, require, table
from ncbi_all import DEST, digest

NCI = 'https://datasharing.cancer.gov/post/Process/non-NIH-funded-study-submission/'
NIH = 'https://grants.nih.gov/policy-and-compliance/policy-topics/sharing-policies/gds/completing-institutional-certification-form'
SSM = 'https://www.ncbi.nlm.nih.gov/gap/docs/submissionguide/'
SRA = 'https://www.ncbi.nlm.nih.gov/sra/docs/submitdbgap/'
GEO = 'https://www.ncbi.nlm.nih.gov/geo/info/seq.html'
BOOK = 'OncoTracerAI_NCBI_review.xlsx'


def workbook(path):
    report = json.loads((DEST/'report.json').read_text())
    title = json.loads((OUT/'ega_local/metadata/study.json').read_text())['title']
    lib = table(DEST/'libraries_for_review.tsv')
    obs = table(DEST/'specimens_for_review.tsv')
    products = table(DEST/'processed_files.tsv')
    original = table(DEST/'all_original_files.tsv')
    raw = report['original_plan']
    n = report['platforms']
    require({x['library_id'] for x in lib} == {x['library_id'] for x in products} ==
            {x['library_id'] for x in original},'Incomplete library list')
    require({x['sample_id'] for x in lib} == {x['SAMPLE_ID'] for x in obs},'Incomplete specimen list')
    require({x['file'] for x in products} == {p.name for p in (DEST/'measurements').iterdir()},
            'Unexpected measurements')
    for r in products:
        require(digest(DEST/'measurements'/r['file']) == r['sha256'],'Changed measurement')
    info = [
        ('Study','OncoTracerAI. '+title),
        ('Principal investigator','Carlos Alejandro Farkas Pool, Universidad Católica de la Santísima Concepción. Email LocalContact78ae6a191da572eb.'),
        ('Local sponsor','Hospital LocalLocalebdd7cf16983aa5b Grant Benavente, Chile. Confirm the submitting institution and all contributing sites.'),
        ('Study design','Observational study of low-pass whole-genome sequencing in cancer and comparison specimens. The two sequencing platforms overlap for a subset of specimens.'),
        ('Study size',f"{len(obs)} specimens, {len(lib)} libraries and {report['acquisitions']} acquisition groups. {n['ONT']} Oxford Nanopore libraries and {n['Illumina']} Illumina libraries. Every library is included."),
        ('Participants',f"{report['linked_specimens']} specimens have confirmed links to {report['known_donors']} donors. {report['unresolved_specimens']} await linkage. The total participant count is unresolved."),
        ('Controlled reads',f"{raw['primary_fastq']} primary FASTQ files. {raw['ask_archive']:,} additional instrument BAM, signal and failed-read files require an archive decision. These are indexed in Originals and held in the existing restricted workspace."),
        ('Processed results',f"{len(products)} numerical tables. All {len(lib)} libraries have coverage. All {n['ONT']} nanopore libraries also have CpG modification counts. The files contain no read sequences. Individual tracks can still be sensitive."),
        ('Requested access','Controlled access for original files. Retain individual measurements under restricted access unless explicit permissions and repository eligibility are confirmed.'),
        ('Protocol','CEC-SSC 26-03-16. The parent consent specifies restricted access. Confirm each consent group and any archival waiver with the reviewing institution.'),
        ('Subject mapping','Review blank subject IDs with the institution. The same ID is used for repeated specimens from a confirmed donor. Keep each acquisition linked to its actual library.'),
        ('Funding and contacts','Confirm the funding mechanism and award, secondary contact, institutional signing official, acknowledgments and publication status.'),
        ('Institutional certification','Pending. Confirm data use limitations, consent groups, authority to share internationally and permission for aggregate results. No signature is implied.'),
        ('Dates and accessions','The participating institution and repository must agree on deposit and release dates. There is no confirmed NCBI or EGA accession for this submission.'),
        ('Instrument metadata','MinION Mk1D, FLO-MIN114, SQK-RBK114-24, single reads. The Illumina libraries are paired. Confirm the exact Illumina instrument models before registration.'),
        ('Coverage','GRCh38 autosomes. Aligned base totals in non-overlapping 100 kb windows, with zero-based starts and exclusive ends. Use the actual length of the terminal window.'),
        ('Methylation','GRCh38 autosomal CpGs. Retain 1 kb windows with at least five confident observations. Fields count canonical cytosine, 5-methylcytosine and 5-hydroxymethylcytosine. An absent interval has insufficient data.'),
        ('File review','Check original names and read headers before any transfer. EGA-encrypted copies and reference-only projections are excluded from the list of original SRA reads.'),
        ('NCI study request',NCI),('Institutional forms',NIH),('Subject and sample records',SSM),
        ('Controlled sequencing',SRA),('GEO requirements',GEO)]
    tabs = [('Specimens',obs,[21,31,28,34,13,30,24]),
            ('Libraries',lib,[21,21,16,13,23,18,16,18,42,42,18]),
            ('Originals',original,[21,21,27,14,18,57,18,40,74,24,21]),
            ('Processed',products,[22,42,23,14,18,15,75])]
    with xlsxwriter.Workbook(str(path),{'strings_to_formulas':False,'strings_to_urls':False}) as wb:
        fmt=lambda **kw:wb.add_format({'font_name':'Calibri','font_size':11,'valign':'vcenter',**kw})
        top=fmt(bold=True,bg_color='#163852',font_color='#FFFFFF',font_size=13)
        header=fmt(bold=True,bg_color='#DCEBF0')
        note=fmt(text_wrap=True)
        key=fmt(bold=True,text_wrap=True,bg_color='#E9F1F5')
        warn=fmt(text_wrap=True,bold=True,font_color='#9C3500',bg_color='#FFF1DF')
        link=fmt(font_color='#205C7A',underline=True,text_wrap=True)
        num=fmt(num_format='#,##0')
        home=wb.add_worksheet('Study')
        home.hide_gridlines(2)
        home.set_column(0,0,28)
        home.set_column(1,1,99)
        home.merge_range('A1:B1','OncoTracerAI    |    NCBI study registration review',top)
        home.merge_range('A2:B2','Private working copy. No files have been submitted. Do not upload this workbook.',warn)
        home.set_row(0,28)
        home.set_row(1,24)
        home.freeze_panes(2,1)
        for i,(label,value) in enumerate(info,2):
            home.set_row(i,48 if len(value)>165 else 36)
            home.write(i,0,label,key)
            if value.startswith('https://'):
                home.write_url(i,1,value,link,value)
            else:
                home.write(i,1,value,note)
        home.fit_to_pages(1,1)
        home.set_paper(9)
        for name,rows,widths in tabs:
            ws=wb.add_worksheet(name)
            ws.freeze_panes(1,2)
            ws.hide_gridlines(2)
            ws.set_row(0,26)
            cols=list(rows[0])
            require(len(cols)==len(widths),'Column count mismatch in '+name)
            for j,k in enumerate(cols):
                ws.set_column(j,j,widths[j])
                ws.write(0,j,k,header)
            for i,r in enumerate(rows,1):
                for j,k in enumerate(cols):
                    v=r[k]
                    if k in {'rows','total','libraries','bytes','acquisitions','fastq_primary','original_files'}:
                        ws.write_number(i,j,int(v),num)
                    else:
                        ws.write_string(i,j,v,warn if (k=='SUBJECT_ID' and not v) or v=='flagged' else note)
            ws.autofilter(0,0,len(rows),len(cols)-1)
            ws.repeat_rows(0)
            ws.set_landscape()
            ws.fit_to_pages(1,0)
    audit = load_workbook(path,read_only=True)
    for name,rows,_ in tabs:
        current=list(audit[name].values)
        require(len(current)==len(rows)+1 and list(current[0])==list(rows[0]),'Wrong worksheet shape')
        for rawrow,saved in zip(rows,current[1:]):
            require(list(rawrow.values()) == [str(v) if v is not None else '' for v in saved],
                    'Workbook data changed on export')
    audit.close()


if __name__ == '__main__':
    os.umask(0o077)
    with tempfile.TemporaryDirectory(dir=DEST) as tmp:
        draft=Path(tmp)/BOOK
        workbook(draft)
        draft.replace(DEST/BOOK)
    print('Full inventory and workbook verified')
