"""Fill GEO's sequencing workbook locally. Keep the instructions, examples and validation XML."""
import copy
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import warnings
import zipfile

from lxml import etree as ET
import openpyxl
from openpyxl.utils import column_index_from_string
import pandas as pd
import pysam

from geo_files import ARCHIVE, GEO, TABLES, ROOT, inventory, digest
sys.path.insert(0,str(ROOT/'Fig5/scripts'))
from tf_common import ROUTE, META

VERSION='33d5ffc309f8d7ef83caaed7590ab74242858ed5531dc58f60e99ab98735aaae'
TEMPLATE=GEO/'seq_template.xlsx'
DEST=GEO/'OncoTracer_GEO_metadata.xlsx'
SHEET='{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
ADD=12
MODEL='dna_r10.4.1_e8.2_400bps_sup@v5.2.0'
DISEASE={'ALL':'acute lymphoblastic leukemia','AML':'acute myeloid leukemia',
         'Control':'non-oncological control','CNS':'central nervous system tumor'}
FIELDS={
 12:'Native CpG methylation and hydroxymethylation in low-pass nanopore genomes from leukemia, central nervous system tumors and blood controls',
 13:'Native whole-genome sequencing measured two cytosine modifications in blood, marrow and central nervous system specimens. The processed tables summarize canonical cytosine, 5-methylcytosine and 5-hydroxymethylcytosine at covered CpGs in autosomal 1 kb intervals. These data support regional studies of DNA modification in low-coverage genomes.',
 14:'Each of the 27 libraries has one processed file. The study includes nine leukemia libraries, seven non-oncological peripheral blood controls and eleven central nervous system tumor libraries. Repeat sequencing acquisitions for eight libraries were combined within library. Library counts do not represent independent donor counts. There is no matched non-tumor brain group. Raw data will be deposited at the European Genome-phenome Archive (EGA) under controlled access.',
 15:'Farkas,Carlos',
 59:'Genomic DNA was isolated from peripheral blood, bone marrow or central nervous system tumor material. Native DNA was used directly for nanopore library preparation. The extraction reagent is not documented consistently across specimens.',
 60:'Native genomic DNA libraries were prepared with the Oxford Nanopore Rapid Barcoding Kit 24 V14 (SQK-RBK114.24) and sequenced on a MinION Mk1D using FLO-MIN114 flow cells. No bisulfite conversion was used.',
 62:'Dorado 1.1.1 basecalling used '+MODEL+' with the 5mCG_5hmCG@v2 modified-base model. Alignments were processed on the GRCh38 reference.',
 63:'We used mapped primary autosomal alignments with mapping and base qualities of at least 20 and agreement with the reference base at the interrogated position. Complementary strand calls were assigned to the reference CpG cytosine.',
 64:'We required probability bytes for both marks. A byte of at least 205 classified 5mC or 5hmC, and a sum of at most 50 classified canonical cytosine. Ambiguous calls were excluded.',
 65:'Observations were summed in nonoverlapping autosomal 1000-base intervals. Only intervals with at least five confident calls are present. An omitted interval is unmeasured or below the coverage filter.',
 67:'GRCh38 (hg38)',
 68:'One gzip-compressed tab-separated table per library. Columns chrom, start and end give zero-based, half-open GRCh38 coordinates. Columns canonical, 5mC and 5hmC are integer counts of read-level CpG observations. Their sum is the denominator for each modification frequency. Counts are not numbers of unique CpG sites.'
}


def source_table():
    lib=inventory()
    mat=pd.read_table(ARCHIVE/'alignments.tsv').query("platform=='ONT'").copy()
    by_path={Path(path).resolve():sample for sample,path in ROUTE.items()}
    mat['sample']=[by_path[(ROOT/p).resolve()]for p in mat.alignment]
    for file in mat.alignment:
        with pysam.AlignmentFile(ROOT/file,'rb',check_sq=False) as bam:
            header=str(bam.header)
            assert MODEL+'_5mCG_5hmCG@v2' in header and '1.1.1' in header
    t=mat.merge(META[['sample','material','group']],on='sample',validate='1:1')
    t=t.merge(lib,left_on='library',right_on='library_id',validate='1:1')
    assert len(t)==27 and t.material_x.eq(t.material_y).all()
    assert t.group.value_counts().to_dict()==dict(ALL=6,AML=3,CNS=11,Control=7)
    qc=pd.read_table(GEO/'private_validation.tsv')
    t=t.merge(qc[['library','filename','md5']],on='library',validate='1:1')
    assert len(t)==27 and t.file.eq(t.filename).all()
    return t.sort_values('library').reset_index(drop=True)


def shifted(text):
    def replace(m):
        n=int(m[2])
        if 54<=n<=1048576-ADD:n+=ADD
        return m[1]+str(n)
    return re.sub(r'(\$?[A-Z]{1,3}\$?)(\d+)',replace,text)


def shift(root):
    rows=root.find(SHEET+'sheetData')
    proto=rows.find(SHEET+"row[@r='50']")
    for row in rows:
        i=int(row.get('r'))
        if i>=54:
            row.set('r',str(i+ADD))
            for c in row:c.set('r',shifted(c.get('r')))
    before=rows.index(rows.find(SHEET+"row[@r='66']"))
    for k in range(ADD):
        row=copy.deepcopy(proto)
        row.set('r',str(54+k))
        for c in row:c.set('r',re.sub(r'\d+$',str(54+k),c.get('r')))
        rows.insert(before+k,row)
    for e in root.iter():
        for field in ['ref','sqref','activeCell']:
            if e.get(field):
                e.set(field,re.sub(r'([A-Z]+)53\b',r'\g<1>65',shifted(e.get(field))))
        local=ET.QName(e).localname
        if local=='sqref' and e.text:e.text=e.text.replace('53','65')
        if local in ['formula','formula1']and e.text:e.text=shifted(e.text)


def write(sheet,ref,value,style=None):
    col,num=re.fullmatch(r'([A-Z]+)(\d+)',ref).groups()
    rows=sheet.find(SHEET+'sheetData')
    row=rows.find(SHEET+f"row[@r='{num}']")
    if row is None:
        row=ET.Element(SHEET+'row',r=num)
        rows.insert(next((j for j,x in enumerate(rows) if int(x.get('r'))>int(num)),len(rows)),row)
    cell=row.find(SHEET+f"c[@r='{ref}']")
    if cell is None:
        cell=ET.Element(SHEET+'c',r=ref,s=style or '0')
        j=next((j for j,x in enumerate(row) if column_index_from_string(re.sub(r'\d+$','',x.get('r')))>
                column_index_from_string(col)),len(row))
        row.insert(j,cell)
    for x in list(cell): cell.remove(x)
    cell.set('t','inlineStr')
    ET.SubElement(ET.SubElement(cell,SHEET+'is'),SHEET+'t').text=str(value)


def edit(file,payload,table):
    targets=['xl/worksheets/sheet1.xml','xl/worksheets/sheet3.xml','xl/comments1.xml',
             'xl/drawings/drawing1.xml','xl/drawings/vmlDrawing1.vml']
    if file not in targets:return payload
    root=ET.fromstring(payload)
    if file==targets[0]:
        shift(root)
        for number,value in FIELDS.items():
            i=number+(ADD if number>=54 else 0)
            write(root,'B'+str(i),value)
            row=root.find(SHEET+'sheetData').find(SHEET+f"row[@r='{i}']")
            row.set('ht',str(18+14*(len(value)//50)))
            row.set('customHeight','1')
        write(root,'H38','disease status')
        write(root,'I38','instrument version')
        write(root,'J38','sequencing acquisitions')
        for r,t in enumerate(table.itertuples(),39):
            tissue=t.material_x.lower().replace('cns tissue','central nervous system tissue')
            values=[t.library, f'Native DNA CpG profile, {tissue}, {t.library}', 'OTHER','Homo sapiens',tissue,
                    '', '',DISEASE[t.group],'MinION Mk1D',str(t.acquisitions),'genomic DNA','single','MinION',
                    'Low-pass whole-genome nanopore sequencing of native DNA with separate 5mC and 5hmC calls.',t.file]
            for col,v in zip('ABCDEFGHIJKLMNO',values):
                if v:write(root,col+str(r),v,'67')
    elif file==targets[1]:
        root.find(SHEET+'dimension').set('ref','A1:G35')
        for i,t in enumerate(table.itertuples(),9):
            write(root,'F'+str(i),t.file)
            write(root,'G'+str(i),t.md5)
    elif file==targets[2]:
        for e in root.findall('.//{*}comment'):e.set('ref',shifted(e.get('ref')))
    else:
        for e in root.iter():
            tag=ET.QName(e).localname
            if tag in ('Row','row') and e.text and int(e.text)>=53:e.text=str(int(e.text)+ADD)
            if tag=='Anchor' and e.text:
                x=[int(k)for k in e.text.split(',')]
                if len(x)==8 and x[2]>=53:
                    x[2]+=ADD
                    x[6]+=ADD
                    e.text=', '.join(map(str,x))
    return ET.tostring(root,encoding='utf-8',xml_declaration=True,standalone=True)


def verify(path,t):
    assert zipfile.ZipFile(path).testzip() is None
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',UserWarning)
        b=openpyxl.load_workbook(path,read_only=True,data_only=True)
        cells=list(b['Metadata'].iter_rows(max_row=90,values_only=True))
        ids=list(b['MD5 Checksums'].iter_rows(min_row=9,max_row=35,values_only=True))
        valid=list(b['Data validation'].values)
        assert 'MinION' in [v[0] for v in valid] and 'OTHER' in [v[1]for v in valid]
        b.close()
    assert cells[65][0]=='PROTOCOLS' and cells[37][16]=='*raw file'
    assert len(ids)==27 and len(t)==27
    for i,r in enumerate(cells[38:65]):
        assert all(r[j] for j in [0,1,2,3,4,10,11,12,14]) and not any(r[15:])
        assert r[0]==t.iloc[i].library and r[14]==ids[i][5]
        assert digest(TABLES/r[14],'md5')==ids[i][6]
        assert not any(ids[i][:2])
    public_text=' '.join(str(x)for row in cells for x in row if x)
    assert not re.search(r'ONCO[-_ ]?\d|CTRL[-_ ]?\d|/media/|@gmail|\.bam\b|\.fastq\b|\.pod5\b',public_text,re.I)
    assert set(p.name for p in TABLES.iterdir())==set(t.file)
    print('27 matching files and MD5s. Raw metadata columns empty. No transfer.')


if __name__=='__main__':
    os.umask(0o077)
    assert digest(TEMPLATE)==VERSION
    t=source_table()
    with tempfile.TemporaryDirectory(dir=GEO) as d:
        p=Path(d)/DEST.name
        with zipfile.ZipFile(TEMPLATE) as source, zipfile.ZipFile(p,'w') as book:
            for item in source.infolist():
                book.writestr(item,edit(item.filename,source.read(item.filename),t))
        verify(p,t)
        p.replace(DEST)
