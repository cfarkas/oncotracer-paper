"""Identify articles with a tagged graphical abstract and present their unmodified artwork."""
from pathlib import Path
from xml.etree import ElementTree as ET
from collections import Counter
import csv,io,re,hashlib
from PIL import Image
import pymupdf as pdf

HOME=Path(__file__).resolve().parents[1]
SRC=HOME/'analysis/graphical_abstracts'
ORDER='11605692 12664885 13755973 13171454 12481017 12574666 13155139 9543790'.split()
NAMES=['O’Neill et al.','Kunigo et al.','Makkar et al.','Yu et al.','Heery and Schaefer','Feinberg-Gorenshtein et al.','Goris et al.','Schepke et al.']
JOURNALS=['Cell Genomics','Cell Reports Methods','iScience','Nucleic Acids Research','Nucleic Acids Research','NAR Cancer','Molecular Oncology','Neuropathology and Applied Neurobiology']
LICENSE='https://creativecommons.org/licenses/by/4.0/'
def estimate(f):
    # Estimate the contiguous letter sequence in captions, excluding supplementary figures.
    words=' '.join(''.join(f.itertext()).split())
    labels=set()
    for m in re.finditer(r'(?:\(|^|[.]\s+)([A-Ta-t])(?:\s*[-–−]\s*([A-Ta-t]))?(?=[),.])',words):
        x,y=m.groups();lo=ord(x.upper());hi=ord((y or x).upper())
        if lo<=hi:labels.update(range(lo,hi+1))
    n=0
    while 65+n in labels:n+=1
    return n if n>=2 else 0
def collect():
    selected={}
    with open(HOME/'catalog.csv') as file:
        for r in csv.DictReader(file):
            code=r['pmcid']
            root=ET.parse(HOME/'analysis/xml'/f'{code}.xml')
            art=root.find('.//abstract[@abstract-type="graphical"]//graphic')
            if art is None:continue
            name=art.get('{http://www.w3.org/1999/xlink}href')
            url=r['metadata'].rsplit('/',1)[0]+'/'+name
            src=SRC/(code+Path(name).suffix)
            assert LICENSE in ''.join(root.find('.//license').itertext())
            if not src.exists():
                import requests
                res=requests.get(url,timeout=40)
                res.raise_for_status()
                with Image.open(io.BytesIO(res.content)) as im:im.verify()
                src.write_bytes(res.content)
            count=[estimate(f) for f in root.findall('.//body//fig/caption')]
            selected[code[3:]]=dict(pmcid=code,title=r['title'],doi=r['doi'],authors=r['authors'],
                year=r['year'],license=LICENSE,source=url,file=src.name,sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
                estimated_most_panels=max(count,default=0),captions_with_at_least_six_labels=sum(n>=6 for n in count))
    assert set(selected)==set(ORDER)
    return [selected[i] for i in ORDER]
def make():
    SRC.mkdir(exist_ok=True)
    rows=collect()
    with open(SRC/'index.csv','w')as out:
        w=csv.DictWriter(out,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    dest=HOME/'Eight_graphical_abstracts.pdf'
    ink=(.08,.15,.20);blue=(.04,.33,.46)
    fonts=Path('/usr/share/fonts/truetype/liberation')
    with pdf.open() as doc:
        bookmarks=[]
        for i,(r,who,journal) in enumerate(zip(rows,NAMES,JOURNALS)):
            page=doc.new_page(width=640,height=670)
            for f,style in [('reg','Regular'),('bold','Bold')]:
                page.insert_font(fontname=f,fontfile=str(fonts/('LiberationSans-'+style+'.ttf')))
            page.insert_text((28,30),f"{i+1}    {who}    ·    {journal}    {r['year']}",fontname='bold',fontsize=12.5,color=blue)
            title=page.insert_textbox(pdf.Rect(28,42,612,108),r['title'],fontname='bold',fontsize=15.2,color=ink,lineheight=1.2)
            assert title>=0
            with Image.open(SRC/r['file'])as im:
                img=im.convert('RGB')
                data=io.BytesIO()
                img.save(data,format='PNG')
                w,h=img.size
            scale=min(584/w,485/h,1.55)
            rect=pdf.Rect(320-w*scale/2,350-h*scale/2,320+w*scale/2,350+h*scale/2)
            page.insert_image(rect,stream=data.getvalue())
            page.draw_line((28,608),(612,608),width=.55,color=(.6,.68,.71))
            for x,text,url,xend in [(28,r['pmcid'],'https://pmc.ncbi.nlm.nih.gov/articles/'+r['pmcid']+'/',132),
                        (144,'https://doi.org/'+r['doi'],'https://doi.org/'+r['doi'],494),(535,'CC BY 4.0',LICENSE,613)]:
                page.insert_text((x,628),text,fontname='reg',fontsize=11,color=blue)
                page.insert_link(dict(kind=pdf.LINK_URI,from_=None,uri=url,**{'from':pdf.Rect(x,612,xend,632)}))
            page.insert_text((28,649),'Original graphical abstract supplied by the authors through PubMed Central. Artwork shown at the available resolution.',fontname='reg',fontsize=9.2,color=ink)
            bookmarks.append([1,who+'  ·  '+r['pmcid'],i+1])
            print(r['pmcid'],r['estimated_most_panels'],r['captions_with_at_least_six_labels'])
        doc.set_toc(bookmarks);doc.set_metadata({'title':'Eight graphical abstracts in cancer genomics and DNA methylation'})
        doc.save(dest,garbage=4,deflate=True)
    with pdf.open(dest)as doc:
        assert len(doc)==8 and all(len(p.get_links())==3 and len(p.get_images())>=1 for p in doc)
if __name__=='__main__':make()
