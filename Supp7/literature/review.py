"""Screen research articles for a TAD analysis and a relevant figure.

Flags come from article text and captions, not a judgement of statistical
validity. No full text, captions or published artwork is distributed.
"""
from html import unescape
from search import CACHE, ROOT, load, re, json, csv, hashlib, ET, ThreadPoolExecutor

TAD = r'\b(?:intra[- ]?|inter[- ]?)?(?:tads?|tad[- ]?level|tad[- ]?like)\b|topologically associat|domain boundar|topological domain|boundary insulation'
CONTACT = r'\bhi[- ]?c\b|micro[- ]?c|contact (?:matrix|matrices|map|frequenc|probab|intens|densit)|interaction (?:matrix|matrices|heatmap)'
PATTERNS = {
    'contact_map':r'contact (map|matri)|(?:Hi-C|micro-C).{0,20}(?:heat ?map|matrix|matrices|map)|interaction (map|matri)',
    'insulation':r'insulat(?:ion|ing)|boundary strength',
    'adjacent_tracks':r'tracks?|browser view|wiggle|chromosomal distribution',
    'aggregation':r'meta[- ]?(?:plot|profil)|aggregat(?:e|ion)|pile[- ]?up|average (?:contact|profile|signal)|composite (?:map|profile)',
    'individual_distribution':r'box[- ]?(?:and[- ]whisker|plot)|violin|swarm|individual (?:values|dots|points)',
    'observed_expected':r'observed.{0,14}expected|distance[- ]normaliz|\bo\s*/\s*e\b|obs[./ ]+exp',
    'methylation':r'DNA methylation|methylome|5hmC|5mC|bisulfite',
    'replicates':r'biological replicates?|independent (?:samples|replicates?|experiments?)',
    'multiplicity':r'false discovery|\bFDR\b|multiple[- ](?:comparisons|hypotheses|testing)|Benjamini|Bonferroni|adjusted [pPqQ][ -]?(?:values?)?',
    'fdr':r'false discovery|\bFDR\b|Benjamini',
    'permutation':r'permut(?:e|ation)|randomi[sz](?:ed|ation)|shuffl(?:ed|ing)',
    'distribution_test':r'wilcoxon|mann[ –-]*whitney|rank[ –-]*sum|kruskal[ –-]*wallis',
    'interval':r'confidence (?:interval|band)|bootstrap',
    'paired':r'\bpaired (?:t[ -]?test|samples?|wilcoxon|test)|signed.rank',
}
KEY = '{http://www.w3.org/1999/xlink}href'


def clean(s):
    return re.sub(r'\s+',' ',re.sub(r'<[^>]+>','',unescape(s))).strip()


def text(node):
    return clean(' '.join(node.itertext())) if node is not None else ''


def record(r):
    code = r['pmcid']
    path = CACHE/(code+'.xml')
    if not path.exists(): return
    root=ET.parse(str(path)).getroot()
    if root.get('article-type') not in ['research-article','methods-article','brief-report']: return
    body=' '.join(text(p) for p in root.xpath('./body//p[not(ancestor::fig or ancestor::table-wrap)]'))
    if len(re.findall(TAD,body,re.I))<6 or not re.search(CONTACT,body,re.I): return
    figures=[]
    for fig in root.xpath('.//fig'):
        cap=text(fig.find('caption'))
        labels=text(fig.find('label'))
        graphics=fig.xpath('.//graphic')
        if not labels or not graphics or not re.search(TAD,cap,re.I): continue
        filename=graphics[0].get(KEY)
        if not filename or not re.fullmatch(r'[\w.-]+',filename): continue
        rank=(4*bool(re.search(CONTACT,cap,re.I))+2*bool(re.search('insulat',cap,re.I))+
              bool(re.search('ctcf|methylation',cap,re.I))+bool(re.search('track',cap,re.I))+
              bool(re.search('aggregate|pileup',cap,re.I))-2*bool(re.search('extended|supplement',labels,re.I)))
        figures.append((rank,labels,filename,cap))
    if not figures: return
    figures.sort(key=lambda x:-x[0])
    captions=' '.join(x[-1] for x in figures)
    paragraphs=' '.join(text(p) for p in root.xpath('./body//p[not(ancestor::fig or ancestor::table-wrap)]') if re.search(TAD+'|insulat',text(p),re.I))
    if re.search('retract',r['pubType'],re.I): return
    flags={k: int(bool(re.search(exp,captions if j<5 else captions+' '+paragraphs,re.I))) for j,(k,exp) in enumerate(PATTERNS.items())}
    article=dict(PMCID=code, DOI=r['doi'],year=r['pubYear'],journal=r['journalTitle'],title=clean(r['title']),
                 full_text='https://pmc.ncbi.nlm.nih.gov/articles/'+code+'/',figure=figures[0][1],
                 matched_figures=len(figures),image=figures[0][2],**flags)
    return article


def artwork(r):
    code=r['PMCID']
    url='https://pmc-oa-opendata.s3.amazonaws.com/'+code+'.1/'+r['image']
    dest=CACHE/(code+'.jpg')
    if dest.exists(): return
    import requests
    from PIL import Image
    import io
    for _ in range(2):
        try:
            response=requests.get(url,timeout=(8,40))
            if response.ok:
                img=Image.open(io.BytesIO(response.content))
                img.verify()
                dest.write_bytes(response.content)
                return
        except (requests.RequestException,OSError): pass


if __name__=='__main__':
    queue=json.loads((CACHE/'candidates.json').read_text())
    kept=[]
    for r in queue:
        row=record(r)
        if row and row['DOI'] not in {k['DOI'] for k in kept}:
            kept.append(row)
    print('Eligible full texts',len(kept),flush=True)
    (CACHE/'eligible.json').write_text(json.dumps(kept))
    assert len(kept)>=100
    sample=kept[:100]
    with (ROOT/'TAD_100.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=sample[0].keys())
        w.writeheader()
        w.writerows(sample)
    print({k:sum(r[k] for r in sample) for k in PATTERNS},flush=True)
    with ThreadPoolExecutor(6) as workers:
        list(workers.map(artwork, sample))
    print('Available figures',sum((CACHE/(r['PMCID']+'.jpg')).exists() for r in sample),flush=True)
