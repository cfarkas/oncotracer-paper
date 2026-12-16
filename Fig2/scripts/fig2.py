#!/usr/bin/env python3
"""Reproducible, evidence-aware Figure 2; final inputs are read-only."""
from __future__ import annotations
import argparse, bisect, collections, csv, gzip, hashlib, itertools, json, math, os
from pathlib import Path
import platform, shutil, subprocess, sys
from datetime import datetime, timezone
import pysam

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT.parent
sys.path.insert(0, str(PAPER/'run_settings/paper_figures'))
from human_genes import symbol
COHORTS = {'FFPE':'Illumina_FFPE','Illumina_fresh':'Illumina_Fresh','ONT':'ONT_Fresh'}
AUTOSOMES = {f'chr{x}' for x in range(1,23)}
GENES = 'TP53 KRAS NRAS BRAF EGFR IDH1 IDH2 NPM1 FLT3 DNMT3A TET2 ASXL1 RUNX1 IKZF1 PAX5 CDKN2A CDKN2B RB1 PTEN NF1 NF2 MYC BCL2 BCL6 KMT2D CREBBP EZH2 NOTCH1 ATM'.split()
POLICY = {'schema':'figure2-v1','candidate_min_dp':10,'candidate_min_alt':3,
          'read_min_mapq':30,'read_min_baseq':20,'fingerprint_max_sites':1000,
          'fingerprint_bin_bp':1000000,'imputation_min_gp':0.90,
          'imputation_min_info':0.80,'observed_min_gq':20,'observed_min_dp':10,'concordance_display_min_n':20}


def now(): return datetime.now(timezone.utc).isoformat()
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): 
            if not b: break
            h.update(b)
    return h.hexdigest()
def identity(path, full=False):
    p=Path(path); s=p.stat()
    d={'path':str(p.absolute()),'bytes':s.st_size,'mtime_ns':s.st_mtime_ns}
    if full or s.st_size < 8*1024**2:d['sha256']=sha(p)
    return d
def dump(path,data):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+'\n');tmp.replace(p)
def load(path):return json.loads(Path(path).read_text())
def rows(path):
    with (gzip.open(path,'rt') if str(path).endswith('.gz') else open(path,newline='')) as h:
        yield from csv.DictReader(h,delimiter='\t')
def table(path,data,fields=None):
    data=list(data);fields=fields or (list(data[0]) if data else [])
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',newline='') as h:
        w=csv.DictWriter(h,fieldnames=fields,delimiter='\t',extrasaction='ignore');w.writeheader();w.writerows(data)
def num(v, default=None):
    try:
        if isinstance(v,(list,tuple)):v=v[0] if len(v)==1 else None
        x=float(v)
        return x if math.isfinite(x) else default
    except (ValueError,TypeError):return default
def intnum(v):return int(num(v,0))
def key(r):return (r['chrom'],int(r['pos']),r['ref'],r['alt'])
def is_snv(r):
    # Match only autosomal, unambiguous single-base substitutions across platforms.
    ref, alt = r['ref'], r['alt']
    return r['chrom'] in AUTOSOMES and ref in {'A','C','G','T'} and alt in {'A','C','G','T'} and ref != alt
def allele_gt(call,alleles):
    # Compare allele sequences after sorting: a phasing difference cannot create a discordant genotype.
    gt=call.get('GT')
    if not gt or any(i is None or i>=len(alleles) for i in gt):return None
    return '/'.join(sorted(alleles[i] for i in gt))
def variant_reader(path):
    path=Path(path)
    index=next((Path(str(path)+x) for x in ['.csi','.tbi'] if Path(str(path)+x).exists()),None)
    if index is None or index.stat().st_mtime_ns<path.stat().st_mtime_ns:
        token=hashlib.sha256(json.dumps(identity(path),sort_keys=True).encode()).hexdigest()
        target=ROOT/'cache/indices'/(token+'.csi');target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():
            temporary=target.with_suffix('.tmp.csi')
            subprocess.run(['bcftools','index','--csi','--output',str(temporary),str(path)],check=True)
            temporary.replace(target)
        return pysam.VariantFile(str(path),index_filename=str(target))
    return pysam.VariantFile(str(path))

def exact(h,k):
    chrom,pos,ref,alt=k
    if chrom not in h.header.contigs:return None
    found=[r for r in h.fetch(chrom,pos-1,pos) if r.pos==pos and r.ref==ref and r.alts==(alt,)]
    if len(found)>1:raise ValueError(f'Ambiguous exact allele: {k}')
    return found[0] if found else None

def cached(path,fingerprint,fn):
    p=Path(path)
    if p.exists():
        d=load(p)
        if d.get('fingerprint')==fingerprint:return d['result']
    d=fn();dump(p,{'fingerprint':fingerprint,'result':d});return d

def fingerprint(paths,extra=None):
    return hashlib.sha256(json.dumps({'files':[identity(p) for p in paths], 'policy':POLICY,
        'code':sha(__file__),'extra':extra},sort_keys=True).encode()).hexdigest()

class CodingIntervals:
    """RefGene coordinates are 0-based half-open; query positions are 1-based."""
    def __init__(self,path):
        self.bins=collections.defaultdict(set);self.gene_ranges=collections.defaultdict(set)
        with open(path) as h:
            for line in h:
                v=line.rstrip().split('\t')
                if len(v)<16 or v[2] not in AUTOSOMES:continue
                chrom,gene=v[2],v[12];cds0,cds1=int(v[6]),int(v[7])
                if cds1<=cds0:continue
                self.gene_ranges[gene].add((chrom,int(v[4]),int(v[5])))
                for a,b in zip(map(int,v[9].rstrip(',').split(',')),map(int,v[10].rstrip(',').split(','))):
                    a,b=max(a,cds0),min(b,cds1)
                    if b<=a:continue
                    for n in range(a//100000,(b-1)//100000+1):self.bins[chrom,n].add((a,b,gene))
    def genes(self,chrom,pos):return sorted({g for a,b,g in self.bins.get((chrom,(pos-1)//100000),()) if a<=pos-1<b})

def environment():
    import numpy,matplotlib,PIL,scipy
    versions={m.__name__:m.__version__ for m in [numpy,matplotlib,PIL,scipy,pysam]}
    for tool in ['bcftools','pdftotext','pdfinfo']:
        if not shutil.which(tool):raise RuntimeError(f'Missing required tool: {tool}')
    dump(ROOT/'provenance/environment.json',{'python':sys.version,'platform':platform.platform(),'packages':versions,'policy':POLICY})
    subprocess.run([sys.executable,'-m','unittest','discover','-s',str(ROOT/'tests'),'-v'],check=True)

def prepare(source_root):
    source_root=Path(source_root).resolve()
    meta=list(rows(PAPER/'Fig1/source_data/library_metadata.tsv'))
    statuses={};prov=[]
    projects=list(COHORTS.items())
    sys.path.insert(0,str(PAPER/'run_settings/ont_nov2026_pool'))
    import paper_cohort
    added=paper_cohort.completed(PAPER)
    if any(r['sample'] in added and r['collection']=='ONT' for r in meta):
        projects.append(('ONT',paper_cohort.PROJECT))
    for c,folder in projects:
        p=source_root/folder/'results/08_variants/variant_status.json'
        if not p.is_file():raise RuntimeError(f'Variant run is not complete: missing {p}')
        d=load(p)
        if d.get('overall_status')!='complete' or d.get('failed_samples'):raise RuntimeError(f'Refusing unfinished variant cohort: {folder}')
        catalog=statuses.setdefault(c,{})
        current={s['sample']:s for s in d['samples']}
        if catalog.keys() & current.keys() or len(current)!=len(d['samples']):raise ValueError('Duplicate variant samples for '+c)
        catalog.update(current);prov.append(identity(p,True))
    depth={}
    for p in (PAPER/'analyses/Fig1/coverage/current').glob('*/depth.json'):
        d=load(p)
        if d.get('source_mode')=='current':depth[d.get('library_id')]=d
    inv=[]
    for r in meta:
        s=statuses[r['collection']][r['sample']];out=dict(r)
        out.update(source_root=str(source_root),bam=s['input_bam'],sample_status=s.get('status',''),
            biological_unit=r['linked_illumina_libraries'] if r['collection']=='ONT' and r['linked_illumina_libraries'] else r['library_id'])
        d=depth.get(r['library_id'],{});b=d.get('bam_identity',{})
        out['mean_depth_x']=d.get('mean_depth_x','') if b.get('path')==s['input_bam'] and Path(s['input_bam']).stat().st_size==b.get('bytes') else ''
        if r['collection']!='ONT':
            sr=Path(s['output']);sample=r['sample']
            out.update(sample_root=str(sr),annotated_vcf=s['annotated_vcf'],
                evidence_json=str(sr/'variant_evidence'/f'{sample}.variant_evidence.json'),
                somatic_table=str(sr/'variant_evidence'/f'{sample}.somatic_candidate.tsv.gz'),
                germline_vcf=str(sr/'variants/germline'/f'{sample}.germline.vcf.gz'),
                imputation_root=str(sr/'imputation'),somatic_status='complete')
            if r['collection']=='FFPE':out['ffpe_summary']=str(sr/'ffpe_review'/f'{sample}.ffpe_glimpse.summary.json')
            for k in ['annotated_vcf','evidence_json','somatic_table','germline_vcf']:prov.append(identity(out[k]))
        else:
            calls={c['caller']:c for c in s['callers']};g=calls['clair3'];sm=calls.get('clairs_to',{})
            out.update(germline_vcf=g.get('vcf',''),somatic_status=sm.get('status','not_available'),
                somatic_table=sm.get('evidence',''),somatic_vcf=sm.get('vcf',''),
                imputed_vcf=s.get('quilt2',{}).get('vcf',''))
            for k in ['germline_vcf','somatic_table','imputed_vcf']:
                if out[k]:prov.append(identity(out[k]))
        prov.append(identity(out['bam']));inv.append(out)
    if len({r['library_id'] for r in inv})!=len(inv):raise ValueError('Duplicate library IDs')
    for name in ['library_metadata.tsv','study_exclusion_evidence.tsv','accepted_cna_events.tsv','selected_cna_summary.tsv','selected_cna_events.tsv']:
        p=PAPER/'Fig1/source_data'/name;shutil.copy2(p,ROOT/'inputs'/name);prov.append(identity(p,True))
    annotation=Path(os.environ.get('FIG2_REFGENE','LocalDisk66e19dbc80814b23/annovar/humandb/hg38_refGene.txt'))
    fasta=source_root/'Illumina_Fresh/reference/references/samurai_hg38/genome.fa'
    for p in [annotation,fasta,Path(str(fasta)+'.fai')]:prov.append(identity(p))
    fields=sorted(set().union(*(r.keys() for r in inv)))
    table(ROOT/'source_data/library_inventory.tsv',inv,fields)
    refs={'source_root':str(source_root),'variant_projects':[f for _,f in projects],'annotation':str(annotation),'reference':str(fasta),'genes':GENES,'policy':POLICY}
    dump(ROOT/'inputs/config.json',refs)
    dump(ROOT/'provenance/inputs.json',{'schema':'figure2-inputs-v1','prepared_at':now(),'source_root':str(source_root),
         'source_kind':'completed prior analyses' if source_root==PAPER/'oncotracer_outputs' else 'explicit completed source',
         'inputs':prov,'large_file_verification':'stat identity; not claimed as a newly verified full-file hash',
         'benchmark_root':'LocalDiskc8b758b334f7610f/oncotracer_benchmark_07_11_2026',
         'scope':'Included Figure 1 libraries only; exact metadata links, no sample-name guessing.'})
    print(f'Prepared {len(inv)} libraries from completed source: {source_root}',flush=True)

def read_support(bam,k):
    chrom,pos,ref,alt=k
    by_template={}
    for col in bam.pileup(chrom,pos-1,pos,truncate=True,stepper='nofilter',min_base_quality=0,
        min_mapping_quality=0,ignore_overlaps=False,ignore_orphans=False,max_depth=100000):
        if col.reference_pos!=pos-1:continue
        for pr in col.pileups:
            a=pr.alignment
            if a.flag & 3844 or a.mapping_quality<POLICY['read_min_mapq'] or pr.is_del or pr.is_refskip:continue
            q=pr.query_position
            if q is None or a.query_qualities is None or a.query_qualities[q]<POLICY['read_min_baseq']:continue
            base=a.query_sequence[q].upper()
            old=by_template.get(a.query_name)
            # Conflicting overlapping mates do not provide an independent allele observation.
            if old and old['base']!=base:by_template[a.query_name]={'base':'conflict','reverse':False}
            elif not old:by_template[a.query_name]={'base':base,'reverse':a.is_reverse}
    counts=collections.Counter(v['base'] for v in by_template.values())
    dp=sum(counts.get(b,0) for b in 'ACGT')
    return {'read_dp':dp,'read_ref':counts[ref],'read_alt':counts[alt],
        'read_other':dp-counts[ref]-counts[alt],'read_conflict':counts['conflict'],
        'alt_forward':sum(v['base']==alt and not v['reverse'] for v in by_template.values()),
        'alt_reverse':sum(v['base']==alt and v['reverse'] for v in by_template.values())}

def candidate_rules(r):
    return r.get('caller_filter')=='PASS' and num(r.get('caller_dp'),0)>=POLICY['candidate_min_dp'] and num(r.get('caller_alt'),0)>=POLICY['candidate_min_alt']

def audit():
    cfg=load(ROOT/'inputs/config.json');ann=CodingIntervals(cfg['annotation']);inv=list(rows(ROOT/'source_data/library_inventory.tsv'))
    summaries=[];candidates=[];origins=[]
    for lib in inv:
        sample=lib['sample'];cid=lib['collection'];summary={'library_id':lib['library_id'],'sample':sample,'collection':cid,
          'analysis_role':lib['analysis_role'],'somatic_status':lib['somatic_status'],'mean_depth_x':lib['mean_depth_x'],
          'source_candidates':0,'screened_candidates':0,'coding_snv_candidates':0,'read_supported_coding_snvs':0,
          'confirmed_somatic_variants':0,'ffpe_assessment':'not_applicable'}
        found=[]
        if cid!='ONT':
            ev=load(lib['evidence_json']);summary['source_candidates']=ev['category_counts'].get('somatic_candidate',0)
            summary['confirmed_somatic_variants']=ev['confirmed_somatic_variants']
            for category,count in ev['category_counts'].items():origins.append({'library_id':lib['library_id'],'category':category,'records':count,'scope':ev['scope']})
            for r in rows(lib['somatic_table']):
                ad=[num(x,0) for x in r['somatic_AD'].split(',')]
                found.append(dict(chrom=r['chrom'],pos=int(r['pos']),ref=r['ref'],alt=r['alt'],source_gene=r.get('gene',''),
                    caller='Mutect2',caller_filter=r['somatic_filter'],caller_dp=num(r['somatic_DP'],0),caller_alt=ad[1] if len(ad)==2 else 0,
                    caller_vaf=num(r['somatic_VAF']),source_evidence=r['evidence_tier'],imputation_state=r['imputation_state']))
            if len(found)!=summary['source_candidates']:raise ValueError(f'Candidate count mismatch: {sample}')
            if cid=='FFPE':
                fs=load(lib['ffpe_summary']);summary['ffpe_assessment']=fs.get('ffperase',{}).get('status',fs.get('ffperase',{}).get('reason','record-specific'))
        elif lib.get('somatic_table'):
            for r in rows(lib['somatic_table']):
                if r['filter']!='PASS':continue
                summary['source_candidates']+=1
                ad=[num(x,0) for x in r['AD'].split(',')]
                found.append(dict(chrom=r['chrom'],pos=int(r['pos']),ref=r['ref'],alt=r['alt'],source_gene='',caller='ClairS-TO',
                    caller_filter=r['filter'],caller_dp=num(r['DP'],0),caller_alt=ad[1] if len(ad)==2 else 0,caller_vaf=num(r['AF']),
                    source_evidence='unpaired_read_support',imputation_state='not_used'))
        # The caller and allele-level audit never substitutes imputed dosage for read fraction.
        filtered=[r for r in found if candidate_rules(r)];summary['screened_candidates']=len(filtered)
        coding=[]
        for r in filtered:
            genes=ann.genes(r['chrom'],r['pos']) if is_snv(r) else []
            if genes:
                r.update(genes=';'.join(genes));coding.append(r)
        summary['coding_snv_candidates']=len(coding)
        paths=[lib['bam'],lib['somatic_table'],cfg['annotation']]+([lib['annotated_vcf']] if cid=='FFPE' else [])
        if not lib.get('somatic_table'):paths=[lib['bam'],cfg['annotation']]
        fp=fingerprint(paths,{'coding':coding})
        def evaluate():
            result=[]
            with pysam.AlignmentFile(lib['bam'],'rb') as bam, pysam.FastaFile(cfg['reference']) as reference:
                vf=variant_reader(lib['annotated_vcf']) if cid=='FFPE' else None
                try:
                    for r0 in coding:
                        r=dict(r0)
                        if reference.fetch(r['chrom'],r['pos']-1,r['pos']).upper()!=r['ref']:raise ValueError('Reference allele mismatch: '+str(key(r)))
                        r.update(read_support(bam,key(r)))
                        r['read_supported']=int(r['read_dp']>=10 and r['read_alt']>=3)
                        r['both_alt_strands']=int(r['alt_forward']>0 and r['alt_reverse']>0)
                        r['ffpe_status']='not_applicable';r['ffpe_rejected']=0
                        if vf:
                            v=exact(vf,key(r));call=next(iter(v.samples.values())) if v else {}
                            data={**dict(v.info),**dict(call)} if v else {}
                            r['ffpe_status']=str(data.get('GFSTATUS',data.get('GFSTAT','not_assessed')))
                            r['ffpe_rejected']=int(num(data.get('GFACCEPT'))==0)
                        r['retain_candidate']=int(r['read_supported'] and not r['ffpe_rejected'])
                        result.append(r)
                finally:
                    if vf:vf.close()
            return result
        evaluated=cached(ROOT/'cache'/f"audit_{cid}_{sample}.json",fp,evaluate)
        for r in evaluated:r.update(library_id=lib['library_id'],sample=sample,collection=cid,biological_unit=lib['biological_unit'],analysis_role=lib['analysis_role']);candidates.append(r)
        summary['read_supported_coding_snvs']=sum(r['retain_candidate'] for r in evaluated)
        summaries.append(summary);print(f"Audited {lib['library_id']}: {len(filtered)} candidates; {len(coding)} coding SNVs; {summary['read_supported_coding_snvs']} retain read support",flush=True)
    table(ROOT/'source_data/sample_variant_audit.tsv',summaries)
    fields=sorted(set().union(*(r.keys() for r in candidates))) if candidates else ['library_id','chrom','pos','ref','alt','retain_candidate','genes']
    table(ROOT/'source_data/coding_candidates.tsv',candidates,fields)
    table(ROOT/'source_data/illumina_evidence_composition.tsv',origins)
    dump(ROOT/'provenance/audit.json',{'candidates':len(candidates),'libraries':len(summaries),'policy':POLICY,'completed_at':now()})

def choose_fingerprint(path):
    """A deterministic, spatially thinned sample of directly called Illumina SNPs."""
    bins={};eligible=0
    command=['bcftools','query','-i','FILTER="PASS" && N_ALT=1 && TYPE="snp" && FORMAT/DP>=10 && FORMAT/GQ>=20',
             '-f','%CHROM\t%POS\t%REF\t%ALT[\t%GT\t%DP\t%GQ]\n',path]
    with subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True) as p:
        for line in p.stdout:
            c,pos,ref,alt,gt,dp,gq=line.strip().split('\t');pos=int(pos)
            if c not in AUTOSOMES or len(ref)!=1 or len(alt)!=1 or '.' in gt:continue
            alleles=(ref,alt)
            observed='/'.join(sorted(alleles[int(x)] for x in gt.replace('|','/').split('/')))
            if observed==ref+'/'+ref:continue
            r={'chrom':c,'pos':pos,'ref':ref,'alt':alt,'illumina_observed':observed,'illumina_dp':int(dp),'illumina_gq':float(gq)}
            h=hashlib.sha256(f'{c}:{pos}:{ref}:{alt}'.encode()).hexdigest();b=(c,(pos-1)//POLICY['fingerprint_bin_bp']);eligible+=1
            if b not in bins or h<bins[b][0]:bins[b]=(h,r)
        err=p.stderr.read();rc=p.wait()
        if rc:raise RuntimeError(f'bcftools fingerprint extraction failed: {err}')
    chosen=[r for _,r in sorted(bins.values())[:POLICY['fingerprint_max_sites']]]
    return {'eligible_before_thinning':eligible,'selected':chosen}

def imputed_gt(rec):
    if rec is None:return None
    call=next(iter(rec.samples.values()));gp=call.get('GP');gt=call.get('GT')
    if not gp or len(gp)!=3 or not gt or len(gt)!=2 or any(x not in (0,1) for x in gt):return None
    if any(num(x) is None or not 0<=x<=1 for x in gp) or abs(sum(gp)-1)>.01:return None
    i=sum(gt) # 0/0 -> 0; 0/1 -> 1; 1/1 -> 2 for exact biallelic records
    if i>=len(gp) or num(gp[i],-1)<POLICY['imputation_min_gp']:return None
    info_fields=dict(rec.info)
    info=num(info_fields.get('INFO',info_fields.get('INFO_SCORE')))
    if info is None or info<POLICY['imputation_min_info']:return None
    return allele_gt(call,rec.alleles)

def wilson(k,n):
    if not n:return (None,None,None)
    p=k/n;z=1.95996398454;den=1+z*z/n;centre=(p+z*z/(2*n))/den
    width=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return p,max(0,centre-width),min(1,centre+width)

def compare():
    inv=list(rows(ROOT/'source_data/library_inventory.tsv'));byid={r['library_id']:r for r in inv};summaries=[];details=[];input_identities=[]
    for ont in inv:
        partner=ont['linked_illumina_libraries']
        if ont['collection']!='ONT' or not partner:continue
        ill=byid[partner];print(f"Comparing {ill['sample']} / {ont['sample']}",flush=True)
        paths=[ill['germline_vcf'],ont['germline_vcf'],ont['imputed_vcf']]+[str(p) for p in sorted(Path(ill['imputation_root']).glob('*.imputed.bcf'))]
        fp=fingerprint(paths,{'pair':[ill['library_id'],ont['library_id']]});input_identities.extend(identity(p) for p in paths)
        def calculate():
            panel=choose_fingerprint(ill['germline_vcf']);data=[];handles={}
            try:
                with variant_reader(ont['germline_vcf']) as obs,variant_reader(ont['imputed_vcf']) as imp:
                    for x in panel['selected']:
                        r=dict(x);k=key(r);o=exact(obs,k);r['ont_observed']='';r['ont_dp']='';r['ont_gq']=''
                        if o:
                            call=next(iter(o.samples.values()));r['ont_dp']=call.get('DP','');r['ont_gq']=call.get('GQ','')
                            if set(o.filter)=={'PASS'} and num(call.get('DP'),0)>=10 and num(call.get('GQ'),0)>=20:r['ont_observed']=allele_gt(call,o.alleles) or ''
                        r['ont_imputed']=imputed_gt(exact(imp,k)) or ''
                        chrom=r['chrom']
                        if chrom not in handles:handles[chrom]=variant_reader(str(Path(ill['imputation_root'])/f"{ill['sample']}.{chrom}.imputed.bcf"))
                        r['illumina_imputed']=imputed_gt(exact(handles[chrom],k)) or ''
                        r.update(illumina_library=ill['library_id'],ont_library=ont['library_id'])
                        data.append(r)
            finally:
                for h in handles.values():h.close()
            return {'data':data,'eligible_before_thinning':panel['eligible_before_thinning']}
        result=cached(ROOT/'cache'/f"concordance_{ill['sample']}_{ont['sample']}.json",fp,calculate);details.extend(result['data'])
        for label,a,b in [('Observed calls','illumina_observed','ont_observed'),('Imputed calls','illumina_imputed','ont_imputed')]:
            pairs=[(r[a],r[b]) for r in result['data'] if r[a] and r[b]];n=len(pairs);k=sum(a==b for a,b in pairs);p,lo,hi=wilson(k,n)
            summaries.append({'illumina_library':ill['library_id'],'ont_library':ont['library_id'],'sample':ont['sample'],'comparison':label,
                'eligible_illumina_sites':result['eligible_before_thinning'],'panel_sites':len(result['data']),
                'jointly_assessable':n,'matching_genotypes':k,'concordance':p,'ci_low':lo,'ci_high':hi,
                'interpretation':'Conditional agreement at Illumina-ascertained SNPs; no reference truth or genome-wide sensitivity claim.'})
    table(ROOT/'source_data/cross_platform_concordance.tsv',summaries)
    table(ROOT/'source_data/cross_platform_sites.tsv',details)
    dump(ROOT/'provenance/concordance_inputs.json',{'inputs':input_identities,'indices':'Older indices rebuilt in Fig2/cache/indices; source files are untouched.'})

def alterations():
    cfg=load(ROOT/'inputs/config.json');ann=CodingIntervals(cfg['annotation']);inv=list(rows(ROOT/'source_data/library_inventory.tsv'))
    cand=list(rows(ROOT/'source_data/coding_candidates.tsv'));cna=list(rows(ROOT/'inputs/selected_cna_events.tsv'))
    meta={r['library_id']:r for r in inv};controls=[r for r in inv if r['analysis_role']=='control']
    # Screen each retained coding allele against read evidence in the included background controls.
    candidates=[r for r in cand if r['retain_candidate']=='1'];unique=sorted({key(r) for r in candidates})
    fp=fingerprint([r['bam'] for r in controls],{'sites':unique})
    def control_scan():
        result=[]
        for lib in controls:
            print(f"Checking background control {lib['sample']} at {len(unique)} coding alleles",flush=True)
            with pysam.AlignmentFile(lib['bam'],'rb') as bam:
                for k in unique:
                    d=read_support(bam,k)
                    result.append(dict(library_id=lib['library_id'],chrom=k[0],pos=k[1],ref=k[2],alt=k[3],**d))
        return result
    controls_data=cached(ROOT/'cache/control_read_evidence.json',fp,control_scan)
    table(ROOT/'source_data/control_read_evidence.tsv',controls_data)
    positive=collections.defaultdict(set);assessed=collections.Counter()
    for r in controls_data:
        if r['read_alt']>=2:positive[key(r)].add(r['library_id'])
        if r['read_dp']>=10:assessed[key(r)]+=1
    for r in cand:
        matched=positive[key(r)]-{r['library_id']}
        r['background_control_matches']=';'.join(sorted(matched));r['controls_dp10']=assessed[key(r)]
        r['prioritized_candidate']=int(r['retain_candidate']=='1' and r['analysis_role']=='tumor' and not matched)
        r['somatic_origin']='unconfirmed'
    table(ROOT/'source_data/coding_candidates.tsv',cand,sorted(set().union(*(r.keys() for r in cand))))
    summary={}
    for r in rows(ROOT/'inputs/selected_cna_summary.tsv'):
        for lib in r['represented_libraries'].split(';'):
            if lib==r['selected_library_id']:summary[lib]=r
        summary[r['selected_library_id']]=r
    events=collections.defaultdict(list)
    for r in cna:
        r=dict(r);r['start_1based']=r['start'];r['end_1based']=r['end'];events[r['source_library_id']].append(r)
    by_gene_sample=collections.defaultdict(list)
    for r in cand:
        if intnum(r['prioritized_candidate']):
            for g in r['genes'].split(';'):by_gene_sample[r['library_id'],g].append(r)
    candidate_genes=sorted({g for r in cand if intnum(r['prioritized_candidate']) for g in r['genes'].split(';')})
    matrix_genes=list(dict.fromkeys(GENES+candidate_genes))
    matrix=[]
    for lib in inv:
        for gene in matrix_genes:
            hits=[]
            for e in events[lib['library_id']]:
                for chrom,a,b in ann.gene_ranges.get(gene,()):
                    if chrom==('chr'+e['chrom'].removeprefix('chr')) and max(a,int(e['start_1based'])-1)<min(b,int(e['end_1based'])):
                        hits.append(e['state']);break
            state=';'.join(sorted(set(hits)))
            s=summary.get(lib['library_id'],{})
            matrix.append(dict(library_id=lib['library_id'],sample=lib['sample'],collection=lib['collection'],gene=gene,
                 cna_state=state,cna_assessment=s.get('final_cna_assessment','not_assessed'),
                 candidate_coding_snvs=len(by_gene_sample[lib['library_id'],gene]),
                 interpretation='Gene-overlapping relative CNA; coding-overlap SNV candidate, protein effect and somatic origin unconfirmed.'))
    table(ROOT/'source_data/gene_alteration_matrix.tsv',matrix)
    # Deterministic evidence examples; this is a review ranking, never a selection test.
    rank=sorted((r for r in cand if intnum(r['prioritized_candidate'])),key=lambda r:(
        -int(any(g in GENES for g in r['genes'].split(';'))),-intnum(r['both_alt_strands']),-intnum(r['read_alt']),-intnum(r['read_dp']),r['library_id'],key(r)))
    examples=[];seen=set()
    for r in rank:
        if r['library_id'] in seen:continue
        examples.append(r);seen.add(r['library_id'])
        if len(examples)==4:break
    table(ROOT/'source_data/evidence_examples.tsv',examples,list(cand[0]) if cand else ['library_id','chrom','pos','ref','alt'])
    dump(ROOT/'provenance/alterations.json',{'coding_alleles_screened_in_controls':len(unique),'controls':len(controls),'examples':len(examples),
         'panel_genes':GENES,'candidate_genes':candidate_genes,'all_audited_genes':matrix_genes,'gene_panel_scope':'Prespecified illustrative cancer-related genes; not a statistically selected gene set.',
         'no_alt_in_controls':'Does not establish somatic origin; controls are unrelated and often undercovered.'})

def selection():
    cand=list(rows(ROOT/'source_data/coding_candidates.tsv'));counts=collections.Counter();export=[];seen=set()
    for r in cand:
        if not intnum(r.get('prioritized_candidate')):continue
        k=(r['biological_unit'],)+key(r)
        if k in seen:continue
        seen.add(k);export.append({'sampleID':r['biological_unit'],'chr':r['chrom'].removeprefix('chr'),'pos':r['pos'],'ref':r['ref'],'mut':r['alt']})
    table(ROOT/'source_data/dndscv_candidate_input_NOT_VALIDATED.tsv',export,['sampleID','chr','pos','ref','mut'])
    # No eligibility is inferred from an annotation, imputation probability or lack of background-control support.
    table(ROOT/'source_data/dndscv_eligible_input.tsv',[],['sampleID','chr','pos','ref','mut'])
    report={'status':'not_run_ineligible_input','candidate_events_after_known_link_deduplication':len(export),'eligible_confirmed_somatic_events':0,
       'reasons':['The source evidence explicitly reports unpaired, unconfirmed somatic candidates; no validated tumor-normal call set is available.',
                  'A per-sample coding-callability and mutation-detection model is unavailable at this low coverage.',
                  'Documented assay links are deduplicated, but patient-level independence is not established for every library.',
                  'FFPE artifact assessment is unavailable for some calls; imputation does not resolve this.',
                  'The candidate export is coding-overlap SNVs, including possible synonymous changes, not a pathogenic-only gene panel.'],
       'requirements':['A validated somatic mutation set with germline/artifact filtering and independent events.',
                       'Coverage/callability assessment and sufficient coding events to support the model.',
                       'GRCh38-compatible dNdScv reference; report confidence intervals and multiplicity-adjusted q-values.'],
       'reference':'https://github.com/im3sanger/dndscv','assembly':'GRCh38','candidate_table':'dndscv_candidate_input_NOT_VALIDATED.tsv',
       'meaning':'This decision is not a negative selection result. No dN/dS statistic or selected-gene claim is produced.'}
    dump(ROOT/'source_data/dndscv_readiness.json',report);print(f'dNdScv: not run; {len(export)} candidate events remain unconfirmed.',flush=True)

def render():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    from matplotlib.text import Text
    from matplotlib.colors import to_rgba
    import numpy as np
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10.5,
        'text.color':'black','axes.labelcolor':'black','xtick.color':'black','ytick.color':'black',
        'axes.titlesize':14.5,'axes.titleweight':'bold','axes.labelsize':11,
        'axes.linewidth':1.05,'xtick.labelsize':10.5,'ytick.labelsize':10.5,
        'xtick.major.size':4.5,'ytick.major.size':4.5,
        'xtick.major.width':1.05,'ytick.major.width':1.05,
        'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none'})
    inv=list(rows(ROOT/'source_data/library_inventory.tsv'));audit=list(rows(ROOT/'source_data/sample_variant_audit.tsv'))
    concord=list(rows(ROOT/'source_data/cross_platform_concordance.tsv'));matrix=list(rows(ROOT/'source_data/gene_alteration_matrix.tsv'))
    examples=list(rows(ROOT/'source_data/evidence_examples.tsv'));readiness=load(ROOT/'source_data/dndscv_readiness.json')
    colors={'FFPE':'#3572A5','Illumina_fresh':'#C5652A','ONT':'#377E5C'}
    cohort_labels={'FFPE':'FFPE','Illumina_fresh':'Fresh Illumina','ONT':'ONT'}
    extra = 2.38
    style={'canvas_inches':[10.5,11.65+extra],'sample_label_pt':9.5,'gene_label_pt':10.5,
           'tick_label_pt':10.5,'panel_title_pt':14.5,'concordance_marker_pt':8,
           'coding_snv_marker_pt':6,'candidate_evidence_marker_pt':7.5,'png_dpi':400,'agreement_panel_height_in':.90,
           'layout':'A and C share sample positions. D uses common template counts. E follows the S1 alignment order.'}
    fig=plt.figure(figsize=style['canvas_inches'])
    # Place panels in inches so label space is stable across vector and raster exports.
    # A and C share a fixed plotting width; each long sample label has its own gutter.
    canvas_w,canvas_h=style['canvas_inches'];plot_left=.98;plot_width=canvas_w-plot_left-.18
    def panel(bottom,height,left=plot_left,width=plot_width):
        return fig.add_axes([left/canvas_w,(bottom+extra)/canvas_h,width/canvas_w,height/canvas_h])
    positions=[];group_index=-1;last=None;groups=[]
    for i,lib in enumerate(inv):
        if lib['collection']!=last:
            group_index+=1;groups.append({'collection':lib['collection'],'indices':[]});last=lib['collection']
        positions.append(i+group_index*1.15);groups[-1]['indices'].append(i)
    positions=np.asarray(positions);xlim=(-.75,float(positions[-1])+.75)
    byid={r['library_id']:r for r in audit}
    audited=[byid[r['library_id']] for r in inv]
    sample_tick_artists=[];gene_tick_artists=[];b_table_artists=[]

    # A: preserve all 56 assays while enlarging labels and reducing blank plot area.
    ax=panel(9.90,1.30);ax.set_axisbelow(True)
    for x,r in zip(positions,audited):
        if r['somatic_status']=='not_applicable':
            ax.plot(x,0,marker='x',color='black',ms=5.7,mew=1.3,zorder=5);continue
        ax.bar(x,int(r['screened_candidates']),color=colors[r['collection']],width=.82,zorder=2)
        ax.plot(x,int(r['read_supported_coding_snvs']),'o',color='black',ms=style['candidate_evidence_marker_pt'],
                markeredgecolor='white',markeredgewidth=.4,zorder=4)
    ax.set_yscale('symlog',linthresh=1)
    ax.set_ylim(-.25,max(1200,max(int(r['screened_candidates']) for r in audited)*1.45))
    ax.set_yticks([0,1,10,100,1000],['0','1','10','100','1,000'])
    ax.set_xlim(*xlim);ax.set_ylabel('Candidate variants')
    ax.set_title('A  Candidate evidence',loc='left',pad=12)
    ax.set_xticks(positions,[r['sample'] for r in inv],rotation=90,fontsize=style['sample_label_pt'])
    ax.tick_params(axis='x',length=3.5,pad=3)
    sample_tick_artists.append(ax.get_xticklabels())
    ax.grid(axis='y',which='major',color='#E4E6E9',linewidth=.65)
    ax.spines[['top','right']].set_visible(False)
    a_handles=[patches.Patch(color=colors[c],label={'FFPE':'FFPE','Illumina_fresh':'Fresh','ONT':'ONT'}[c]) for c in COHORTS]
    a_handles += [plt.Line2D([],[],marker='o',ls='',color='black',label='Coding SNVs',ms=style['candidate_evidence_marker_pt']),
                  plt.Line2D([],[],marker='x',ls='',color='black',label='Not run',ms=6,mew=1.3)]
    ax.legend(handles=a_handles,loc='lower right',bbox_to_anchor=(1,1.01),
              ncol=5,frameon=False,fontsize=9.7,columnspacing=.85,handlelength=1.05,handletextpad=.4,borderaxespad=0)

    # B: a focused percentage axis plus real availability counts. Missing estimates
    # occupy no numerical percentage position; they are explicitly marked NA.
    ax=panel(7.52,style['agreement_panel_height_in']);ax.set_axisbelow(True)
    samples=list(dict.fromkeys(r['sample'] for r in concord));b_rows={(r['sample'],r['comparison']):r for r in concord}
    modes=[('Observed calls','#345B9B','Direct calls'),('Imputed calls','#AF4F80','Imputed calls')]
    eligible=[r for r in concord if int(r['jointly_assessable'])>=POLICY['concordance_display_min_n'] and num(r['concordance']) is not None]
    low=min((100*float(r['ci_low']) for r in eligible),default=80)
    b_floor=max(0,math.floor((low-1)/10)*10)
    drawn_modes=set()
    for i,sample in enumerate(samples):
        valid=[label for label,_,_ in modes if int(b_rows[sample,label]['jointly_assessable'])>=POLICY['concordance_display_min_n'] and num(b_rows[sample,label]['concordance']) is not None]
        for label,c,_ in modes:
            r=b_rows[sample,label]
            if label not in valid:continue
            p=100*float(r['concordance']);lo=100*float(r['ci_low']);hi=100*float(r['ci_high'])
            offset=(-.10 if label=='Observed calls' else .10) if len(valid)>1 else 0
            ax.errorbar(i+offset,p,yerr=[[p-lo],[hi-p]],fmt='o',color=c,
                        markeredgecolor='white',markeredgewidth=.7,ms=style['concordance_marker_pt'],
                        capsize=4.5,capthick=1.5,lw=1.7,zorder=4)
            drawn_modes.add(label)
        if not valid:ax.text(i,b_floor+(100-b_floor)*.5,'NA',ha='center',va='center',fontsize=11,color='black')
    ax.set_ylim(b_floor-1,101.5);ax.set_xlim(-.55,len(samples)-.45)
    ax.set_yticks(list(range(b_floor,101,10)))
    ax.set_ylabel('Agreement (%)');ax.set_xticks(range(len(samples)));ax.tick_params(axis='x',labelbottom=False,length=3.5)
    ax.set_title('B  Matched assay agreement',loc='left',pad=12)
    ax.grid(axis='y',color='#E4E6E9',lw=.7);ax.spines[['top','right']].set_visible(False)
    ax.legend(handles=[plt.Line2D([],[],marker='o',ls='',color=c,label=display,ms=7) for label,c,display in modes if label in drawn_modes],
              loc='lower right',bbox_to_anchor=(1,1.01),frameon=False,fontsize=10,ncol=2,borderaxespad=0)
    tab=panel(6.65,.72);tab.set_xlim(ax.get_xlim());tab.set_ylim(-.1,2.7);tab.axis('off')
    for i,sample in enumerate(samples):
        b_table_artists.append(tab.text(i,2.15,sample,ha='center',va='center',fontsize=10.2,fontweight='normal'))
        for y,label in [(1.13,'Observed calls'),(.18,'Imputed calls')]:
            b_table_artists.append(tab.text(i,y,b_rows[sample,label]['jointly_assessable'],ha='center',va='center',fontsize=10.5))
    for y,label in [(1.13,'Direct n'),(.18,'Imputed n')]:
        b_table_artists.append(tab.text(-.58,y,label,ha='right',va='center',fontsize=9.8))

    # C: same sample positions as A; full-width matrix avoids reducing sample labels.
    ax=panel(2.80,3.12);display_genes=['TP53','CDKN2A','CDKN2B','RB1','PTEN','NF1','NF2','MYC','BCL2','BCL6','IKZF1','PAX5','RUNX1','KMT2D','CREBBP','ATM']
    display_genes+=sorted({r['gene'] for r in matrix if int(r['candidate_coding_snvs']) and r['gene'] not in display_genes})
    lookup={(r['library_id'],r['gene']):r for r in matrix}
    cna_colors={'gain':'#C74B50','loss':'#4A75B9','none':'#F3F4F5','unknown':'#CDCFD2'}
    for x,lib in zip(positions,inv):
        for i,g in enumerate(display_genes):
            r=lookup[lib['library_id'],g];state=r['cna_state'];assessed=r['cna_assessment'] in {'assessable','rescued','accepted','assessable_fallback'}
            fc=cna_colors['none' if assessed else 'unknown']
            if 'gain' in state:fc=cna_colors['gain']
            if 'loss' in state:fc=cna_colors['loss']
            ax.add_patch(patches.Rectangle((x-.47,i-.47),.94,.94,facecolor=fc,edgecolor='white',lw=.32))
            if 'gain' in state and 'loss' in state:ax.add_patch(patches.Polygon([(x-.47,i-.47),(x+.47,i-.47),(x+.47,i+.47)],facecolor=cna_colors['gain']))
            if int(r['candidate_coding_snvs']):ax.plot(x,i,'o',ms=style['coding_snv_marker_pt'],color='black',markeredgecolor='white',markeredgewidth=.7)
    ax.set_xlim(*xlim);ax.set_ylim(len(display_genes)-.43,-.65)
    ax.set_xticks(positions,[r['sample'] for r in inv],rotation=90,fontsize=style['sample_label_pt'])
    ax.set_yticks(range(len(display_genes)),display_genes,fontsize=style['gene_label_pt'],fontstyle='italic')
    ax.tick_params(axis='x',length=3,pad=3);ax.tick_params(axis='y',length=0,pad=5)
    sample_tick_artists.append(ax.get_xticklabels());gene_tick_artists=ax.get_yticklabels()
    ax.set_title('C  Gene-overlapping alterations',loc='left',pad=27)
    for group in groups:
        indices=group['indices'];left,right=positions[indices[0]]-.47,positions[indices[-1]]+.47
        ax.plot([left,right],[1.015,1.015],transform=ax.get_xaxis_transform(),clip_on=False,color=colors[group['collection']],lw=2)
        ax.text((left+right)/2,1.03,cohort_labels[group['collection']],transform=ax.get_xaxis_transform(),
                clip_on=False,ha='center',va='bottom',fontsize=10.3,fontweight='normal')
    c_handles=[patches.Patch(color=cna_colors['gain'],label='Gain'),patches.Patch(color=cna_colors['loss'],label='Loss'),
        patches.Patch(facecolor=cna_colors['none'],edgecolor='#CCD0D5',label='No accepted CNA'),
        patches.Patch(color=cna_colors['unknown'],label='CNA unassessable'),
        plt.Line2D([],[],marker='o',ls='',color='black',label='Coding SNV',ms=6)]
    fig.legend(handles=c_handles,loc='center',bbox_to_anchor=((plot_left+plot_width/2)/canvas_w,(1.65+extra)/canvas_h),ncol=5,frameon=False,
              fontsize=9.8,columnspacing=1,handlelength=1.05,handletextpad=.45,borderaxespad=0)
    for spine in ax.spines.values():spine.set_visible(False)

    # D: compact examples with identical count limits and explicit segment counts.
    header=panel(1.23,.23);header.axis('off')
    d_gap=.42;d_width=(plot_width-d_gap*(max(1,len(examples))-1))/max(1,len(examples))
    header.text(0,.5,'D  Read evidence',ha='left',va='center',fontsize=14.5,fontweight='bold',transform=header.transAxes)
    read_colors={'Reference':'#C9CED5','Alternate':'#B79AD4','Other':'#E3B971'}
    d_labels=['Reference','Alternate']+(['Other'] if any(int(r['read_other']) for r in examples) else [])
    header.legend(handles=[patches.Patch(color=read_colors[label],label=label) for label in d_labels],
                  loc='center right',frameon=False,ncol=3,fontsize=10.3,borderaxespad=0,handlelength=1.1)
    common_max=max((int(r['read_dp']) for r in examples),default=1)
    d_step=max(1,math.ceil(common_max/3/5)*5) if common_max>6 else 2
    d_end=math.ceil(common_max/d_step)*d_step
    d_axes=[]
    for i,r in enumerate(examples):
        ax=panel(.54,.38,left=plot_left+i*(d_width+d_gap),width=d_width);d_axes.append(ax);left=0
        for field,label in [('read_ref','Reference'),('read_alt','Alternate'),('read_other','Other')]:
            count=int(r[field])
            if count:
                ax.barh(0,count,left=left,color=read_colors[label],height=.70,edgecolor='white',linewidth=.6)
                ax.text(left+count/2,0,str(count),ha='center',va='center',fontsize=11,fontweight='bold',color='black')
            left+=count
        ax.set_xlim(0,d_end*1.04);ax.set_ylim(-.60,.60);ax.set_yticks([])
        ax.set_xticks(range(0,d_end+1,d_step));ax.set_xlabel('Read templates',fontsize=10.5,labelpad=3)
        ax.set_title(f"{r['sample']}  |",loc='left',fontsize=11.2,pad=5)
        ax.text(.41,1.16,r['genes'],transform=ax.transAxes,ha='left',va='bottom',fontsize=11.2,weight='bold',style='italic')
        ax.spines[['top','right','left']].set_visible(False)
    if not examples:
        ax=panel(.54,.38);ax.text(.5,.5,'No qualifying examples',ha='center');ax.axis('off')

    # DNA breakends have no inferred transcript orientation. Keep the source
    # order and label each row with the corresponding full alignment in S1.
    source = PAPER/'Supp1/results/latest/strong_fusion_candidates.csv'
    with source.open(encoding="utf-8-sig") as f:
        by_event={r['event_id']:r for r in csv.DictReader(f)}
    atlas=load(PAPER/'Supp1/strong_fusions/figure_manifest.json')['overview_panels']
    assert set(by_event)=={r['event_id'] for r in atlas}
    style['junction_source_sha256']=sha(source)
    style['junctions']=len(atlas)
    section=fig.add_axes([plot_left/canvas_w,.04/canvas_h,plot_width/canvas_w,2.18/canvas_h])
    section.set_axis_off()
    section.set(xlim=(0,100),ylim=(8.15,-1.82))
    section.text(0,-1.18,"E  Candidate DNA rearrangements",weight='bold',fontsize=14.5)
    per_col=math.ceil(len(atlas)/2)
    for k,item in enumerate(atlas):
        x=51.5*(k//per_col)
        y=(k%per_col)+1.0
        row=by_event[item['event_id']]
        if k%per_col==0:
            for xx,col,ha in [(1.3,"S1","center"),(4.2,"Specimen","left"),(26.2,"Partner loci","center"),(43.4,"Templates","center")]:
                section.text(x+xx,-.28,col,weight="bold",ha=ha,va='center',fontsize=9.5)
            section.plot([x,x+48],[.22,.22],color='#566574',lw=.8)
        section.text(x+1.3,y,item["panel"],va="center",ha="center",weight="bold",fontsize=9.4)
        section.text(x+4.2,y,row["sample"],va="center",ha="left",fontsize=9.4)
        for off,ha,key in [(24.7,"right","gene_a"), (27.7,"left","gene_b")]:
            section.text(x+off,y,symbol(row[key]),fontstyle="italic",va="center",ha=ha,fontsize=9.65)
        section.plot([x+25.3,x+27.1],[y,y],color="#77868e",lw=1.0,zorder=2)
        section.scatter([x+25.3,x+27.1],[y,y],s=13,c=['#285c95','#087663'],zorder=3)
        n=int(row['split_templates'])
        section.scatter(x+39+.84*np.arange(n),np.full(n,y),s=20,color="#167970" if row["role"]=="control" else "#60408a")
        section.text(x+46.5,y,str(n),ha="center",va="center",fontsize=9.4,weight="bold")
    # Record the actual rendered typography and detect clipped or colliding labels.
    fig.canvas.draw();renderer=fig.canvas.get_renderer();fw,fh=fig.canvas.get_width_height()
    clipped=[];nonblack=[]
    for artist in fig.findobj(match=Text):
        if not artist.get_visible() or not artist.get_text().strip():continue
        if to_rgba(artist.get_color())!=to_rgba('black'):nonblack.append(artist.get_text())
        box=artist.get_window_extent(renderer)
        if box.x0<-.75 or box.y0<-.75 or box.x1>fw+.75 or box.y1>fh+.75:clipped.append(artist.get_text())
    label_collisions=[]
    for collection in sample_tick_artists+[gene_tick_artists,b_table_artists]:
        visible=[a for a in collection if a.get_visible() and a.get_text().strip()]
        for i,a in enumerate(visible):
            aa=a.get_window_extent(renderer)
            for b in visible[i+1:]:
                bb=b.get_window_extent(renderer)
                overlap_x=min(aa.x1,bb.x1)-max(aa.x0,bb.x0);overlap_y=min(aa.y1,bb.y1)-max(aa.y0,bb.y0)
                if overlap_x>1 and overlap_y>1:label_collisions.append([a.get_text(),b.get_text()])
    style.update(clipped_text=clipped,label_collisions=label_collisions,nonblack_text=nonblack,
                 agreement_axis_limits=[b_floor-1,101.5],read_count_axis_limits=[0,d_end*1.04],
                 samples=len(inv),displayed_genes=len(display_genes))
    for ext in ['pdf','svg','png']:
        fig.savefig(ROOT/f'Figure_2.{ext}',dpi=style['png_dpi'] if ext=='png' else None,facecolor='white')
    plt.close(fig)
    source=load(ROOT/'provenance/inputs.json')
    caption=["Figure 2. Variant evidence, matched-assay agreement and candidate gene alterations.",
      f"Source: {source['source_root']} ({source['source_kind']}). This figure is not a completed result of the benchmark currently running on storage_disk4. The {len(inv)} included libraries follow the Figure 1 inclusion/exclusion registry; repeated assays are not independent patients.",
      "A. Bars show unpaired somatic-candidate calls passing caller FILTER=PASS, depth >=10 and alternate-read count >=3. Illumina candidates are extracted from OncoTracer's per-sample somatic_candidate exports; ONT candidates use ClairS-TO. The different caller definitions preclude interpreting count differences as biological mutation-burden differences. Black dots show autosomal coding-overlap SNVs retaining >=10 high-quality independent read templates and >=3 alternate templates after BAM review (MAPQ >=30, base quality >=20; duplicates, secondary, supplementary, unmapped and QC-failed alignments removed). Overlapping mates are counted once; conflicting mates are excluded. The vertical scale is symmetric logarithmic with a linear region up to one. Crosses indicate a somatic caller was not run in controls; zero candidates is distinct from an omitted assay. These are research candidates, not confirmed somatic variants or clinical TMB.",
      "B. Exact unphased diploid genotype agreement at a deterministic, Illumina-ascertained SNP panel: PASS biallelic autosomal calls with DP >=10 and GQ >=20, selecting the lowest SHA256 locus hash per 1-Mb bin, then up to 1,000 bins by hash. Observed ONT calls must independently satisfy PASS, DP >=10 and GQ >=20. Imputed comparisons use exact alleles, called-genotype posterior >=0.90 and INFO/INFO_SCORE >=0.80 in both GLIMPSE2 and QUILT2. Missing, filtered and allele-mismatching calls are excluded from each denominator, never replaced with reference genotypes. Points are agreement proportions with Wilson 95% intervals. The percentage axis is focused on the observed interval range. A mode is plotted only with at least 20 jointly assessable genotypes; NA marks a pair for which no mode reaches that threshold. The counts below each sample give jointly assessable direct and imputed loci (n); they are not percentages or counts of matching genotypes. All counts and estimates, including small denominators, remain in the source tables. Imputed agreement is not independent read validation or a truth-based accuracy estimate. SNP ascertainment and low coverage limit generalization.",
      "B denominators (observed, imputed):"]
    for sample in samples:
        rr=[r for r in concord if r['sample']==sample];caption.append(sample+': '+', '.join(f"{r['comparison']} {r['matching_genotypes']}/{r['jointly_assessable']}" for r in rr))
    caption += ["C. Sixteen prespecified illustrative genes and any additional genes bearing retained coding SNV candidates are displayed. The complete audited gene list is in gene_alteration_matrix.tsv. Inclusion does not establish driver status. Red/blue cells indicate gene-overlapping relative gains/losses from Figure 1's final selected CNA intervals (including accepted ichorCNA fallback), assigned using source_library_id, not necessarily focal amplification, biallelic deletion or gene inactivation. Pale cells indicate an assessable profile without an accepted overlapping event; darker cells indicate no assessable CNA profile for that assay. A CNA measured in a paired Illumina library is not attributed to its ONT library. Dots mark retained coding-overlap SNV candidates with no >=2-template alternate support in other included controls. Lack of support in low-coverage unrelated controls does not establish somatic origin. An empty SNV cell means no retained candidate, not a callable wild-type genotype. RefGene hg38 CDS/exon intersections establish coding overlap; they do not establish protein consequence or pathogenicity. The panel is not selected by dN/dS significance.",
      "D. Independent-template allele counts for up to four examples, ranked deterministically by membership in the prespecified gene panel, alternate support on both strands, alternate count and depth, with one example per library. Reference, alternate and other high-quality bases are shown. The sample code is above each example. All examples share the same read-count axis; numbers within bar segments give their template counts. Full coordinates and counts follow:"]
    caption.append("E. Dots count split templates for candidate DNA junctions. Purple identifies tumor libraries and teal the control. The leftmost letter points to the S1 alignment. A pair of gene loci does not establish an expressed fusion.")
    for r in examples:caption.append(f"{r['sample']} ({r['genes']}): {r['chrom']}:{r['pos']} {r['ref']}>{r['alt']}; reference={r['read_ref']}, alternate={r['read_alt']}, other={r['read_other']}, alternate forward/reverse={r['alt_forward']}/{r['alt_reverse']}; FFPE status={r['ffpe_status']}; background control libraries with DP>=10={r['controls_dp10']}.")
    caption += [f"Selection assessment: dNdScv was not run. {readiness['candidate_events_after_known_link_deduplication']} deduplicated candidate coding SNVs are exported for review, but zero mutations have established somatic eligibility in this workflow. Missing matched-normal/validated somatic evidence, incomplete callability assessment and unresolved FFPE artifacts prevent a defensible cancer-selection claim. This is not evidence for neutrality or absence of selected genes.",
      "Methods references: https://github.com/im3sanger/dndscv ; https://pmc.ncbi.nlm.nih.gov/articles/PMC9958080/ ; https://www.nature.com/articles/s41467-022-32041-5 . All explanatory annotations and limitations are in this legend and the accompanying source tables."]
    text='\n\n'.join(caption)+'\n';(ROOT/'legends/Figure_2_legend.txt').write_text(text)
    import html
    page='<!doctype html><meta charset="utf-8"><title>Figure 2</title><style>body{font:16px sans-serif;max-width:1400px;margin:32px auto;color:#000}img{width:100%}pre{white-space:pre-wrap}</style><h1>Figure 2</h1><p><a href="Figure_2.pdf">PDF</a> · <a href="Figure_2.svg">SVG</a> · <a href="legends/Figure_2_legend.txt">Figure legend</a> · <a href="source_data/dndscv_readiness.json">Selection assessment</a></p><img src="Figure_2.png" alt="Variant evidence and candidate alterations"><pre>'+html.escape(text)+'</pre>'
    (ROOT/'index.html').write_text(page)
    dump(ROOT/'provenance/render.json',{'outputs':{f'Figure_2.{ext}':identity(ROOT/f'Figure_2.{ext}',True) for ext in ['pdf','svg','png']},'display_genes':display_genes,'style':style,'renderer_sha256':sha(__file__),'completed_at':now()})

def validate():
    checks=[]
    def check(ok,label):
        checks.append({'check':label,'passed':bool(ok)})
    inv=list(rows(ROOT/'source_data/library_inventory.tsv'));ids={r['library_id'] for r in inv};audit=list(rows(ROOT/'source_data/sample_variant_audit.tsv'));cand=list(rows(ROOT/'source_data/coding_candidates.tsv'))
    check(len(inv)==len(ids),'Unique library identities');check(ids=={r['library_id'] for r in rows(ROOT/'inputs/library_metadata.tsv')},'Figure 1 inclusion registry')
    excluded={r['library_id'] for r in rows(ROOT/'inputs/study_exclusion_evidence.tsv')};check(not ids&excluded,'Excluded libraries remain excluded')
    for r in audit:
        check(int(r['source_candidates'])>=int(r['screened_candidates'])>=int(r['coding_snv_candidates'])>=int(r['read_supported_coding_snvs']),r['library_id']+' monotonic audit counts')
        check(int(r['read_supported_coding_snvs'])==sum(intnum(c['retain_candidate']) for c in cand if c['library_id']==r['library_id']),r['library_id']+' candidate reconciliation')
    for r in cand:
        check(r['library_id'] in ids,'Candidate library included')
        check(is_snv(r),'Coding export is autosomal SNVs')
        check(intnum(r['read_ref'])+intnum(r['read_alt'])+intnum(r['read_other'])==intnum(r['read_dp']),'Allele count denominator')
        if intnum(r['prioritized_candidate']):check(r['analysis_role']=='tumor' and intnum(r['retain_candidate'])==1 and not r['background_control_matches'],'Prioritization respects evidence and controls')
    for r in rows(ROOT/'source_data/cross_platform_concordance.tsv'):
        n,k=int(r['jointly_assessable']),int(r['matching_genotypes']);check(0<=k<=n<=int(r['panel_sites']),'Concordance count bounds')
        p=num(r['concordance']);check((p is None and n==0) or (n>0 and abs(p-k/n)<1e-12),'Missing denominator is not zero accuracy')
    for r in rows(ROOT/'source_data/gene_alteration_matrix.tsv'):
        if r['cna_state']:check(r['cna_assessment']=='assessable','CNA event assigned to an assessable source assay')
    sel=load(ROOT/'source_data/dndscv_readiness.json');check(sel['status']=='not_run_ineligible_input','Selection gate reflects current source evidence')
    check(not list(rows(ROOT/'source_data/dndscv_eligible_input.tsv')),'No invented eligible somatic calls')
    exp=list(rows(ROOT/'source_data/dndscv_candidate_input_NOT_VALIDATED.tsv'));check(len(exp)==len({tuple(r.values()) for r in exp}),'No duplicate allele within documented assay-link groups')
    for ext in ['pdf','svg','png']:check((ROOT/f'Figure_2.{ext}').stat().st_size>10000,f'Figure {ext} exists')
    rendered=load(ROOT/'provenance/render.json')
    check(not rendered['style']['clipped_text'],'All rendered labels fit the canvas')
    check(not rendered['style']['label_collisions'],'Sample, gene and comparison-count labels do not overlap')
    check(not rendered['style']['nonblack_text'],'All figure text is black')
    check(rendered['renderer_sha256']==sha(__file__),'Figure matches current renderer')
    pdf=subprocess.check_output(['pdftotext',str(ROOT/'Figure_2.pdf'),'-'],text=True)
    for s in ['Candidate evidence','Matched assay agreement','Gene-overlapping alterations','Read evidence','Candidate DNA rearrangements']:check(s in pdf,'PDF panel '+s)
    check('Tajima' not in pdf and 'dN/dS' not in pdf,'No unsupported selection statistic in figure')
    for p in sorted(ROOT.glob('[0-9][0-9]_*.sh')):check(subprocess.run(['bash','-n',str(p)],capture_output=True).returncode==0,'Shell syntax '+p.name)
    for r in load(ROOT/'provenance/inputs.json')['inputs']+load(ROOT/'provenance/concordance_inputs.json')['inputs']:
        p=Path(r['path']);s=p.stat();check(s.st_size==r['bytes'] and s.st_mtime_ns==r['mtime_ns'],'Source unchanged '+p.name)
    result={'status':'passed' if all(r['passed'] for r in checks) else 'failed','checks':len(checks),'results':checks,'completed_at':now(),
       'command':os.environ.get('FIG2_BUILD_COMMAND','bash Fig2/07_validate_figure2.sh').rstrip(),'source_tables':{p.name:sha(p) for p in sorted((ROOT/'source_data').glob('*')) if p.is_file()}}
    dump(ROOT/'provenance/build_validation.json',result)
    if result['status']!='passed':raise RuntimeError('Validation failed: '+str([r['check'] for r in checks if not r['passed']]))
    print(f"Figure 2 validation passed: {len(checks)} checks",flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['env','prepare','audit','compare','alterations','selection','render','validate']);p.add_argument('--source-root',default=str(PAPER/'oncotracer_outputs'));a=p.parse_args()
    if a.stage=='prepare':prepare(a.source_root)
    else:{'env':environment,'audit':audit,'compare':compare,'alterations':alterations,'selection':selection,'render':render,'validate':validate}[a.stage]()
if __name__=='__main__':main()
