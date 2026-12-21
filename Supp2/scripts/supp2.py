#!/usr/bin/env python3
"""Supplementary Figure 2: auditable evidence screen in hereditary-cancer gene panels.

No variant is assigned constitutional origin, carrier status or cancer risk.
"""
from __future__ import annotations
import argparse, ast, bisect, collections, csv, gzip, hashlib, json, math, os, shutil, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import pysam

ROOT=Path(__file__).resolve().parents[1]
PAPER=ROOT.parent

sys.path.insert(0, str(PAPER / "run_settings/paper_figures"))
from bar_style import style_bars
CHROMS=[f'chr{i}' for i in range(1,23)]+['chrX','chrY']
COHORTS=['FFPE','Illumina_fresh','ONT']
POLICY={'schema':'supp2-v1','min_mapq':30,'min_baseq':20,'min_dp':10,'min_alt':3,'min_gq':20,
        'min_gp':.90,'min_info':.80,'min_alt_each_strand':1,'heterozygous_vaf':[.20,.80],
        'homozygous_alt_min_vaf':.80,'max_small_allele_length':50,'max_pileup_depth':100000,
        'workers':2,'imputation_scope':'biallelic autosomal SNVs only',
        'clinical_scope':'ClinVar-annotated short variants in the union of green genes; no de novo clinical classification'}
PANELS={243:'5.12',245:'2.40',59:'5.1'}
CLINVAR='clinvar_20261108.vcf.gz'
CLINVAR_URL='https://ftp.ncbi.nlm.nih.gov/pub/clinvar/vcf_GRCh38/'+CLINVAR

def now():return datetime.now(timezone.utc).isoformat()
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
 return h.hexdigest()
def identity(p,full=False):
 p=Path(p);s=p.stat();d={'path':str(p.absolute()),'bytes':s.st_size,'mtime_ns':s.st_mtime_ns}
 if full or s.st_size<1024**2:d['sha256']=sha(p)
 return d
def dump(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp')
 tmp.write_text(json.dumps(d,indent=2,sort_keys=True,allow_nan=False)+'\n')
 if p.is_file() and sha(p)==sha(tmp):tmp.unlink()
 else:tmp.replace(p)
def load(p):return json.loads(Path(p).read_text())
def rows(p):
 with (gzip.open(p,'rt') if str(p).endswith('.gz') else open(p,newline='')) as f:yield from csv.DictReader(f,delimiter='\t')
def table(p,data,fields=None):
 data=list(data);fields=fields or (list(data[0]) if data else [])
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 tmp=p.with_name(p.name+'.tmp')
 with tmp.open('w',newline='') as f:
  w=csv.DictWriter(f,delimiter='\t',fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(data)
 if p.is_file() and sha(p)==sha(tmp):tmp.unlink()
 else:tmp.replace(p)
def num(v,default=None):
 try:
  if isinstance(v,(tuple,list)):v=v[0] if len(v)==1 else None
  x=float(v);return x if math.isfinite(x) else default
 except (TypeError,ValueError):return default
def joined(v):return ','.join(map(str,v)) if isinstance(v,(tuple,list)) else str(v or '')
def key(r):return (r['chrom'],int(r['pos']),r['ref'],r['alt'])
def keytext(k):return ':'.join(map(str,k))
def clinical_class(sig):
 s=sig.lower().replace(' ','_')
 if 'conflict' in s:return 'Conflicting'
 if s in {'pathogenic','likely_pathogenic','pathogenic/likely_pathogenic'}:return 'P/LP'
 if s=='uncertain_significance':return 'VUS'
 if s in {'benign','likely_benign','benign/likely_benign'}:return 'B/LB'
 return 'Other'
def review_stars(review):
 if 'practice_guideline' in review:return 4
 if 'reviewed_by_expert_panel' in review:return 3
 if 'multiple_submitters' in review and 'no_conflicts' in review:return 2
 if review.startswith('criteria_provided'):return 1
 return 0

def merge_intervals(intervals,gap=0):
 out=[]
 for a,b in sorted(intervals):
  if out and a<=out[-1][1]+gap:out[-1]=(out[-1][0],max(b,out[-1][1]))
  else:out.append((a,b))
 return out

def scientific_hash():
 tree=ast.parse(Path(__file__).read_text())
 keep=[n for n in tree.body if not isinstance(n,ast.FunctionDef) or n.name not in {'render','validate','environment','main'}]
 return hashlib.sha256(ast.dump(ast.Module(body=keep,type_ignores=[]),include_attributes=False).encode()).hexdigest()
def fingerprint(paths,extra=None):
 return hashlib.sha256(json.dumps({'inputs':[identity(p) for p in paths],'policy':POLICY,'analysis_code':scientific_hash(),'extra':extra},sort_keys=True).encode()).hexdigest()
def cached(p,fp,fn):
 p=Path(p)
 if p.is_file():
  d=load(p)
  if d['fingerprint']==fp:return d['result']
 result=fn();dump(p,{'fingerprint':fp,'completed_at':now(),'result':result});return result

def variant_reader(path):
 path=Path(path)
 index=next((Path(str(path)+s) for s in ['.csi','.tbi'] if Path(str(path)+s).is_file()),None)
 if index is None or index.stat().st_mtime_ns<path.stat().st_mtime_ns:
  token=hashlib.sha256(json.dumps(identity(path),sort_keys=True).encode()).hexdigest()
  index=ROOT/'cache/indices'/f'{token}.csi';index.parent.mkdir(parents=True,exist_ok=True)
  if not index.is_file():
   tmp=index.with_name(index.name+'.tmp')
   subprocess.run(['bcftools','index','--csi','--output',str(tmp),str(path)],check=True,capture_output=True);tmp.replace(index)
 return pysam.VariantFile(str(path),index_filename=str(index))

def download(url,path):
 path=Path(path)
 if path.is_file():return
 tmp=path.with_name(path.name+'.part')
 subprocess.run(['curl','-fLsS','--retry','2','--max-time','600',url,'-o',str(tmp)],check=True)
 tmp.replace(path)

def environment():
 import numpy,matplotlib,scipy
 for t in ['bcftools','samtools','pdftotext','pdfinfo','curl']:
  if not shutil.which(t):raise RuntimeError('Missing tool: '+t)
 for d in ['cache','source_data','inputs/references','logs','provenance','legends']:(ROOT/d).mkdir(parents=True,exist_ok=True)
 dump(ROOT/'provenance/environment.json',{'python':sys.version,'versions':{m.__name__:m.__version__ for m in [pysam,numpy,matplotlib,scipy]},'policy':POLICY,'checked_at':now()})
 subprocess.run([sys.executable,'-m','unittest','discover','-s',str(ROOT/'tests'),'-v'],check=True)

def prepare():
 cfg2=load(PAPER/'Fig2/inputs/config.json');source=Path(cfg2['source_root'])
 original=list(rows(PAPER/'Fig2/source_data/library_inventory.tsv'))
 fields=['library_id','sample','collection','analysis_role','specimen_id','linked_illumina_libraries','bam','germline_vcf','imputed_vcf','imputation_root','mean_depth_x']
 inventory=[{f:r.get(f,'') for f in fields} for r in original]
 inputs=[identity(PAPER/'Fig2/source_data/library_inventory.tsv',True)]
 for folder in cfg2.get('variant_projects',['Illumina_FFPE','Illumina_Fresh','ONT_Fresh']):
  p=source/folder/'results/08_variants/variant_status.json';d=load(p)
  if d.get('overall_status')!='complete' or d.get('failed_samples'):raise RuntimeError('Refusing unfinished variant cohort: '+folder)
  inputs.append(identity(p,True))
 for lib in inventory:
  for k in ['bam','germline_vcf','imputed_vcf']:
   if lib[k]:inputs.append(identity(lib[k]))
  if lib['imputation_root']:
   files=sorted(Path(lib['imputation_root']).glob('*.imputed.bcf'))
   if len(files)!=22:raise RuntimeError('Expected 22 imputation chromosomes: '+lib['library_id'])
   inputs.extend(identity(p) for p in files)
 table(ROOT/'inputs/library_inventory.tsv',inventory,fields)
 for name in ['study_exclusion_evidence.tsv','selected_cna_events.tsv','selected_cna_summary.tsv']:
  p=PAPER/'Fig1/source_data'/name;shutil.copy2(p,ROOT/'inputs'/name);inputs.append(identity(p,True))
 fasta=Path(cfg2['reference']);refgene=Path(cfg2['annotation'])
 inputs.extend([identity(fasta),identity(str(fasta)+'.fai'),identity(refgene,True)])
 panel_records=[];symbols=set();public=[]
 for pid,version in PANELS.items():
  p=ROOT/'inputs/references'/f'panelapp_{pid}_v{version}.json'
  url=f'https://panelapp.genomicsengland.co.uk/api/v1/panels/{pid}/?version={version}'
  download(url,p);d=load(p)
  if d['version']!=version:raise ValueError('Panel version mismatch: '+str(pid))
  public.append(dict(identity(p,True),url=url,version=version,source='Genomics England PanelApp'))
  for r in d['genes']:
   if r['confidence_level']!='3':continue
   gene=r['gene_data']['gene_symbol'];symbols.add(gene)
   panel_records.append({'gene':gene,'hgnc_id':r['gene_data']['hgnc_id'],'panel_id':pid,'panel_name':d['name'],'panel_version':version,
      'inheritance':r['mode_of_inheritance'],'phenotypes':'; '.join(r.get('phenotypes',[])),
      'mode_of_pathogenicity':r.get('mode_of_pathogenicity',''),'source_url':f'https://panelapp.genomicsengland.co.uk/panels/{pid}/gene/{gene}/'})
 table(ROOT/'inputs/gene_conditions.tsv',panel_records)
 coding=collections.defaultdict(list);spans=collections.defaultdict(list)
 with refgene.open() as f:
  for line in f:
   x=line.rstrip().split('\t')
   if len(x)<16 or x[12] not in symbols or x[2] not in CHROMS:continue
   chrom,gene=x[2],x[12];spans[chrom].append((max(0,int(x[4])-2000),int(x[5])+2000))
   for a,b in zip(map(int,x[9].rstrip(',').split(',')),map(int,x[10].rstrip(',').split(','))):
    a,b=max(a,int(x[6])),min(b,int(x[7]))
    if b>a:coding[gene,chrom].append((a,b))
 gene_rows=[];events=collections.defaultdict(lambda:collections.defaultdict(list))
 for (gene,chrom),intervals in coding.items():
  for a,b in merge_intervals(intervals):events[chrom][a].append((gene,1));events[chrom][b].append((gene,-1))
 for gene in sorted(symbols):
  bp=sum(b-a for (g,c),iv in coding.items() if g==gene for a,b in merge_intervals(iv))
  rr=[r for r in panel_records if r['gene']==gene]
  gene_rows.append({'gene':gene,'coding_bp':bp,'coding_status':'included' if bp else 'no_coding_interval',
                    'panels':';'.join(sorted({str(r['panel_id']) for r in rr})),'inheritance_models':'; '.join(sorted({r['inheritance'] for r in rr}))})
 targets=[]
 for chrom in CHROMS:
  active=collections.Counter();last=None
  for pos,changes in sorted(events[chrom].items()):
   if last is not None and pos>last and active:targets.append({'chrom':chrom,'start':last,'end':pos,'genes':';'.join(sorted(active))})
   for gene,delta in changes:
    active[gene]+=delta
    if not active[gene]:del active[gene]
   last=pos
 table(ROOT/'inputs/gene_panel.tsv',gene_rows);table(ROOT/'inputs/coding_targets.tsv',targets)
 cv=ROOT/'inputs/references'/CLINVAR;download(CLINVAR_URL,cv)
 md5=ROOT/'inputs/references'/(CLINVAR+'.md5');download(CLINVAR_URL+'.md5',md5)
 expected=md5.read_text().split()[0]
 with cv.open('rb') as f:actual=hashlib.file_digest(f,'md5').hexdigest()
 if expected!=actual:raise RuntimeError('ClinVar download checksum mismatch')
 public.append(dict(identity(cv,True),url=CLINVAR_URL,source='NCBI ClinVar GRCh38',version='2026-11-08',md5=actual))
 cfg={'reference':str(fasta),'annotation':str(refgene),'source_root':str(source),'policy':POLICY,'panels':PANELS}
 dump(ROOT/'inputs/config.json',cfg)
 cv_fp=fingerprint([cv,ROOT/'inputs/gene_panel.tsv',fasta],{'stage':'clinvar_annotation'})
 cv_out=ROOT/'inputs/clinvar_panel.vcf.gz';receipt=ROOT/'provenance/clinical_annotation.json'
 if not receipt.is_file() or load(receipt).get('fingerprint')!=cv_fp or not cv_out.is_file():
  counts=collections.Counter();raw=ROOT/'cache/clinvar_panel.raw.vcf.gz'
  with pysam.FastaFile(str(fasta)) as ref,pysam.VariantFile(str(cv)) as source_vcf:
   header=pysam.VariantHeader()
   for record in source_vcf.header.records:
    if record.key in {'INFO','FILTER'}:header.add_line(str(record).strip())
   for chrom in CHROMS:header.contigs.add(chrom,length=ref.get_reference_length(chrom))
   with pysam.VariantFile(str(raw),'wz',header=header) as out:
    for r in source_vcf:
     geneinfo=joined(r.info.get('GENEINFO'));genes={s.split(':')[0] for s in geneinfo.split('|')} & symbols
     if not genes:continue
     counts['panel_records']+=1;chrom='chr'+r.chrom.removeprefix('chr')
     if chrom not in CHROMS:counts['excluded_contig']+=1;continue
     if not r.alts or len(r.alts)!=1 or any(not a or len(a)>POLICY['max_small_allele_length'] or set(a)-set('ACGT') for a in (r.ref,)+r.alts):
      counts['excluded_structural_long_or_noncanonical']+=1;continue
     if ref.fetch(chrom,r.start,r.start+len(r.ref)).upper()!=r.ref:
      counts['excluded_reference_mismatch']+=1;continue
     new=out.new_record(contig=chrom,start=r.start,id=r.id,alleles=r.alleles,qual=r.qual)
     for k,v in r.info.items():new.info[k]=v
     out.write(new);counts['included_short_variants']+=1
  subprocess.run(['bcftools','norm','-f',str(fasta),'-m','-any','-Oz','-o',str(cv_out),str(raw)],check=True,capture_output=True)
  subprocess.run(['bcftools','index','-f','-t',str(cv_out)],check=True,capture_output=True);raw.unlink()
  dump(receipt,{'fingerprint':cv_fp,'counts':dict(counts),'source':public[-1],'normalization':'bcftools norm against the same GRCh38 FASTA as the source BAMs','completed_at':now()})
 clinical=[];seen=set()
 with variant_reader(cv_out) as v:
  for r in v:
   k=(r.chrom,r.pos,r.ref,r.alts[0])
   if k in seen:raise ValueError('Duplicate normalized ClinVar allele: '+keytext(k))
   seen.add(k);g=sorted({s.split(':')[0] for s in joined(r.info.get('GENEINFO')).split('|')} & symbols)
   sig=joined(r.info.get('CLNSIG'));review=joined(r.info.get('CLNREVSTAT'))
   af=[num(r.info.get(x)) for x in ['AF_EXAC','AF_ESP','AF_TGP']];af=[x for x in af if x is not None]
   clinical.append({'chrom':r.chrom,'pos':r.pos,'ref':r.ref,'alt':r.alts[0],'genes':';'.join(g),'clinvar_id':r.id or '',
    'allele_id':joined(r.info.get('ALLELEID')),'classification':sig,'category':clinical_class(sig),'review':review,'review_stars':review_stars(review),
    'conditions':joined(r.info.get('CLNDN')),'consequence':joined(r.info.get('MC')),'conflicts':joined(r.info.get('CLNSIGCONF')),
    'population_af_max':max(af) if af else '', 'population_af_source':'ClinVar AF_EXAC/AF_ESP/AF_TGP; not gnomAD' if af else 'not_available',
    'clinvar_url':'https://www.ncbi.nlm.nih.gov/clinvar/variation/'+str(r.id)+'/'})
   spans[r.chrom].append((max(0,r.start-2),r.start+len(r.ref)+2))
 table(ROOT/'inputs/clinical_annotations.tsv',clinical)
 bed=''.join(f'{chrom}\t{a}\t{b}\n' for chrom in CHROMS for a,b in merge_intervals(spans[chrom]))
 bed_path=ROOT/'inputs/scan_regions.bed'
 if not bed_path.is_file() or bed_path.read_text()!=bed:bed_path.write_text(bed)
 inputs.extend(identity(p,True) for p in [ROOT/'inputs/gene_panel.tsv',ROOT/'inputs/gene_conditions.tsv',ROOT/'inputs/coding_targets.tsv',ROOT/'inputs/clinical_annotations.tsv',ROOT/'inputs/scan_regions.bed'])
 dump(ROOT/'provenance/inputs.json',{'prepared_at':now(),'source_root':str(source),'source_kind':'completed prior analyses','inputs':inputs,'public_references':public,
    'libraries':len(inventory),'green_genes':len(symbols),'unique_coding_bases':sum(r['end']-r['start'] for r in targets),
    'large_source_file_verification':'path, size and mtime; no claim of newly computing complete BAM/VCF hashes',
    'scope':'No source outputs or running benchmark files are modified. No patient names or identifiers beyond study sample codes are exported.'})
 print(f'Prepared {len(inventory)} libraries, {len(symbols)} green genes, {len(clinical)} normalized clinical alleles.',flush=True)

def template_bases(col):
 # Overlapping mates represent the same DNA template. Count that template once at a locus.
 calls={}
 for pr in col.pileups:
  a=pr.alignment;q=pr.query_position
  if a.flag & 3844 or a.mapping_quality<POLICY['min_mapq'] or pr.is_del or pr.is_refskip or q is None or a.query_qualities is None or a.query_qualities[q]<POLICY['min_baseq']:continue
  base=a.query_sequence[q].upper()
  if base not in 'ACGT':continue
  name=(a.get_tag('RG') if a.has_tag('RG') else '',a.query_name)
  if name in calls and calls[name][0]!=base:calls[name]=('conflict',False)
  elif name not in calls:calls[name]=(base,a.is_reverse)
 return calls

def pileup(bam,chrom,start,end):
 return bam.pileup(chrom,start,end,truncate=True,stepper='nofilter',min_base_quality=0,min_mapping_quality=0,
                   ignore_overlaps=False,ignore_orphans=False,max_depth=POLICY['max_pileup_depth'])

def coverage_one(lib):
 cfg=load(ROOT/'inputs/config.json');target=list(rows(ROOT/'inputs/coding_targets.tsv'))
 fp=fingerprint([lib['bam'],ROOT/'inputs/coding_targets.tsv'],{'stage':'coding_coverage'})
 def calculate():
  print('Coding coverage: '+lib['library_id'],flush=True)
  totals=collections.Counter();pergene=collections.defaultdict(collections.Counter);saturated=0
  with pysam.AlignmentFile(lib['bam'],'rb',reference_filename=cfg['reference']) as bam:
   for r in target:
    a,b=int(r['start']),int(r['end']);genes=r['genes'].split(';');totals['target_bp']+=b-a
    for gene in genes:pergene[gene]['target_bp']+=b-a
    if r['chrom'] not in bam.references:continue
    for col in pileup(bam,r['chrom'],a,b):
     if not a<=col.reference_pos<b:continue
     if col.nsegments>=POLICY['max_pileup_depth']:saturated+=1
     dp=sum(v[0]!='conflict' for v in template_bases(col).values())
     if not dp:continue
     bucket='dp1_4' if dp<5 else 'dp5_9' if dp<10 else 'dp10plus'
     totals[bucket]+=1;totals['depth_sum']+=dp
     for gene in genes:pergene[gene][bucket]+=1;pergene[gene]['depth_sum']+=dp
  def record(d):
   n=d['target_bp'];out={k:d[k] for k in ['target_bp','dp1_4','dp5_9','dp10plus','depth_sum']}
   out['dp0']=n-d['dp1_4']-d['dp5_9']-d['dp10plus'];out['pct_dp10plus']=100*d['dp10plus']/n if n else None
   out['mean_template_depth']=d['depth_sum']/n if n else None;return out
  return {'library':dict(library_id=lib['library_id'],sample=lib['sample'],collection=lib['collection'],saturated_bases=saturated,**record(totals)),
          'genes':[dict(library_id=lib['library_id'],gene=g,**record(v)) for g,v in sorted(pergene.items())]}
 return cached(ROOT/'cache'/('coverage_'+lib['library_id'].replace(':','_')+'.json'),fp,calculate)

def coverage():
 inv=list(rows(ROOT/'inputs/library_inventory.tsv'))
 with ThreadPoolExecutor(max_workers=POLICY['workers']) as pool:result=list(pool.map(coverage_one,inv))
 table(ROOT/'source_data/coding_coverage.tsv',[r['library'] for r in result])
 table(ROOT/'source_data/gene_coverage.tsv',[g for r in result for g in r['genes']])
 print('Coverage complete for '+str(len(result))+' libraries.',flush=True)

def normalize_allele(chrom,pos,ref,alt,fasta):
 while len(ref)>1 and len(alt)>1 and ref[-1]==alt[-1]:ref,alt=ref[:-1],alt[:-1]
 while len(ref)>1 and len(alt)>1 and ref[0]==alt[0]:ref,alt,pos=ref[1:],alt[1:],pos+1
 if len(ref)!=len(alt):
  while pos>1 and ref[-1]==alt[-1]:
   previous=fasta.fetch(chrom,pos-2,pos-1).upper();ref,alt,pos=previous+ref[:-1],previous+alt[:-1],pos-1
 return chrom,pos,ref,alt

def read_alleles(bam,k,fasta):
 chrom,pos,ref,alt=k;calls={};method='SNV'
 if len(ref)==len(alt)==1:
  for col in pileup(bam,chrom,pos-1,pos):
   if col.reference_pos==pos-1:calls=template_bases(col)
  coded={n:('ref' if b==ref else 'alt' if b==alt else b if b=='conflict' else 'other',rev) for n,(b,rev) in calls.items()}
 else:
  method='MNV' if len(ref)==len(alt) else 'normalized_CIGAR_indel'
  if len(ref)!=len(alt) and min(len(ref),len(alt))!=1:return {'read_review_status':'complex_allele_not_assessed','read_method':'complex'}
  coded={}
  for a in bam.fetch(chrom,max(0,pos-2),pos+len(ref)):
   if a.flag & 3844 or a.mapping_quality<POLICY['min_mapq'] or a.query_qualities is None:continue
   allele=None;q=0;rp=a.reference_start
   for op,length in a.cigartuples or []:
    if op==1 and rp>0 and q>0 and q+length<len(a.query_sequence):
     anchor=fasta.fetch(chrom,rp-1,rp).upper();event=normalize_allele(chrom,rp,anchor,anchor+a.query_sequence[q:q+length].upper(),fasta)
     if event==k and min(a.query_qualities[q-1:q+length+1])>=POLICY['min_baseq']:allele='alt'
    elif op==2 and rp>0 and q>0 and q<len(a.query_sequence):
     rr=fasta.fetch(chrom,rp-1,rp+length).upper();event=normalize_allele(chrom,rp,rr,rr[0],fasta)
     if event==k and min(a.query_qualities[q-1:q+1])>=POLICY['min_baseq']:allele='alt'
    if op in (0,1,4,7,8):q+=length
    if op in (0,2,3,7,8):rp+=length
   if allele is None:
    aligned={rp:qp for qp,rp in a.get_aligned_pairs(matches_only=True) if rp is not None and pos-1<=rp<pos+len(ref)}
    required=list(range(pos-1,pos+len(ref)-(0 if len(ref)!=len(alt) else 1)))
    if required and all(x in aligned for x in required):
     qq=[aligned[x] for x in required]
     if qq==list(range(qq[0],qq[0]+len(qq))) and min(a.query_qualities[i] for i in qq)>=POLICY['min_baseq']:
      seq=''.join(a.query_sequence[aligned[x]].upper() for x in range(pos-1,pos-1+len(ref)))
      allele='ref' if seq==ref else 'alt' if len(ref)==len(alt) and seq==alt else 'other'
   if allele is None:continue
   name=(a.get_tag('RG') if a.has_tag('RG') else '',a.query_name)
   if name in coded and coded[name][0]!=allele:coded[name]=('conflict',False)
   elif name not in coded:coded[name]=(allele,a.is_reverse)
 c=collections.Counter(a for a,_ in coded.values());dp=c['ref']+c['alt']+c['other']
 return {'read_review_status':'reviewed','read_method':method,'read_dp':dp,'read_ref':c['ref'],'read_alt':c['alt'],'read_other':c['other'],
         'read_conflict':c['conflict'],'alt_forward':sum(x=='alt' and not rev for x,rev in coded.values()),
         'alt_reverse':sum(x=='alt' and rev for x,rev in coded.values()),'read_vaf':c['alt']/dp if dp else None}

def direct_call(rec):
 c=dict(next(iter(rec.samples.values())));gt=c.get('GT');ad=c.get('AD')
 return {'direct_gt':'/'.join('.' if x is None else str(x) for x in (gt or [])),
  'direct_alt_gt':int(bool(gt) and all(x is not None for x in gt) and 1 in gt),
  'direct_alt_copies':sum(x==1 for x in (gt or [])),'direct_ploidy':len(gt or []),
  'direct_dp':num(c.get('DP')),'direct_gq':num(c.get('GQ')),'direct_alt_reads':num(ad[1]) if ad and len(ad)>1 else None,
  'direct_ref_reads':num(ad[0]) if ad else None,'direct_filter':';'.join(rec.filter.keys()) or '.',
  'original_multiallelic':int(rec.info.get('SUPP2_N_ALT',1))>1}

def direct_qualifies(r):
 return num(r.get('direct_alt_gt'),0)>=1 and r.get('direct_filter')=='PASS' and num(r.get('direct_dp'),0)>=POLICY['min_dp'] and num(r.get('direct_gq'),0)>=POLICY['min_gq'] and num(r.get('direct_alt_reads'),0)>=POLICY['min_alt'] and str(r.get('original_multiallelic',False)).lower() not in {'true','1'}

def imputation_call(rec):
 c=dict(next(iter(rec.samples.values())));gt=c.get('GT');gp=c.get('GP');info_fields=dict(rec.info);info=num(info_fields.get('INFO',info_fields.get('INFO_SCORE')))
 valid_gt=bool(gt) and len(gt)==2 and all(x in (0,1) for x in gt)
 probability=None
 if valid_gt and gp and len(gp)==3 and all(num(x) is not None and 0<=x<=1 for x in gp) and abs(sum(gp)-1)<=.01:probability=num(gp[sum(gt)])
 alt=int(valid_gt and 1 in gt)
 return {'imputed_gt':'/'.join('.' if x is None else str(x) for x in (gt or [])), 'imputed_alt_gt':alt,
         'imputed_gp':probability,'imputed_info':info,
         'imputation_pass':int(alt and num(probability,0)>=POLICY['min_gp'] and num(info,0)>=POLICY['min_info'])}

def read_qualifies(r):
 if r.get('read_review_status')!='reviewed' or num(r.get('read_dp'),0)<POLICY['min_dp'] or num(r.get('read_alt'),0)<POLICY['min_alt']:return False
 if num(r.get('alt_forward'),0)<1 or num(r.get('alt_reverse'),0)<1:return False
 vaf=num(r.get('read_vaf'),0);copies=num(r.get('direct_alt_copies'),0);ploidy=num(r.get('direct_ploidy'),0)
 if not copies or not ploidy:return False
 return vaf>=POLICY['homozygous_alt_min_vaf'] if copies==ploidy else POLICY['heterozygous_vaf'][0]<=vaf<=POLICY['heterozygous_vaf'][1]

def scan_intervals():
 out=collections.defaultdict(list)
 with (ROOT/'inputs/scan_regions.bed').open() as f:
  for line in f:
   c,a,b=line.rstrip().split('\t');out[c].append((int(a),int(b)))
 return out

def normalized_direct(lib,regions,reference):
 target=ROOT/'cache'/('direct_'+lib['library_id'].replace(':','_')+'.vcf.gz');receipt=target.with_suffix('.json')
 fp=fingerprint([lib['germline_vcf'],ROOT/'inputs/scan_regions.bed',reference],{'stage':'normalized_direct'})
 if receipt.is_file() and target.is_file() and load(receipt)['fingerprint']==fp:return target
 raw=target.with_name(target.name+'.raw.vcf.gz')
 with variant_reader(lib['germline_vcf']) as inp:
  header=inp.header.copy();header.add_line('##INFO=<ID=SUPP2_N_ALT,Number=1,Type=Integer,Description="Number of original ALT alleles before decomposition">')
  with pysam.VariantFile(str(raw),'wz',header=header) as out:
   for chrom,intervals in regions.items():
    if chrom not in inp.header.contigs:continue
    for a,b in intervals:
     for rec in inp.fetch(chrom,a,b):
      if not a<=rec.start<b:continue
      new=rec.copy();new.translate(header);new.info['SUPP2_N_ALT']=len(new.alts or []);out.write(new)
 subprocess.run(['bcftools','norm','-f',reference,'-m','-any','-Oz','-o',str(target),str(raw)],check=True,capture_output=True)
 subprocess.run(['bcftools','index','-f','-t',str(target)],check=True,capture_output=True);raw.unlink();dump(receipt,{'fingerprint':fp})
 return target

def candidate_one(lib,clinical,regions):
 cfg=load(ROOT/'inputs/config.json');paths=[lib['germline_vcf'],lib['bam'],ROOT/'inputs/clinical_annotations.tsv',ROOT/'inputs/scan_regions.bed']
 imputed_paths=[Path(lib['imputed_vcf'])] if lib['imputed_vcf'] else sorted(Path(lib['imputation_root']).glob('*.imputed.bcf'))
 paths+=imputed_paths;fp=fingerprint(paths,{'stage':'candidate_evidence'})
 def calculate():
  print('Candidate evidence: '+lib['library_id'],flush=True)
  observed={};imputed={};counts=collections.Counter();direct_path=normalized_direct(lib,regions,cfg['reference'])
  with pysam.VariantFile(str(direct_path)) as v:
   for rec in v:
    if not rec.alts or len(rec.alts)!=1:continue
    k=(rec.chrom,rec.pos,rec.ref,rec.alts[0]);call=direct_call(rec)
    if call['direct_alt_gt']:counts['direct_panel_region_alt_calls']+=1
    if k not in clinical:continue
    if k in observed and observed[k]!=call:raise ValueError('Conflicting duplicated direct allele: '+keytext(k))
    observed[k]=call
  for path in imputed_paths:
   with variant_reader(path) as v:
    for chrom,intervals in regions.items():
     if chrom not in CHROMS[:22] or chrom not in v.header.contigs:continue
     for a,b in intervals:
      for rec in v.fetch(chrom,a,b):
       if not a<=rec.start<b or len(rec.ref)!=1 or not rec.alts or len(rec.alts)!=1 or len(rec.alts[0])!=1:continue
       k=(rec.chrom,rec.pos,rec.ref,rec.alts[0])
       if k not in clinical or clinical[k]['category']=='B/LB':continue
       call=imputation_call(rec)
       if not call['imputed_alt_gt']:continue
       if k in imputed and imputed[k]!=call:raise ValueError('Conflicting duplicated imputed allele: '+keytext(k))
       imputed[k]=call
  candidates=[]
  with pysam.AlignmentFile(lib['bam'],'rb',reference_filename=cfg['reference']) as bam,pysam.FastaFile(cfg['reference']) as ref:
   for k in sorted(set(observed)|set(imputed)):
    ann=clinical[k];dc=observed.get(k,{});ic=imputed.get(k,{})
    if not dc.get('direct_alt_gt') and not ic.get('imputed_alt_gt'):continue
    counts['annotated_'+ann['category']]+=1
    if ann['category']=='B/LB':continue
    r=dict(ann,library_id=lib['library_id'],sample=lib['sample'],collection=lib['collection'],analysis_role=lib['analysis_role'],**dc,**ic)
    r['direct_caller_pass']=int(direct_qualifies(r))
    if ann['category']=='P/LP' or r['direct_caller_pass']:
     r.update(read_alleles(bam,k,ref))
    else:r['read_review_status']='not_reviewed_below_caller_threshold'
    r['read_qc_pass']=int(read_qualifies(r));r['direct_read_supported']=int(r['direct_caller_pass'] and r['read_qc_pass'])
    r['evidence_status']='direct_read_supported' if r['direct_read_supported'] else 'imputation_only_for_retention' if r.get('imputation_pass') else 'insufficient_evidence'
    flags=[]
    if not r.get('direct_alt_gt'):flags.append('no_direct_alternate_genotype')
    if not r['direct_caller_pass']:flags.append('caller_filter_depth_genotype_or_multiallelic_gate')
    if r['read_review_status']=='reviewed':
     if r['read_dp']<POLICY['min_dp']:flags.append('fewer_than_10_independent_templates')
     if r['read_alt']<POLICY['min_alt']:flags.append('fewer_than_3_alternate_templates')
     if min(r['alt_forward'],r['alt_reverse'])<1:flags.append('alternate_not_observed_on_both_strands')
     if not r['read_qc_pass'] and not flags:flags.append('allele_balance_gate')
    else:flags.append(r['read_review_status'])
    if lib['collection']=='FFPE':flags.append('FFPE_artifacts_not_independently_excluded')
    if ann['category']=='Conflicting':flags.append('conflicting_clinical_assertions')
    if ann['category']=='VUS':flags.append('VUS_is_not_a_susceptibility_finding')
    if num(ann.get('population_af_max'),0)>.01:flags.append('population_frequency_above_1_percent_context_review')
    flags.append('constitutional_origin_unconfirmed');r['flags']=';'.join(flags)
    r['clinical_interpretation']='Variant annotation only; disease, inheritance and mechanism require review; no patient cancer-risk assignment.'
    candidates.append(r)
  return {'candidates':candidates,'counts':dict(library_id=lib['library_id'],sample=lib['sample'],collection=lib['collection'],**counts)}
 return cached(ROOT/'cache'/('candidates_'+lib['library_id'].replace(':','_')+'.json'),fp,calculate)

def candidates():
 clinical={key(r):r for r in rows(ROOT/'inputs/clinical_annotations.tsv')};regions=scan_intervals();inv=list(rows(ROOT/'inputs/library_inventory.tsv'))
 with ThreadPoolExecutor(max_workers=POLICY['workers']) as pool:result=list(pool.map(lambda lib:candidate_one(lib,clinical,regions),inv))
 data=[r for result_one in result for r in result_one['candidates']]
 fields=['library_id','sample','collection','analysis_role','chrom','pos','ref','alt','genes','category','classification','review_stars','conditions','evidence_status','direct_read_supported']+sorted(set().union(*(r.keys() for r in data))-{'library_id','sample','collection','analysis_role','chrom','pos','ref','alt','genes','category','classification','review_stars','conditions','evidence_status','direct_read_supported'})
 table(ROOT/'source_data/candidate_observations.tsv',data,fields)
 counts=[r['counts'] for r in result];table(ROOT/'source_data/annotation_counts.tsv',counts,sorted(set().union(*(r.keys() for r in counts))))
 print('Candidate observations: '+str(len(data)),flush=True)


def summarize():
 data=list(rows(ROOT/'source_data/candidate_observations.tsv'));inv=list(rows(ROOT/'inputs/library_inventory.tsv'))
 inventory={r['library_id']:r for r in inv};condition=list(rows(ROOT/'inputs/gene_conditions.tsv'))
 cna=list(rows(ROOT/'inputs/selected_cna_events.tsv'))
 # Record assay-specific copy-number context without assigning inherited origin.
 cna_context=[]
 for r in data:
  if r['direct_read_supported']!='1':continue
  hits=[e for e in cna if e['source_library_id']==r['library_id'] and 'chr'+e['chrom'].removeprefix('chr')==r['chrom'] and int(e['start'])<=int(r['pos'])<=int(e['end'])]
  cna_context.append({'library_id':r['library_id'],'variant':keytext(key(r)),'genes':r['genes'],
    'overlapping_relative_cna':';'.join(sorted({e['state'] for e in hits})),
    'interpretation':'Overlap may affect allele balance; an absent interval does not establish a copy-neutral or germline state.'})
 table(ROOT/'source_data/copy_number_context.tsv',cna_context,['library_id','variant','genes','overlapping_relative_cna','interpretation'])
 stages=[]
 for lib in inv:
  rr=[r for r in data if r['library_id']==lib['library_id']]
  for cat in ['P/LP','VUS','Conflicting','Other']:
   cr=[r for r in rr if r['category']==cat]
   stages.append({'library_id':lib['library_id'],'sample':lib['sample'],'collection':lib['collection'],'category':cat,
                 'annotated_alt_observations':len(cr),'caller_pass':sum(r['direct_caller_pass']=='1' for r in cr),
                 'read_supported':sum(r['direct_read_supported']=='1' for r in cr),
                 'imputation_pass':sum(r.get('imputation_pass')=='1' for r in cr),
                 'confirmed_constitutional':0})
 table(ROOT/'source_data/filtering_summary.tsv',stages)
 supported=[r for r in data if r['direct_read_supported']=='1']
 ranked=sorted(supported,key=lambda r:({'P/LP':0,'VUS':1,'Conflicting':2,'Other':3}[r['category']],-int(r['review_stars']),-int(r['read_alt']),-int(r['read_dp']),r['library_id'],key(r)))
 examples=[];used_lib=set();used_allele=set()
 for r in ranked:
  if r['library_id'] in used_lib or key(r) in used_allele:continue
  examples.append(r);used_lib.add(r['library_id']);used_allele.add(key(r))
  if len(examples)==3:break
 table(ROOT/'source_data/read_examples.tsv',examples,list(data[0]) if data else ['library_id','sample'])
 table(ROOT/'source_data/direct_supported_candidates.tsv',ranked,list(data[0]) if data else ['library_id','sample'])
 # Pairing is limited to explicitly documented library links. No absent VCF site becomes 0/0.
 bycall={(r['library_id'],key(r)):r for r in data};pairs=[]
 for ont in inv:
  ill=ont['linked_illumina_libraries']
  if ont['collection']!='ONT' or not ill:continue
  kk={key(r) for r in supported if r['library_id'] in {ill,ont['library_id']}}
  for k in sorted(kk):
   a=bycall.get((ill,k),{});b=bycall.get((ont['library_id'],k),{})
   both=a.get('direct_read_supported')=='1' and b.get('direct_read_supported')=='1'
   status='directly_supported_both' if both else 'direct_one_imputed_other' if (a.get('direct_read_supported')=='1' and b.get('imputation_pass')=='1') or (b.get('direct_read_supported')=='1' and a.get('imputation_pass')=='1') else 'other_assay_not_directly_assessable'
   pairs.append({'illumina_library':ill,'ont_library':ont['library_id'],'variant':keytext(k),'genes':(a or b)['genes'],
      'category':(a or b)['category'],'illumina_evidence':a.get('evidence_status','no_retained_alternate_call'),
      'ont_evidence':b.get('evidence_status','no_retained_alternate_call'),'comparison':status,
      'interpretation':'Allele-support comparison; neither inheritance nor truth-based accuracy is established.'})
 table(ROOT/'source_data/matched_platform_evidence.tsv',pairs,['illumina_library','ont_library','variant','genes','category','illumina_evidence','ont_evidence','comparison','interpretation'])
 n_plp=sum(r['category']=='P/LP' for r in supported)
 report={'completed_at':now(),'libraries':len(inv),'genes':len(list(rows(ROOT/'inputs/gene_panel.tsv'))),'candidate_observations':len(data),
  'direct_supported_observations':len(supported),'direct_supported_P_LP_observations':n_plp,
  'direct_supported_VUS_observations':sum(r['category']=='VUS' for r in supported),
  'confirmed_constitutional_variants':0,'confirmed_cancer_predisposition_findings':0,
  'decision':'candidate_followup_only' if n_plp else 'no_directly_supported_P_LP_candidates_under_prespecified_filters',
  'limitations':['A germline caller label does not establish constitutional origin; no matched non-tumor validation is provided.',
    'Low coverage prevents a negative hereditary-cancer interpretation. Coding coverage is a depth metric, not validated diagnostic sensitivity.',
    'The screen uses ClinVar-annotated short variants; unclassified novel alleles, larger structural variants, repeat expansions, epigenetic changes and variants outside the selected panels are not exhaustively interpreted.',
    'VUS, conflicting classifications and other annotations are not cancer-susceptibility findings.',
    'Imputation is evaluated separately and never substitutes for direct read support. Rare/private variant sensitivity is not established.',
    'PanelApp inheritance/phenotype context is recorded per gene and panel; a P/LP assertion can concern another condition or a recessive allele.',
    'Tumor copy-number changes, clonal hematopoiesis and FFPE damage can complicate genotype interpretation. Two sequencing platforms do not establish germline origin.',
    'ClinVar population-frequency fields are incomplete historical data, not a comprehensive gnomAD rarity screen.',
    'Known assay links do not establish independence of every patient; no association, enrichment, penetrance, PRS or cancer-risk estimate is computed.']}
 dump(ROOT/'source_data/interpretation.json',report)
 print(json.dumps({k:v for k,v in report.items() if k!='limitations'},indent=2),flush=True)

# Rendering and final validation are appended below.

def main():
 p=argparse.ArgumentParser(description=__doc__)
 stages={'env':'environment','prepare':'prepare','coverage':'coverage','candidates':'candidates','summarize':'summarize','render':'render','validate':'validate'}
 p.add_argument('stage',choices=stages);args=p.parse_args();globals()[stages[args.stage]]()

def render():
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 import matplotlib.patches as patches
 from matplotlib.text import Text
 from matplotlib.colors import to_rgba
 import numpy as np
 inv=list(rows(ROOT/'inputs/library_inventory.tsv'));cov={r['library_id']:r for r in rows(ROOT/'source_data/coding_coverage.tsv')}
 filtered=list(rows(ROOT/'source_data/filtering_summary.tsv'));supported=list(rows(ROOT/'source_data/direct_supported_candidates.tsv'))
 examples=list(rows(ROOT/'source_data/read_examples.tsv'));assessment=load(ROOT/'source_data/interpretation.json')
 all_candidates=list(rows(ROOT/'source_data/candidate_observations.tsv'))
 example_mode='direct_supported'
 if not examples and not supported:
  example_mode='unretained_P_LP_review'
  ranked=sorted((r for r in all_candidates if r['category']=='P/LP' and r['read_review_status']=='reviewed'),
    key=lambda r:(-int(r['read_alt']),-int(r['read_dp']),-int(r['review_stars']),r['library_id'],key(r)))
  used_lib=set();used_variant=set()
  for r in ranked:
   if r['library_id'] in used_lib or key(r) in used_variant:continue
   examples.append(r);used_lib.add(r['library_id']);used_variant.add(key(r))
   if len(examples)==3:break
 plotted=[dict(r,example_selection=example_mode) for r in examples]
 table(ROOT/'source_data/plotted_read_examples.tsv',plotted,list(all_candidates[0])+['example_selection'] if all_candidates else ['library_id','example_selection'])
 colors={'FFPE':'#5E418B','Illumina_fresh':'#A43D20','ONT':'#176D86'}
 labels={'FFPE':'FFPE','Illumina_fresh':'Fresh Illumina','ONT':'ONT'}
 catcolors={'P/LP':'#B83A39','VUS':'#7957A3','Conflicting':'#A43D20','Other':'#176D86'}
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10.5,'text.color':'black','axes.labelcolor':'black',
  'xtick.color':'black','ytick.color':'black','axes.titlesize':14.5,'axes.titleweight':'bold','axes.labelsize':11,
  'axes.linewidth':1.05,'xtick.labelsize':10.5,'ytick.labelsize':10.5,'xtick.major.size':4.5,'ytick.major.size':4.5,
  'xtick.major.width':1.05,'ytick.major.width':1.05,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none'})
 n_display=min(14,len({g for r in supported for g in r['genes'].split(';')}))
 matrix_height=min(2.90,max(.55,.24*n_display)) if n_display else 2.90
 compact_by=2.90-matrix_height
 style={'canvas_inches':[10.5,11.8-compact_by],'matrix_height_inches':matrix_height,'sample_label_pt':9.5,'tick_label_pt':10.5,'panel_title_pt':14.5,'png_dpi':400}
 fig=plt.figure(figsize=style['canvas_inches']);fw,fh=style['canvas_inches'];left=.98;width=fw-left-.18
 def panel(bottom,height,x=left,w=width):return fig.add_axes([x/fw,bottom/fh,w/fw,height/fh])
 positions=[];groups=[];last=None;group=-1
 for i,r in enumerate(inv):
  if r['collection']!=last:group+=1;groups.append({'collection':r['collection'],'indices':[]});last=r['collection']
  positions.append(i+group*1.15);groups[-1]['indices'].append(i)
 xx=np.asarray(positions);xlim=(-.75,xx[-1]+.75);collections_to_check=[]
 ax=panel(9.95-compact_by,1.30);ax.set_axisbelow(True)
 coverage_colors=['#bac8d2','#3793a2','#205780','#201c47'];bottom=np.zeros(len(inv))
 for field,color,label in zip(['dp0','dp1_4','dp5_9','dp10plus'],coverage_colors,['0','1–4','5–9','≥10 templates']):
  vals=np.asarray([100*int(cov[r['library_id']][field])/int(cov[r['library_id']]['target_bp']) for r in inv])
  ax.bar(xx,vals,bottom=bottom,width=.84,color=color,linewidth=0,label=label,zorder=2);bottom+=vals
 ax.set_xlim(*xlim);ax.set_ylim(0,103);ax.set_yticks([0,25,50,75,100]);ax.set_ylabel('Coding bases (%)')
 ax.set_title('A  Coding-base coverage',loc='left',pad=12)
 # Align each section rule with the common left and right panel margins.
 for y in (11.33-compact_by, 8.61-compact_by, 5.98-compact_by, 1.18):
  fig.add_artist(matplotlib.lines.Line2D([left/fw,(left+width)/fw],[y/fh]*2,
                 transform=fig.transFigure,color='#607480',lw=.75))
 ax.set_xticks(xx,[r['sample'] for r in inv],rotation=90,fontsize=9.5);ax.tick_params(axis='x',length=3,pad=3)
 ax.legend(loc='lower right',bbox_to_anchor=(1,1.01),ncol=4,frameon=False,fontsize=9.7,handlelength=1.05,columnspacing=1,borderaxespad=0)
 ax.grid(axis='y',color='#E4E6E9',lw=.65);ax.spines[['top','right']].set_visible(False)
 collections_to_check.append(ax.get_xticklabels())
 # P/LP counts are variant-by-library observations, never percentages of patients.
 ax=panel(6.85-compact_by,1.70,x=2.55,w=fw-2.55-.18);ax.set_axisbelow(True)
 stages=[('annotated_alt_observations','P/LP ALT calls'),('caller_pass','Caller QC'),('read_supported','Read QC')]
 maximum=1;b_values={}
 for ci,cohort in enumerate(COHORTS):
  rr=[r for r in filtered if r['collection']==cohort and r['category']=='P/LP']
  vals=[sum(int(r[k]) for r in rr) for k,_ in stages];maximum=max(maximum,*vals);b_values[cohort]=vals
  yy=np.arange(3)+(ci-1)*.23
  ax.barh(yy,vals,height=.20,color=colors[cohort],label=labels[cohort],zorder=3)
  for y,value in zip(yy,vals):ax.annotate(str(value),(value,y),xytext=(4,0),textcoords='offset points',ha='left',va='center',fontsize=10)
 ax.set_xscale('symlog',linthresh=1);ax.set_xlim(0,maximum*2.2);ax.set_ylim(2.55,-.55)
 ticks=[v for v in [0,1,10,100,1000,10000] if v<=maximum*2.2];ax.set_xticks(ticks,[f'{v:,}' for v in ticks])
 ax.set_yticks(range(3),[v for _,v in stages]);ax.tick_params(axis='y',length=0,pad=8)
 ax.set_xlabel('Variant–library observations',labelpad=4);ax.grid(axis='x',color='#E4E6E9',lw=.65);ax.spines[['top','right','left']].set_visible(False)
 fig.text(left/fw,(8.73-compact_by)/fh,'B  P/LP evidence filtering',ha='left',va='bottom',fontsize=14.5,fontweight='bold')
 ax.legend(loc='lower right',bbox_to_anchor=(1,1.08),ncol=3,frameon=False,fontsize=9.8,columnspacing=1,handlelength=1.05,borderaxespad=0)
 # Show retained variants with their original clinical uncertainty. Empty cells do not mean wild type.
 gene_counts=collections.defaultdict(collections.Counter)
 for r in supported:
  for g in r['genes'].split(';'):gene_counts[g][r['category']]+=1
 display_genes=sorted(gene_counts,key=lambda g:(-gene_counts[g]['P/LP'],-sum(gene_counts[g].values()),g))[:14]
 panel_c_title='C  Directly supported annotated variants' if display_genes else 'C  Read support for P/LP annotations'
 ax=panel(2.80,matrix_height) if display_genes else panel(2.35,3.35)
 if display_genes:
  lookup=collections.defaultdict(set)
  for r in supported:
   for g in r['genes'].split(';'):lookup[r['library_id'],g].add(r['category'])
  for x,lib in zip(xx,inv):
   for y,gene in enumerate(display_genes):
    ax.add_patch(patches.Rectangle((x-.47,y-.46),.94,.92,facecolor='#F0F1F3',edgecolor='white',lw=.35))
    cc=[c for c in catcolors if c in lookup[lib['library_id'],gene]]
    for j,cat in enumerate(cc):ax.add_patch(patches.Rectangle((x-.42,y-.40+j*.80/len(cc)),.84,.80/len(cc),facecolor=catcolors[cat],edgecolor='none'))
  ax.set_xlim(*xlim);ax.set_ylim(len(display_genes)-.45,-.60)
  ax.set_yticks(range(len(display_genes)),display_genes,fontsize=10.5,fontstyle="italic");ax.tick_params(axis='y',length=0,pad=5)
  ax.set_xticks(xx,[r['sample'] for r in inv],rotation=90,fontsize=9.5);ax.tick_params(axis='x',length=3,pad=3)
  collections_to_check.extend([ax.get_xticklabels(),ax.get_yticklabels()])
  for group in groups:
   ii=group['indices'];a,b=xx[ii[0]]-.47,xx[ii[-1]]+.47
   ax.plot([a,b],[1.015,1.015],transform=ax.get_xaxis_transform(),clip_on=False,color=colors[group['collection']],lw=2)
   ax.text((a+b)/2,1.03,labels[group['collection']],ha='center',va='bottom',transform=ax.get_xaxis_transform(),fontsize=10.3)
  handles=[patches.Patch(color=catcolors[c],label=c) for c in catcolors if any(r['category']==c for r in supported)]
  handles.append(patches.Patch(facecolor='#F0F1F3',edgecolor='#CCD0D5',label='No retained candidate'))
  fig.legend(handles=handles,loc='center',bbox_to_anchor=((left+width/2)/fw,1.65/fh),ncol=5,frameon=False,fontsize=10,columnspacing=1.3,handlelength=1.1)
 else:
  reviewed=[r for r in all_candidates if r['category']=='P/LP' and r['read_review_status']=='reviewed']
  for cohort in COHORTS:
   rr=[r for r in reviewed if r['collection']==cohort];points=[]
   for r in rr:
    token=hashlib.sha256((r['library_id']+keytext(key(r))).encode()).digest()
    points.append((int(r['read_dp'])+(token[0]/255-.5)*.24,int(r['read_alt'])+(token[1]/255-.5)*.24))
   if points:ax.scatter([p[0] for p in points],[p[1] for p in points],s=32,color=colors[cohort],edgecolors='white',linewidths=.4,alpha=.8,label=labels[cohort],zorder=3)
  xmax=max(12,max((int(r['read_dp']) for r in reviewed),default=0)+1);ymax=max(4,max((int(r['read_alt']) for r in reviewed),default=0)+1)
  ax.set_xlim(-.5,xmax);ax.set_ylim(-.35,ymax)
  ax.axvline(POLICY['min_dp'],color='black',ls='--',lw=1,zorder=2);ax.axhline(POLICY['min_alt'],color='black',ls='--',lw=1,zorder=2)
  ax.set_xlabel('Independent templates',labelpad=5);ax.set_ylabel('Alternate templates')
  ax.grid(color='#E4E6E9',lw=.65);ax.set_axisbelow(True)
  handles=[plt.Line2D([],[],marker='o',ls='',color=colors[c],label=labels[c],ms=7) for c in COHORTS if any(r['collection']==c for r in reviewed)]
  fig.legend(handles=handles,loc='center',bbox_to_anchor=((left+width/2)/fw,1.65/fh),ncol=3,frameon=False,fontsize=10)
 ax.set_title(panel_c_title,loc='left',pad=27 if display_genes else 12)
 for sp in ax.spines.values():sp.set_visible(False)
 header=panel(1.23,.23);header.axis('off')
 header.text(0,.5,'D  Read evidence' if example_mode=='direct_supported' else 'D  P/LP read review',ha='left',va='center',fontsize=14.5,fontweight='bold',transform=header.transAxes)
 read_colors={'Reference':'#CDD6DC','Alternate':'#B09CD1','Other':'#E3B971'}
 drawn=['Reference','Alternate']+(['Other'] if any(int(r['read_other']) for r in examples) else [])
 header.legend(handles=[patches.Patch(color=read_colors[c],label=c) for c in drawn],loc='center right',frameon=False,ncol=3,fontsize=10.3,borderaxespad=0,handlelength=1.1)
 if examples:
  maximum=max(int(r['read_dp']) for r in examples);step=max(5,math.ceil(maximum/3/5)*5);end=math.ceil(maximum/step)*step
  gap=.42;ww=(width-gap*(len(examples)-1))/len(examples)
  for i,r in enumerate(examples):
   a=panel(.54,.38,x=left+i*(ww+gap),w=ww);offset=0
   for field,label in [('read_ref','Reference'),('read_alt','Alternate'),('read_other','Other')]:
    n=int(r[field])
    if n:
     a.barh(0,n,left=offset,height=.7,color=read_colors[label],edgecolor='white',lw=.6)
     a.text(offset+n/2,0,str(n),ha='center',va='center',fontsize=11,fontweight='bold')
    offset+=n
   a.set_xlim(0,end*1.04);a.set_ylim(-.6,.6);a.set_yticks([]);a.set_xticks(range(0,end+1,step));a.set_xlabel('Read templates',fontsize=10.5,labelpad=3)
   a.set_title(r['sample']+'  |  ',loc='left',fontsize=11.2,pad=5)
   a.text(.30,1.16,r['genes'].replace(';',' / '),transform=a.transAxes,ha='left',va='bottom',fontsize=11.2,weight='bold',style='italic');a.spines[['top','left','right']].set_visible(False)
 else:
  a=panel(.54,.38);a.axis('off');a.text(0,.5,'Qualifying read-supported examples: 0',ha='left',va='center',fontsize=11)
 style_bars(fig, outline_scale=.5)
 fig.canvas.draw();renderer=fig.canvas.get_renderer();px,py=fig.canvas.get_width_height();clipped=[];nonblack=[];collisions=[]
 for text in fig.findobj(match=Text):
  if not text.get_visible() or not text.get_text().strip():continue
  box=text.get_window_extent(renderer)
  if min(box.x0,box.y0)<-.75 or box.x1>px+.75 or box.y1>py+.75:clipped.append(text.get_text())
  if to_rgba(text.get_color())!=to_rgba('black'):nonblack.append(text.get_text())
 for coll in collections_to_check:
  for i,a in enumerate(coll):
   aa=a.get_window_extent(renderer)
   for b in coll[i+1:]:
    bb=b.get_window_extent(renderer)
    if min(aa.x1,bb.x1)-max(aa.x0,bb.x0)>1 and min(aa.y1,bb.y1)-max(aa.y0,bb.y0)>1:collisions.append([a.get_text(),b.get_text()])
 style.update(clipped_text=clipped,label_collisions=collisions,nonblack_text=nonblack,display_genes=display_genes,panel_B_counts=b_values,panel_c_title=panel_c_title,example_selection=example_mode)
 for ext in ['pdf','svg','png']:fig.savefig(ROOT/f'Supplementary_Figure_2.{ext}',dpi=400 if ext=='png' else None,facecolor='white')
 plt.close(fig)
 provenance=load(ROOT/'provenance/inputs.json');clinical=load(ROOT/'provenance/clinical_annotation.json')
 caption=["Supplementary Figure 2. Evidence assessment of ClinVar-annotated variants in hereditary-cancer gene panels.",
  f"Source and scope. The {len(inv)} libraries are from the completed prior analyses at {provenance['source_root']}, with the same Figure 1 study exclusions and documented assay links. Each count represents a sequencing library. A donor can contribute multiple libraries. The ongoing storage_disk4 benchmark is not incorporated. The gene set is the union of {assessment['genes']} green genes in frozen Genomics England PanelApp versions: childhood solid tumours 243 v5.12, adult solid tumours 245 v2.40, and haematological malignancies 59 v5.1. These are the recorded PanelApp versions, not a claim that each is the latest NHS signed-off version. Gene-by-panel phenotypes, inheritance models and variant-mechanism notes are preserved in inputs/gene_conditions.tsv. Gene membership alone does not make every variant a cancer-predisposition allele.",
  "Annotation. All libraries use the same NCBI ClinVar GRCh38 release dated 2026-11-08, downloaded with its publisher MD5 and a locally recorded SHA256. Exact alleles are normalized against the source GRCh38 FASTA. Only canonical short alleles of at most 50 bases on autosomes or X/Y are included; structural, longer, noncanonical and reference-mismatching records are counted in the annotation audit. RefGene defines the union of coding intervals across transcripts. Gene spans plus 2 kb and the panel's known ClinVar positions define the variant search regions. This is a known-annotation screen, not comprehensive discovery or classification of novel germline variants.",
  f"A. Percentage of {provenance['unique_coding_bases']:,} unique coding bases in the selected gene panel supported by 0, 1–4, 5–9 or at least 10 high-quality independent templates. Bases in overlapping transcripts or genes are counted only once in the pooled denominator. MQ>=30 and BQ>=20 are required; unmapped, secondary, supplementary, duplicate and QC-failed reads are excluded. Overlapping mates count once and conflicting mates are excluded. These percentages describe coding-base coverage, not validated diagnostic sensitivity or complete gene callability. Noncoding/regulatory variants, difficult homologous regions and structural variants require separate assessment.",
  "B. P/LP means the ClinVar germline classification is exactly Pathogenic, Likely pathogenic or Pathogenic/Likely pathogenic. Conflicting classifications, uncertain significance, risk alleles, low-penetrance labels, somatic oncogenicity and other assertions are kept separate. Counts are variant-by-library observations, not patients. The first stage includes an alternate genotype in a direct germline-caller or imputed file; somatic-only calls are outside this screen, before evidence filtering. Caller QC requires an alternate genotype, FILTER=PASS, DP>=10, GQ>=20 and >=3 alternate reads. Originally multiallelic records are retained for audit but excluded from this conservative genotype gate. Read QC additionally requires BAM review with >=10 independent high-quality templates, >=3 alternate templates, alternate observations on both strands, and an alternate fraction of 0.20–0.80 for heterozygous or >=0.80 for homozygous/haploid alternate calls. These are prespecified research filters, not a validated clinical germline assay. The count axis uses a symmetric-log transform with a linear region up to one; zeros are explicitly printed.",
  "Imputation. GLIMPSE2 and QUILT2 are evaluated separately from direct observations, for exact biallelic autosomal SNPs. A valid diploid alternate genotype, called-genotype GP>=0.90, a valid probability vector and INFO/INFO_SCORE>=0.80 are required for imputation support. Imputation alone never satisfies the direct-read gate. No absent record is converted to a reference genotype. Matched-platform evidence is exported only for documented sample pairs; allele agreement does not establish germline origin.",
  "C. Cells show the original ClinVar categories of candidates passing both direct caller and independent-template read QC. Up to 14 genes are displayed, ranked by the number of P/LP observations, then total retained observations and gene name. All genes and all candidates remain in source tables. If several categories occur in a cell they are shown in horizontal bands. Pale cells mean no retained candidate under these filters and must not be interpreted as callable wild-type or a negative hereditary-cancer result. VUS means variant of uncertain significance; it is not evidence of increased cancer susceptibility. P/LP annotations require disease-specific, inheritance and mechanism review, including recessive carrier contexts and potentially unrelated conditions. No new ACMG classification is assigned.",
  "D. Up to three directly supported examples are selected by clinical annotation category (P/LP, VUS, conflicting, other), review stars, alternate-template count, total depth, then stable sample/allele ordering, with one library and one exact allele per example. Reference, alternate and other template counts share a common scale. The sample code is shown above each example. SNVs/MNVs are reviewed at the exact bases; simple indel CIGAR events are left-normalized, and conflicting mates are excluded. Complex alleles are explicitly unassessed. All examples remain unconfirmed for constitutional origin. Coordinates, classification and evidence follow:"]
 if not display_genes:
  caption=[p if not p.startswith('C. ') else 'C. With no candidates passing the full direct-read gates, the panel shows BAM depth and alternate-template counts for all reviewed P/LP-labelled observations. Colors identify the assay cohort. Deterministic jitter of at most 0.12 templates in each direction separates coincident points; unjittered integer counts are in the source table. Dashed lines mark the minimum depth of 10 and alternate count of 3. Both thresholds are necessary but do not replace caller, genotype quality, strand, allele-balance and other gates. This plot describes why annotations were not retained; it does not establish inherited susceptibility.' for p in caption]
 if example_mode!='direct_supported':
  caption=[p if not p.startswith('D. ') else 'D. Read review of up to three P/LP-labelled observations that did not pass the full evidence gates. Examples are selected by alternate-template count, total depth, review stars, then stable sample/allele order, with one library and one exact allele per example. All remain unretained; they are not validated or confirmed germline findings. Reference, alternate and other counts share a common scale. The full rejection reasons are in candidate_observations.tsv. Coordinates, classifications and evidence follow:' for p in caption]
 for r in examples:caption.append(f"{r['sample']} ({r['genes']}), {r['chrom']}:{r['pos']} {r['ref']}>{r['alt']}: {r['category']}; ClinVar {r['clinvar_id']}, {r['review_stars']} review stars; condition={r['conditions']}; ref/alt/other={r['read_ref']}/{r['read_alt']}/{r['read_other']}, alternate forward/reverse={r['alt_forward']}/{r['alt_reverse']}; read method={r['read_method']}; submitted conflicting classifications={r['conflicts'] or 'none reported'}; maximum available ClinVar population AF={r['population_af_max'] or 'not available'}. {r['clinvar_url']}")
 caption += [f"Interpretation. {assessment['direct_supported_P_LP_observations']} P/LP observations and {assessment['direct_supported_VUS_observations']} VUS observations pass direct read QC. Confirmed constitutional variants: 0. Confirmed cancer-predisposition findings: 0. A variant called by a germline algorithm or observed at an approximately heterozygous fraction in tumor material is not thereby inherited. Leukemic blood is not an independent normal. Appropriate non-tumor confirmation and disease-specific interpretation are required. No cancer-risk percentages, association tests, penetrance estimates, new susceptibility genes or polygenic risk scores are inferred."]
 caption += assessment['limitations']
 caption += ['References: https://panelapp.genomicsengland.co.uk/panels/243/ ; https://panelapp.genomicsengland.co.uk/panels/245/ ; https://panelapp.genomicsengland.co.uk/panels/59/ ; https://www.ncbi.nlm.nih.gov/clinvar/docs/clinsig/ ; https://www.ncbi.nlm.nih.gov/clinvar/docs/review_status/ ; https://www.cancer.gov/about-cancer/causes-prevention/genetics/genetic-testing-fact-sheet ; https://pmc.ncbi.nlm.nih.gov/articles/PMC6924562/ .']
 legend='\n\n'.join(caption)+'\n';(ROOT/'legends/Supplementary_Figure_2_legend.txt').write_text(legend)
 import html
 (ROOT/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Supplementary Figure 2</title><style>body{font:16px sans-serif;max-width:1400px;margin:32px auto;color:#000}img{width:100%}pre{white-space:pre-wrap}</style><h1>Supplementary Figure 2</h1><p><a href="Supplementary_Figure_2.pdf">PDF</a> · <a href="Supplementary_Figure_2.svg">SVG</a> · <a href="legends/Supplementary_Figure_2_legend.txt">Figure legend</a> · <a href="source_data/interpretation.json">Interpretation</a></p><img src="Supplementary_Figure_2.png" alt="Evidence screen in hereditary-cancer gene panels"><pre>'+html.escape(legend)+'</pre>')
 dump(ROOT/'provenance/render.json',{'completed_at':now(),'style':style,'renderer_sha256':sha(__file__),
   'source_tables':{p.name:sha(p) for p in sorted((ROOT/'source_data').glob('*')) if p.is_file()},
   'outputs':{f'Supplementary_Figure_2.{e}':identity(ROOT/f'Supplementary_Figure_2.{e}',True) for e in ['pdf','svg','png']}})

def validate():
 checks=[]
 def check(ok,label):checks.append({'check':label,'passed':bool(ok)})
 inv=list(rows(ROOT/'inputs/library_inventory.tsv'));ids={r['library_id'] for r in inv};inputs=load(ROOT/'provenance/inputs.json')
 check(len(ids)==len(inv)==len(list(rows(PAPER/'Fig1/source_data/library_metadata.tsv'))),'One record per included Figure 1 library')
 check(ids=={r['library_id'] for r in rows(PAPER/'Fig2/source_data/library_inventory.tsv')},'Same study inclusion registry as Figure 2')
 check(not ids & {r['library_id'] for r in rows(ROOT/'inputs/study_exclusion_evidence.tsv')},'Excluded libraries remain excluded')
 genes={r['gene'] for r in rows(ROOT/'inputs/gene_panel.tsv')};check(len(genes)==inputs['green_genes'],'Frozen green-gene panel size')
 coding=list(rows(ROOT/'inputs/coding_targets.tsv'));last={};target=0
 for r in coding:
  a,b=int(r['start']),int(r['end']);check(a<b and a>=last.get(r['chrom'],0),'Disjoint coding interval '+r['chrom']+':'+str(a));last[r['chrom']]=b;target+=b-a
 check(target==inputs['unique_coding_bases'],'Unique coding denominator')
 cov=list(rows(ROOT/'source_data/coding_coverage.tsv'));check({r['library_id'] for r in cov}==ids,'Coverage measured for every library')
 for r in cov:
  check(sum(int(r[k]) for k in ['dp0','dp1_4','dp5_9','dp10plus'])==int(r['target_bp'])==target,'Coverage bins reconcile '+r['library_id'])
  check(int(r['saturated_bases'])==0,'No pileup saturation '+r['library_id'])
 data=list(rows(ROOT/'source_data/candidate_observations.tsv'));seen=set()
 for r in data:
  ident=(r['library_id'],key(r));check(ident not in seen,'Unique candidate observation '+r['library_id']+' '+keytext(key(r)));seen.add(ident)
  check(r['library_id'] in ids and set(r['genes'].split(';'))<=genes,'Candidate belongs to included library and panel')
  check(r['category']==clinical_class(r['classification']),'ClinVar categories remain distinct')
  check(int(r['review_stars'])==review_stars(r['review']),'ClinVar review stars match evidence')
  if r['read_review_status']=='reviewed':check(sum(int(r[k]) for k in ['read_ref','read_alt','read_other'])==int(r['read_dp']),'Read denominator reconciles')
  if r['direct_read_supported']=='1':
   check(direct_qualifies(r) and read_qualifies(r),'Retained candidate passes caller and BAM gates')
   check(r['evidence_status']=='direct_read_supported','Imputation never substitutes for read support')
  if r.get('imputation_pass')=='1':check(num(r['imputed_gp'],0)>=.9 and num(r['imputed_info'],0)>=.8,'Imputation thresholds enforced')
 kept=list(rows(ROOT/'source_data/direct_supported_candidates.tsv'))
 check({(r['library_id'],key(r)) for r in kept}=={(r['library_id'],key(r)) for r in data if r['direct_read_supported']=='1'},'Retained candidates reconcile')
 for r in rows(ROOT/'source_data/filtering_summary.tsv'):
  rr=[x for x in data if x['library_id']==r['library_id'] and x['category']==r['category']]
  check(int(r['annotated_alt_observations'])==len(rr) and int(r['caller_pass'])==sum(x['direct_caller_pass']=='1' for x in rr) and int(r['read_supported'])==sum(x['direct_read_supported']=='1' for x in rr),'Filtering counts reconcile '+r['library_id']+' '+r['category'])
 report=load(ROOT/'source_data/interpretation.json')
 check(report['confirmed_constitutional_variants']==report['confirmed_cancer_predisposition_findings']==0,'No invented inherited-risk finding')
 check(report['direct_supported_P_LP_observations']==sum(r['category']=='P/LP' for r in kept),'P/LP conclusion matches candidates')
 for src in inputs['inputs']:
  p=Path(src['path']);s=p.stat();check(s.st_size==src['bytes'] and s.st_mtime_ns==src['mtime_ns'],'Source unchanged '+p.name)
 for src in inputs['public_references']:check(sha(src['path'])==src['sha256'],'Frozen public reference checksum '+Path(src['path']).name)
 rendered=load(ROOT/'provenance/render.json')
 check(rendered['renderer_sha256']==sha(__file__),'Renderer revision matches exported figure')
 check(not rendered['style']['clipped_text'],'All text fits the canvas')
 check(not rendered['style']['label_collisions'],'Sample and gene labels do not overlap')
 check(not rendered['style']['nonblack_text'],'All figure text is black')
 for name,h in rendered['source_tables'].items():check(sha(ROOT/'source_data'/name)==h,'Rendered source table unchanged '+name)
 for ext in ['pdf','svg','png']:check((ROOT/f'Supplementary_Figure_2.{ext}').stat().st_size>10000,'Figure export '+ext)
 pdf=subprocess.check_output(['pdftotext',str(ROOT/'Supplementary_Figure_2.pdf'),'-'],text=True)
 for title in ['Coding-base coverage','P/LP evidence filtering',rendered['style']['panel_c_title'][3:],'Read evidence' if rendered['style']['example_selection']=='direct_supported' else 'P/LP read review']:check(title in pdf,'PDF panel '+title)
 for p in ROOT.glob('*.sh'):check(subprocess.run(['bash','-n',str(p)],capture_output=True).returncode==0,'Shell syntax '+p.name)
 result={'status':'passed' if all(c['passed'] for c in checks) else 'failed','checks':len(checks),'results':checks,'completed_at':now(),
   'command':os.environ.get('SUPP2_BUILD_COMMAND','bash Supp2/06_validate_supp2.sh').rstrip(),'source_tables':rendered['source_tables']}
 dump(ROOT/'provenance/build_validation.json',result)
 if result['status']!='passed':raise RuntimeError('Supplementary Figure 2 validation failed: '+str([r['check'] for r in checks if not r['passed']]))
 print(f"Supplementary Figure 2 validation passed: {len(checks):,} checks",flush=True)
