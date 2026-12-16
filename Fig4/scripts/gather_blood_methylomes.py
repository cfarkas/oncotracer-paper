#!/usr/bin/env python3
"""Discover and resume public human blood/marrow/leukemia methylome collections.

Downloads are research inputs, never automatically training labels. GEO sample
annotations, assay, coordinate descriptions, study and accession are preserved.
Only publicly downloadable supplementary files are requested; no patient upload.
"""
import argparse, concurrent.futures, csv, datetime, fcntl, gzip, hashlib, json, os, signal, sys
from pathlib import Path
import re, shutil, sqlite3, threading, time, urllib.parse, urllib.request, urllib.error
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/"blood_menet"
RAW=ROOT/"raw_data/blood_methylomes_1TB"
DB=BASE/"collection.sqlite"
sys.path.insert(0,str(ROOT/"scripts"))
from blood_collection_storage import Storage, migrate as migrate_storage
import blood_collection_manifest as frozen
STORAGE=None
STOP=threading.Event()
NETWORK_LOCK=threading.Lock()
LAST_REQUEST={}
RANGE_BYTES=16*1024*1024
SEEDS=["GSE87196","GSE186458","GSE303678","GSE197740","GSE106957",
       "GSE164040","GSE76270","GSE63409","GSE58477","GSE35069","GSE49667","GSE68456"]
QUERY=('Homo sapiens[Organism] AND gse[Entry Type] AND '
       '("methylation profiling by high throughput sequencing"[DataSet Type] OR '
       '"methylation profiling by array"[DataSet Type]) AND '
       '(blood OR marrow OR PBMC OR hematopoietic OR leukaemia OR leukemia)')
RELEVANT=re.compile(r'blood|marrow|pbmc|ha?ematopo|leuk[ae]?emi|lymphoblas|myeloblas|'
                     r'\baml\b|\ball\b|\bcll\b|monocyt|megakaryo|erythro|neutroph|'
                     r'eosinoph|basoph|dendritic|lymphocyt|\bb[ -]?cells?\b|\bt[ -]?cells?\b|'
                     r'\bnk[ -]?cells?\b|treg|cd34|cd4|cd8|progenitor|hla-dr',re.I)
METH=re.compile(r'bisul[fph]ite|methyl(?:ation|ome|seq|ated)|\bwgbs\b|\brrbs\b|'
                r'snmC|scmC|em-seq|CpG|5mC|5hmC',re.I)
OTHER_ASSAY=re.compile(r'^RNA-Seq$|^ATAC-seq$|^ChIP-Seq$|^Hi-C$|^DNase-Hypersensitivity$',re.I)
SUFFIXES=(".gz",".bz2",".zip",".tar",".h5",".hdf5",".h5ad",".rds",".rdata",
          ".bed",".bedgraph",".bw",".bigwig",".beta",".lbeta",".csv",".tsv",".txt")
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(path):
 h=hashlib.sha256()
 with Path(path).open("rb") as f:
  for b in iter(lambda:f.read(8*1024*1024),b""):h.update(b)
 return h.hexdigest()
def write_json(path,value):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 tmp=path.with_name(path.name+"."+str(threading.get_ident())+".tmp")
 tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n");tmp.replace(path)
def connect():
 c=sqlite3.connect(DB,timeout=60);c.row_factory=sqlite3.Row
 c.execute("PRAGMA busy_timeout=60000")
 return c
def initialize(args, reset_inflight=True):
 for p in [BASE,BASE/"metadata",BASE/"logs",RAW]:p.mkdir(parents=True,exist_ok=True)
 with connect() as c:
  c.executescript("""PRAGMA journal_mode=WAL;
  CREATE TABLE IF NOT EXISTS series(accession TEXT PRIMARY KEY,title TEXT,
   sample_count INTEGER,priority INTEGER,status TEXT,metadata_path TEXT,error TEXT);
  CREATE TABLE IF NOT EXISTS files(url TEXT PRIMARY KEY,accession TEXT,sample TEXT,
   title TEXT,annotations TEXT,assay TEXT,priority INTEGER,destination TEXT,
   expected_bytes INTEGER,reserved_bytes INTEGER,status TEXT,bytes INTEGER,
   sha256 TEXT,etag TEXT,last_modified TEXT,error TEXT,completed_at TEXT);
  CREATE TABLE IF NOT EXISTS settings(name TEXT PRIMARY KEY,value TEXT);
  """)
  old=c.execute("SELECT value FROM settings WHERE name='byte_ceiling'").fetchone()
  if args.max_bytes is None:args.max_bytes=int(old[0]) if old else 1_000_000_000_000
  spent=c.execute("SELECT COALESCE(SUM(reserved_bytes),0) FROM files").fetchone()[0]
  if args.max_bytes<spent:raise ValueError("Download ceiling is below existing payload reservations")
  if old and int(old[0])!=args.max_bytes:
   c.execute("INSERT OR REPLACE INTO settings VALUES(?,?)",("budget_change_"+now(),json.dumps(dict(previous=int(old[0]),current=args.max_bytes,basis="explicit --max-bytes"))))
  c.execute("INSERT OR REPLACE INTO settings VALUES('byte_ceiling',?)",(str(args.max_bytes),))
  if getattr(args,"series_file",None):
   allowed=sorted(set(Path(args.series_file).read_text().split()))
   if not allowed or any(not re.fullmatch(r'GSE[0-9]+',v) for v in allowed):raise ValueError("Invalid or empty --series-file")
   c.execute("INSERT OR REPLACE INTO settings VALUES('allowed_series',?)",(json.dumps(allowed),))
  saved=c.execute("SELECT value FROM settings WHERE name='allowed_series'").fetchone()
  args.allowed_series=json.loads(saved[0]) if saved else None
  if getattr(args,"raw_dir",None):
   c.execute("INSERT OR REPLACE INTO settings VALUES('raw_directory',?)",(str(RAW),))
  migrate_storage(c)
  frozen.migrate(c)
  saved_manifest=c.execute("SELECT value FROM settings WHERE name='frozen_manifest_sha256'").fetchone()
  args.manifest_digest=saved_manifest[0] if saved_manifest else None
  if reset_inflight:
   rows=c.execute("SELECT url,destination FROM files WHERE status='downloading'").fetchall()
   for r in rows:
    dest=Path(r["destination"])
    restored="existing_pending" if dest.is_file() and not dest.resolve().is_relative_to(RAW.resolve()) else "queued"
    c.execute("UPDATE files SET status=? WHERE url=?",(restored,r["url"]))
  for r in c.execute("SELECT url,destination FROM files WHERE status IN ('queued','download_failed','budget_deferred','disk_deferred') AND reserved_bytes>0").fetchall():
   part=Path(r["destination"]+".part")
   c.execute("UPDATE files SET reserved_bytes=? WHERE url=?",(part.stat().st_size if part.is_file() else 0,r["url"]))
  if not c.execute("SELECT 1 FROM settings WHERE name='discovery_complete'").fetchone():
   c.execute("INSERT INTO settings VALUES('discovery_complete','false')")

 write_json(BASE/"collection_policy.json",dict(created_at=now(),query=QUERY,
  new_payload_byte_ceiling=args.max_bytes,minimum_free_bytes=args.reserve_free_bytes,
  download_workers=args.workers,metadata_workers=2,raw_fastq_download=False,
  scope="Public human DNA methylation: blood, marrow, PBMC, leukemia; single cells included",
  checksum_policy="Publisher identities when supplied; otherwise first-retrieval SHA256, explicitly recorded",
  modeling_policy="Downloaded datasets require build, donor, assay and label audit before training",
  excluded="RNA-only, chromatin-only, animal-only, inaccessible controlled data, duplicate URLs",
  seeds=SEEDS,script_sha256=sha(__file__),
  clean_terminal_failed_partials=getattr(args,"clean_failed",False),
  archive_7z=getattr(args,"archive_7z",False),archive_threads=getattr(args,"archive_threads",4),
  archive_level=getattr(args,"archive_level",3),archive_min_saving=getattr(args,"archive_min_saving",.05),
  archive_verification="7z t plus exact extracted-byte SHA256 before retiring the original",
  archive_budget="Original payload bytes remain charged to the configured ceiling",
  archive_scope="New collection only; existing reference inputs and already compressed formats retained",
  allowed_series=args.allowed_series,logical_raw_directory=str(RAW),physical_raw_directory=str(RAW.resolve())))
def scope_sql(args,column="accession"):
 allowed=getattr(args,"allowed_series",None)
 clause,values=((" AND "+column+" IN ("+",".join("?" for _ in allowed)+")",list(allowed)) if allowed else ("",[]))
 if getattr(args,"manifest_digest",None):
  prefix=column.rsplit(".",1)[0]+"." if "." in column else ""
  clause+=" AND "+prefix+"url IN (SELECT url FROM frozen_payloads WHERE manifest_sha256=?)"
  values.append(args.manifest_digest)
 return clause,values

def reconcile_completed(mode="size"):
 """Check saved completions without downloading them again; recover missing files."""
 result=dict(checked=0,present=0,requeued_missing=0,adopted_archives=0,mode=mode)
 with connect() as c:
  rows=[dict(r) for r in c.execute("SELECT * FROM files WHERE status IN ('downloaded','archived','reused_existing')")]
  archives={r['url']:dict(r) for r in c.execute("SELECT * FROM archives")}
 for r in rows:
  result['checked']+=1;path=Path(r['destination']);a=archives.get(r['url'])
  if r['status']=='archived' or (not path.exists() and a and a['state']=='verified'):
   if not a or a['state'] not in ('verified','restored'):raise ValueError('Missing verified archive record: '+str(path))
   archive=Path(a['archive_path'])
   if archive.is_file():
    if archive.stat().st_size!=a['archive_bytes']:raise ValueError('Archive size changed: '+str(archive))
    receipt=json.loads(Path(a['receipt_path']).read_text())
    if receipt['archive']['sha256']!=a['archive_sha256'] or receipt['original']['sha256']!=r['sha256']:
     raise ValueError('Archive receipt disagrees with catalog: '+str(archive))
    if mode=='sha256' and sha(archive)!=a['archive_sha256']:raise ValueError('Archive SHA256 changed: '+str(archive))
    if r['status']!='archived':finish(r['url'],status='archived');result['adopted_archives']+=1
    result['present']+=1;continue
  if path.is_file():
   if path.stat().st_size!=r['bytes']:raise ValueError('Completed payload size changed: '+str(path))
   if mode=='sha256' and sha(path)!=r['sha256']:raise ValueError('Completed payload SHA256 changed: '+str(path))
   if r['status']=='archived':
    finish(r['url'],status='downloaded')
    with connect() as c:c.execute("UPDATE archives SET state='restored' WHERE url=?",(r['url'],))
   result['present']+=1;continue
  finish(r['url'],status='queued',reserved_bytes=0,bytes=None,error='Previously completed payload missing; queued for retrieval')
  with connect() as c:c.execute("UPDATE archives SET state='pending',error='Archive missing; payload requeued' WHERE url=?",(r['url'],))
  result['requeued_missing']+=1
 write_json(BASE/'completed_file_check.json',dict(updated_at=now(),**result))
 print('Completed-file check',json.dumps(result),flush=True)
 return result

def retry_missing(args):
 extra,values=scope_sql(args)
 with connect() as c:
  c.execute("UPDATE files SET status='queued',error='' WHERE status IN ('download_failed','budget_deferred','disk_deferred')"+extra,values)

def exclude_companion_files(args):
 """Keep prior downloads; omit clear non-CpG companion products from new requests."""
 extra,values=scope_sql(args);count=0
 pattern=re.compile(r'\.pairs(?:\.|$)|\.contact(?:\.|$)|\.(?:hic|mcool|cool)(?:\.|$)|\.gpc\.|(?:DMR-|JSD-|dMML-|dNME-|dMSI-)',re.I)
 with connect() as c:
  rows=c.execute("SELECT url,destination FROM files WHERE status IN ('queued','budget_deferred','disk_deferred','download_failed')"+extra,values).fetchall()
  for r in rows:
   if pattern.search(Path(r['destination']).name):
    c.execute("UPDATE files SET status='excluded_companion',error='Chromatin-contact, exogenous GpC accessibility, or derived contrast; not CpG fraction input' WHERE url=?",(r['url'],));count+=1
 print('Excluded companion files from pending downloads:',count,flush=True)
 return count

def polite_pause(url):
 host=urllib.parse.urlparse(url).hostname
 spacing=.5 if host=="www.ncbi.nlm.nih.gov" else .35
 with NETWORK_LOCK:
  current=time.monotonic();due=LAST_REQUEST.get(host,0)+spacing
  if due>current:time.sleep(due-current)
  LAST_REQUEST[host]=time.monotonic()
def request(url,headers=None,timeout=45):
 polite_pause(url)
 return urllib.request.urlopen(urllib.request.Request(url,headers={"User-Agent":"MethylomeResearchCollection/1.0",**(headers or {})}),timeout=timeout)
def json_url(url):
 for i in range(4):
  try:
   with request(url) as f:return json.load(f)
  except Exception:
   if i==3:raise
   time.sleep(2+i*3)
def priority(title,assay):
 t=title.lower()
 return (0 if re.search(r'single.cell|sorted|atlas|progenitor|hematopoietic',t) else
         10 if re.search(r'leuk|leuka|\baml\b|lymphoblas|myeloblas',t) else
         20 if re.search(r'pbmc|marrow|blood cell|lymphocyt',t) else 40)+(20 if "array" in assay.lower() else 0)
def discover_series():
 url="https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?"+urllib.parse.urlencode(
  dict(db="gds",term=QUERY,retmode="json",retmax=10000))
 d=json_url(url);write_json(BASE/"metadata/esearch.json",d)
 ids=d["esearchresult"]["idlist"]
 if int(d["esearchresult"]["count"])>len(ids):raise ValueError("Search truncated; paginate before claiming complete")
 ids=list(dict.fromkeys([str(200000000+int(s[3:])) for s in SEEDS]+ids))
 for offset in range(0,len(ids),150):
  time.sleep(.4)
  u="https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?"+urllib.parse.urlencode(
   dict(db="gds",id=",".join(ids[offset:offset+150]),retmode="json"))
  data=json_url(u);write_json(BASE/f"metadata/esummary_{offset:05d}.json",data)
  with connect() as c:
   for key,r in data["result"].items():
    if key=="uids" or "accession" not in r:continue
    acc=r["accession"]
    if not re.fullmatch("GSE[0-9]+",acc):continue
    if "Homo sapiens" not in r.get("taxon",""):continue
    pr=-100+SEEDS.index(acc) if acc in SEEDS else priority(r.get("title",""),r.get("gdstype",""))
    c.execute("INSERT OR IGNORE INTO series VALUES(?,?,?,?,?,?,?)",
     (acc,r.get("title",""),int(r.get("n_samples") or 0),pr,"pending","",""))
 print("Series catalogue ready",len(ids),"candidate records",flush=True)
def parse_soft(path):
 series={};samples=[];current=None;kind=None
 with gzip.open(path,"rt",errors="replace") as f:
  for line in f:
   if line.startswith("^SERIES"):
    kind="series";current=series;current["accession"]=[line.rstrip("\r\n").partition(" = ")[2]]
   elif line.startswith("^SAMPLE"):
    kind="sample";current={"accession":[line.rstrip("\r\n").partition(" = ")[2]]};samples.append(current)
   elif line.startswith("^"):kind=None;current=None
   elif current is not None and line.startswith("!"+kind.capitalize()+"_") and " = " in line:
    k,v=line.rstrip("\r\n").split(" = ",1);current.setdefault(k.split("_",1)[1],[]).append(v)
 return series,samples
def texts(record,*keys):
 return " | ".join(v for k in keys for v in record.get(k,[]))
def normalize_url(url):
 url=url.replace("ftp://ftp.ncbi.nlm.nih.gov/","https://ftp.ncbi.nlm.nih.gov/")
 p=urllib.parse.urlparse(url)
 if p.scheme!="https" or p.hostname!="ftp.ncbi.nlm.nih.gov":return None
 if "/geo/" not in p.path or not p.path.lower().endswith(SUFFIXES):return None
 if re.search(r'\.(fastq|fq|sra|bam|cram)(\.gz)?$',p.path,re.I):return None
 return urllib.parse.urlunparse(p._replace(query="",fragment=""))
def scan_one(record,existing):
 if STOP.is_set():return
 acc=record["accession"];path=BASE/"metadata"/(acc+"_family.soft.gz")
 try:
  if not path.exists():
   # GEO brief = metadata only. Family FTP files can include multi-GB tables.
   url="https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?"+urllib.parse.urlencode(
       dict(acc=acc,targ="all",view="brief",form="text"))
   part=path.with_suffix(".part")
   with request(url,timeout=90) as src,gzip.open(part,"wb") as dst:
    total=0;first=True
    while True:
     chunk=src.read(1024*1024)
     if not chunk:break
     if first:
      if not chunk.lstrip().startswith(b"^SERIES"):raise ValueError("GEO did not return SOFT metadata")
      first=False
     total+=len(chunk)
     if total>100*1024**2:raise ValueError("Brief metadata exceeds 100 MB")
     dst.write(chunk)
   if first:raise ValueError("Empty GEO metadata")
   part.replace(path)
   write_json(path.with_suffix(".retrieval.json"),dict(url=url,retrieved_at=now(),
              sha256=sha(path),metadata_only=True,uncompressed_bytes=total))
  series,samples=parse_soft(path);qualified=[]
  types=texts(series,"type")
  pure_methyl=bool(METH.search(types)) and not re.search(r"expression|binding|accessibility",types,re.I)
  for sample in samples:
   if "Homo sapiens" not in sample.get("organism_ch1",[]):continue
   assay=texts(sample,"library_strategy","molecule_ch1","extract_protocol_ch1","data_processing")
   strategy=texts(sample,"library_strategy")
   molecule=texts(sample,"molecule_ch1").upper()
   if "RNA" in molecule and "DNA" not in molecule:continue
   if OTHER_ASSAY.fullmatch(strategy):continue
   if not METH.search(assay+" "+texts(sample,"title")) and not pure_methyl:continue
   context=texts(sample,"title","source_name_ch1","characteristics_ch1","description")
   if not RELEVANT.search(context):continue
   qualified.append(sample)
   for k,urls in sample.items():
    if not k.startswith("supplementary_file"):continue
    for url in urls:
     url=normalize_url(url)
     if url:add_file(acc,sample["accession"][0],sample,assay,record["priority"],url,existing)
  # Series-level matrices/archives are essential for some single-cell cohorts.
  # Mixed-omics raw tar bundles are not downloaded automatically.
  types=texts(series,"type")
  pure_methyl=bool(METH.search(types)) and not re.search(r'expression|binding|accessibility',types,re.I)
  for k,urls in series.items():
   if not k.startswith("supplementary_file"):continue
   for url in urls:
    url=normalize_url(url)
    if not url:continue
    name=Path(urllib.parse.urlparse(url).path).name
    targeted=bool(RELEVANT.search(name))
    methyl_file=bool(re.search(r'cpg|methyl|beta|bisulf|mcg|allc|amethyst|\.h5$',name,re.I))
    if (qualified and pure_methyl) or (targeted and methyl_file and METH.search(types)):
     # GEO RAW archives duplicate individually provided sample supplements.
     if re.search(r'_RAW\.tar',name,re.I) and any(any(k.startswith("supplementary_file") for k in s) for s in qualified):continue
     add_file(acc,acc,series,types,record["priority"]+2,url,existing,
              scope="series_level_requires_sample_filtering")
  with connect() as c:
   c.execute("UPDATE series SET status=?,metadata_path=?,error=? WHERE accession=?",
    ("screened",str(path),"qualified_methylation_samples="+str(len(qualified)),acc))
 except Exception as e:
  with connect() as c:c.execute("UPDATE series SET status='metadata_failed',error=? WHERE accession=?",(str(e)[:1000],acc))
  print("Metadata unavailable",acc,str(e)[:120],flush=True)
def add_file(acc,sid,record,assay,pr,url,existing,scope="sample_level"):
 name=Path(urllib.parse.urlparse(url).path).name
 # A raw tar plus individually processed files is redundant and lower priority.
 if re.search(r'\.tar',name,re.I):pr+=15
 if re.search(r'idat|intensit|signal',name,re.I):pr+=25
 dest=RAW/acc/name
 known=existing.get(name) if name.startswith(("GSM","GSE")) else None
 if known:dest=known
 annotation={k:v for k,v in record.items() if k in ["characteristics_ch1","data_processing",
  "source_name_ch1","description","organism_ch1","library_strategy","platform_id","relation"]}
 annotation["collection_scope"]=scope
 with connect() as c:c.execute("INSERT OR IGNORE INTO files VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
  (url,acc,sid,texts(record,"title"),json.dumps(annotation),assay[:15000],pr,str(dest),
   None,0,"existing_pending" if known else "queued",None,None,None,None,"",None))
def discover(existing,refresh=False):
 try:
  with connect() as c:known=c.execute("SELECT count(*) FROM series").fetchone()[0]
  if not known or refresh:discover_series()
  with connect() as c:records=[dict(r) for r in c.execute("SELECT * FROM series WHERE status!='screened' ORDER BY priority,accession")]
  with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
   futures=[pool.submit(scan_one,r,existing) for r in records]
   for i,f in enumerate(concurrent.futures.as_completed(futures)):
    f.result()
    if i%25==0:print("Metadata screened",i+1,"/",len(records),flush=True)
  with connect() as c:failed=[dict(r) for r in c.execute("SELECT * FROM series WHERE status='metadata_failed' ORDER BY priority")]
  for record in failed:
   if STOP.is_set():break
   scan_one(record,existing)
  with connect() as c:c.execute("INSERT OR REPLACE INTO settings VALUES('discovery_complete','true')")
 except Exception as e:
  print("DISCOVERY FAILED",repr(e),flush=True)
  with connect() as c:c.execute("INSERT OR REPLACE INTO settings VALUES('discovery_complete',?)",("error:"+str(e),))
def remote_info(url):
 probe=url+"?download=1"
 try:
  req=urllib.request.Request(probe,method="HEAD")
  polite_pause(probe)
  with urllib.request.urlopen(req,timeout=30) as f:
   size=int(f.headers["Content-Length"]) if f.headers.get("Content-Length") else None
   if size:return size,f.headers.get("ETag"),f.headers.get("Last-Modified")
 except Exception:pass
 try:
  with request(probe,{"Range":"bytes=0-0"},timeout=30) as f:
   match=re.fullmatch(r"bytes 0-0/(\d+)",f.headers.get("Content-Range",""))
   if f.status==206 and match:return int(match[1]),f.headers.get("ETag"),f.headers.get("Last-Modified")
 except Exception:pass
 return None,None,None

def range_download(url,part,size,etag,modified,minimum_free=0,attempt=0):
 start=part.stat().st_size if part.exists() else 0
 if start>size:raise ValueError("Partial file exceeds known source size")
 while start<size:
  if STOP.is_set():raise InterruptedError("Stop requested")
  end=min(start+RANGE_BYTES,size)-1
  query=urllib.parse.urlencode(dict(download=1,range_start=start,attempt=attempt))
  with request(url+"?"+query,{"Range":f"bytes={start}-{end}"},timeout=90) as f:
   if f.status!=206 or f.headers.get("Content-Range")!=f"bytes {start}-{end}/{size}":
    raise IOError("Invalid bounded-range response")
   for key,expected in [("ETag",etag),("Last-Modified",modified)]:
    if expected is not None and f.headers.get(key)!=expected:raise ValueError("HTTP source revision changed")
   data=f.read(end-start+2)
   if len(data)!=end-start+1:raise IOError("Truncated bounded range")
  if shutil.disk_usage(RAW).free<minimum_free+len(data):raise ValueError("Disk working-space reserve reached")
  # Append only complete, identity-checked chunks.
  with part.open("ab") as out:out.write(data)
  start=end+1
 return start

def claim(args):
 with connect() as c:
  c.execute("BEGIN IMMEDIATE")
  extra,values=scope_sql(args)
  row=c.execute("SELECT * FROM files WHERE status IN ('queued','existing_pending')"+extra+" ORDER BY priority,url LIMIT 1",values).fetchone()
  if not row:return None
  r=dict(row);c.execute("UPDATE files SET status='downloading' WHERE url=?",(r["url"],))
 return r
def finish(url,**kw):
 with connect() as c:c.execute("UPDATE files SET "+",".join(k+"=?" for k in kw)+" WHERE url=?",(*kw.values(),url))
def download_one(r,args):
 dest=Path(r["destination"]);url=r["url"]
 with connect() as c:expected=c.execute("SELECT bytes,sha256 FROM frozen_payloads WHERE url=?",(url,)).fetchone()
 identity=dict(expected) if expected else None
 if r["status"]=="existing_pending":
  count=dest.stat().st_size;digest=sha(dest);frozen.check(identity,count,digest)
  finish(url,status="reused_existing",bytes=count,sha256=digest,completed_at=now());return
 size,etag,modified=remote_info(url)
 if identity:
  if size is not None and size!=identity["bytes"]:
   finish(url,status="download_failed",error="Remote byte count differs from frozen manifest",reserved_bytes=0)
   return
  size=identity["bytes"]
 allocation=size if size is not None else args.unknown_file_reservation
 if allocation>args.max_bytes:
  finish(url,status="exceeds_budget",expected_bytes=size,error="Single object exceeds total ceiling");return
 with connect() as c:
  c.execute("BEGIN IMMEDIATE")
  spent=c.execute("SELECT COALESCE(SUM(reserved_bytes),0) FROM files").fetchone()[0]
  if spent-r["reserved_bytes"]+allocation>args.max_bytes:
   c.execute("UPDATE files SET status='budget_deferred',expected_bytes=? WHERE url=?",(size,url));return
  c.execute("UPDATE files SET reserved_bytes=?,expected_bytes=?,etag=?,last_modified=? WHERE url=?",(allocation,size,etag,modified,url))
 if shutil.disk_usage(RAW).free<args.reserve_free_bytes+allocation:
  finish(url,status="disk_deferred",reserved_bytes=0,error="Working-space reserve reached");return
 dest.parent.mkdir(parents=True,exist_ok=True);part=dest.with_suffix(dest.suffix+".part")
 if part.exists() and any(r.get(k) is not None and v is not None and r[k]!=v for k,v in [("etag",etag),("last_modified",modified)]):
  part.unlink()
 try:
  for attempt in range(4):
   try:
    if size is not None and size>=2*RANGE_BYTES:
     count=range_download(url,part,size,etag,modified,args.reserve_free_bytes,attempt)
    else:
     start=part.stat().st_size if part.exists() else 0
     headers={"Range":f"bytes={start}-"} if start else {}
     with request(url,headers,timeout=60) as src:
      if start and src.status==206:
       match=re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)",src.headers.get("Content-Range",""))
       if not match or int(match[1])!=start or (size is not None and int(match[3])!=size):raise IOError("Invalid resumed-range response")
      if start and src.status!=206:start=0
      mode="ab" if start else "wb";count=start
      with part.open(mode) as out:
       while not STOP.is_set():
        data=src.read(4*1024*1024)
        if not data:break
        count+=len(data)
        if count>allocation:raise ValueError("Payload exceeds reserved bytes; increase explicit file reservation after audit")
        if shutil.disk_usage(RAW).free<args.reserve_free_bytes:raise ValueError("Disk working-space reserve reached")
        out.write(data)
    if STOP.is_set():raise InterruptedError("Stop requested")
    if size is not None and count!=size:raise IOError(f"Truncated response: {count} vs {size}")
    with part.open("rb") as f:magic=f.read(80)
    if magic.lstrip().lower().startswith((b"<html",b"<!doctype")):raise ValueError("HTML response is not methylation data")
    if dest.name.endswith(".gz") and magic[:2]!=b"\x1f\x8b":raise ValueError("Invalid gzip signature")
    if dest.name.lower().endswith(".h5") and magic[:8]!=b"\x89HDF\r\n\x1a\n":raise ValueError("Invalid HDF5 signature")
    digest=sha(part);frozen.check(identity,count,digest);part.replace(dest)
    finish(url,status="downloaded",bytes=count,reserved_bytes=count,sha256=digest,completed_at=now(),error="")
    print("Downloaded",r["accession"],dest.name,round(count/1e6,1),"MB",flush=True);return
   except (urllib.error.URLError,TimeoutError,OSError) as e:
    if attempt==3:raise
    time.sleep(3*(attempt+1))
 except Exception as e:
  # Keep only bytes actually on disk reserved after failure. An unknown-size
  # reservation must not consume 32 GB indefinitely after an HTTP error.
  partial=part.stat().st_size if part.exists() else 0
  if STOP.is_set():
   finish(url,status="queued",reserved_bytes=partial,error="Interrupted; valid partial retained for resume")
  else:
   finish(url,status="download_failed",reserved_bytes=partial,error=str(e)[:1500])
   if STORAGE is not None and getattr(args,"clean_failed",False):STORAGE.clean_failed(url=url)
def worker(args):
 while not STOP.is_set():
  r=claim(args)
  if r:download_one(r,args);continue
  with connect() as c:state=c.execute("SELECT value FROM settings WHERE name='discovery_complete'").fetchone()[0]
  if state!="false":return
  time.sleep(2)
def status():
 with connect() as c:
  counts={r[0]:r[1] for r in c.execute("SELECT status,count(*) FROM files GROUP BY status")}
  series={r[0]:r[1] for r in c.execute("SELECT status,count(*) FROM series GROUP BY status")}
  sizes={r[0]:r[1] or 0 for r in c.execute("SELECT status,SUM(bytes) FROM files GROUP BY status")}
  state=c.execute("SELECT value FROM settings WHERE name='discovery_complete'").fetchone()
  data=dict(updated_at=now(),files_by_status=counts,series_by_status=series,bytes_by_status=sizes,
            discovery_complete=state[0] if state else None,
            study_count_with_data=c.execute("SELECT count(DISTINCT accession) FROM files WHERE status IN ('downloaded','archived','reused_existing')").fetchone()[0],
            byte_ceiling=int(c.execute("SELECT value FROM settings WHERE name='byte_ceiling'").fetchone()[0]))
  data["new_payload_bytes_completed"]=sizes.get("downloaded",0)+sizes.get("archived",0)
  allowed=c.execute("SELECT value FROM settings WHERE name='allowed_series'").fetchone()
  data['allowed_series']=json.loads(allowed[0]) if allowed else None
  data['logical_raw_directory']=str(RAW);data['physical_raw_directory']=str(RAW.resolve())
  if c.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='archives'").fetchone():
   data["archive_states"]={r[0]:r[1] for r in c.execute("SELECT state,count(*) FROM archives GROUP BY state")}
   a=c.execute("SELECT count(*),COALESCE(SUM(a.source_bytes),0),COALESCE(SUM(a.archive_bytes),0) FROM archives a JOIN files f ON f.url=a.url WHERE a.state='verified' AND f.status='archived'").fetchone()
   data["seven_zip_storage"]=dict(files=a[0],original_bytes=a[1],archive_bytes=a[2],saved_bytes=a[1]-a[2])
   d=c.execute("SELECT count(*),COALESCE(SUM(bytes),0) FROM cleanup_events WHERE action='removed'").fetchone()
   data["failed_partial_cleanup"]=dict(files_removed=d[0],bytes_freed=d[1])
 write_json(BASE/"collection_status.json",data)
 return data
def export():
 with connect() as c:
  for table in ["series","files","archives","cleanup_events"]:
   if not c.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",(table,)).fetchone():continue
   rows=c.execute("SELECT * FROM "+table).fetchall()
   if not rows:continue
   path=BASE/(table+"_catalog.csv")
   with path.open("w",newline="",encoding="utf-8-sig") as f:
    w=csv.writer(f);w.writerow(rows[0].keys());w.writerows([tuple(r) for r in rows])
def main():
 global STORAGE,RAW,BASE,DB
 p=argparse.ArgumentParser(description=__doc__);p.add_argument("--status",action="store_true")
 p.add_argument("--max-bytes",type=int,default=None,help="Explicit total payload ceiling; otherwise retain the saved ceiling (initial default 1 TB)")
 p.add_argument("--series-file",type=Path,help="Resume only the GEO accessions in this file; saved for future runs")
 p.add_argument("--destination","--raw-dir",dest="raw_dir",type=Path,metavar="DIR",help="Download directory, e.g. /full/path/to/dir/; saved for later runs (--raw-dir is an alias)")
 p.add_argument("--catalog-dir",type=Path,help="Use a separate catalog/log directory for an independent reproduction")
 p.add_argument("--reproduce",action="store_true",help="Reproduce the bundled frozen collection with SHA256 verification")
 p.add_argument("--manifest",type=Path,help="Retrieve the exact URLs and original SHA256 identities from a frozen manifest")
 p.add_argument("--freeze-manifest",type=Path,help="Export currently completed objects; read-only catalog access, no downloads")
 p.add_argument("--plan",action="store_true",help="Validate and summarize --manifest without writing a catalog or downloading")
 p.add_argument("--verify-existing",choices=['size','sha256'],help="Check saved completions and requeue missing payloads before downloading")
 p.add_argument("--exclude-companions",action='store_true',help="Exclude clearly identified non-CpG companion files from pending requests")
 p.add_argument("--reserve-free-bytes",type=int,default=500_000_000_000)
 p.add_argument("--unknown-file-reservation",type=int,default=32_000_000_000)
 p.add_argument("--workers",type=int,default=4)
 p.add_argument("--retry-failed",action="store_true")
 p.add_argument("--refresh-discovery",action="store_true")
 p.add_argument("--clean-failed",action="store_true",help="Delete terminal-failure partials; preserve errors and resumable active downloads")
 p.add_argument("--archive-7z",action="store_true",help="Losslessly compact completed new payloads in one background worker")
 p.add_argument("--archive-threads",type=int,default=4)
 p.add_argument("--archive-level",type=int,default=3,choices=range(1,10))
 p.add_argument("--archive-min-bytes",type=int,default=10*1024**2)
 p.add_argument("--archive-min-saving",type=float,default=.05)
 p.add_argument("--archive-limit",type=int,help="Limit files attempted in this archiving run")
 p.add_argument("--maintenance-only",action="store_true",help="Clean/archive existing files without downloading")
 p.add_argument("--restore-archive",action="append",metavar="ORIGINAL_PATH",
                help="Restore a verified archived payload; may run alongside downloads")
 a=p.parse_args()
 if a.reproduce:
  if a.manifest is None:a.manifest=ROOT/"blood_menet/inputs/download_manifest_20261121.json.gz"
  if a.verify_existing is None:a.verify_existing="sha256"
 if a.catalog_dir is not None:
  BASE=Path(os.path.abspath(a.catalog_dir.expanduser()));DB=BASE/"collection.sqlite"
 if a.freeze_manifest:
  if not DB.exists():p.error("--freeze-manifest needs an existing download catalog")
  print(json.dumps(frozen.freeze(sys.modules[__name__],a.freeze_manifest),indent=2));return
 manifest=frozen.load(sys.modules[__name__],a.manifest) if a.manifest else None
 if a.plan:
  if manifest is None:p.error("--plan requires --manifest")
  preview=frozen.summary(manifest)
  if a.raw_dir is not None:preview["destination"]=str(Path(os.path.abspath(a.raw_dir.expanduser())))
  print(json.dumps(preview,indent=2));return
 if manifest is not None:
  if a.refresh_discovery or a.exclude_companions or a.series_file:
   p.error("--manifest is an exact snapshot; do not combine it with live discovery, series selection or companion exclusion")
  if a.max_bytes is None:a.max_bytes=max(2_000_000_000_000,manifest["total_payload_bytes"])
 if a.raw_dir is None and DB.exists():
  with connect() as c:
   saved=c.execute("SELECT value FROM settings WHERE name='raw_directory'").fetchone()
  if saved:a.raw_dir=Path(saved[0])
 if a.raw_dir is not None:RAW=Path(os.path.abspath(a.raw_dir.expanduser()))
 if a.workers<1 or a.archive_threads<1 or a.archive_min_bytes<0 or not 0<=a.archive_min_saving<1:
  p.error("Invalid worker, size or compression-saving settings")
 if a.archive_limit is not None and a.archive_limit<1:p.error("--archive-limit must be positive")
 if a.status:print(json.dumps(status(),indent=2));export();return
 BASE.mkdir(parents=True,exist_ok=True)
 if a.restore_archive:
  with connect() as c:migrate_storage(c)
  STORAGE=Storage(sys.modules[__name__],a)
  for path in a.restore_archive:STORAGE.restore(path)
  print(json.dumps(status(),indent=2));export();return
 if a.maintenance_only and not (a.clean_failed or a.archive_7z):
  p.error("--maintenance-only needs --clean-failed or --archive-7z")
 lock=(BASE/".collector.lock").open("w")
 try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 except BlockingIOError:raise SystemExit("Another methylome collector is running")
 lock.write(str(os.getpid()));lock.flush()
 def stop(signum,frame):
  print("Stop requested; retaining active download partials for resume",flush=True)
  STOP.set()
 signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
 initialize(a,reset_inflight=not a.maintenance_only)
 if manifest is not None:print("Frozen collection",json.dumps(frozen.install(sys.modules[__name__],a,manifest)),flush=True)
 if a.refresh_discovery and a.manifest_digest:p.error("Frozen catalog: use a separate --catalog-dir for live discovery")
 STORAGE=Storage(sys.modules[__name__],a)
 if a.verify_existing:reconcile_completed(a.verify_existing)
 if a.clean_failed:STORAGE.clean_failed(metadata=True)
 if a.maintenance_only:
  done=threading.Event();done.set()
  if a.archive_7z:STORAGE.worker(done)
  export();print(json.dumps(status(),indent=2));return
 if a.retry_failed:retry_missing(a)
 if a.exclude_companions:exclude_companion_files(a)
 existing={}
 for base in [ROOT/"raw_data/single_cell_methylomes",ROOT/"raw_data/methylome_atlases"]:
  for f in base.rglob("*"):
   if f.is_file() and f.name.lower().endswith(SUFFIXES):existing.setdefault(f.name,f.resolve())
 with connect() as c:
  pending=c.execute("SELECT count(*) FROM series WHERE status!='screened'").fetchone()[0]
  known=c.execute("SELECT count(*) FROM series").fetchone()[0]
  if a.allowed_series and not known and not a.manifest_digest:
   raise ValueError("A fresh series-only catalog has no file records; use the frozen --manifest for exact reproduction")
  discover_needed=bool(a.refresh_discovery or pending or not known) and not a.allowed_series and not a.manifest_digest
  c.execute("INSERT OR REPLACE INTO settings VALUES('discovery_complete',?)",("false" if discover_needed else "true",))
 discovery=threading.Thread(target=discover,args=(existing,a.refresh_discovery),daemon=True) if discover_needed else None
 if discovery:discovery.start()
 downloads_done=threading.Event()
 with concurrent.futures.ThreadPoolExecutor(max_workers=1) as storage_pool:
  archive_job=storage_pool.submit(STORAGE.worker,downloads_done) if a.archive_7z else None
  try:
   with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
    futures=[pool.submit(worker,a) for _ in range(a.workers)]
    while (discovery is not None and discovery.is_alive()) or not all(f.done() for f in futures):
     status()
     if archive_job is not None and archive_job.done() and archive_job.exception() is not None:
      STOP.set();raise archive_job.exception()
     time.sleep(2 if STOP.is_set() else 10)
    for f in futures:f.result()
  finally:
   downloads_done.set()
  if a.clean_failed:STORAGE.clean_failed(metadata=True)
  if archive_job is not None:
   while not archive_job.done():
    status();time.sleep(2 if STOP.is_set() else 10)
   archive_job.result()
 export();print(json.dumps(status(),indent=2))
 if a.manifest_digest:
  result=frozen.result(sys.modules[__name__],a.manifest_digest);print("Reproduction",json.dumps(result),flush=True)
  if result["status"]!="complete":raise SystemExit(2)
if __name__=="__main__":main()
