"""Collector safeguards: metadata parsing, assay scope, budget and resume."""
import gzip,importlib.util,io,sqlite3,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
spec=importlib.util.spec_from_file_location("blood_collection",Path(__file__).resolve().parents[1]/"scripts/gather_blood_methylomes.py")
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class CollectorTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();base=Path(self.tmp.name)
  self.paths=patch.multiple(m,BASE=base/"meta",RAW=base/"raw",DB=base/"meta/collection.sqlite")
  self.paths.start();self.args=SimpleNamespace(max_bytes=100,reserve_free_bytes=0,unknown_file_reservation=32,workers=1)
  m.initialize(self.args)
 def tearDown(self):self.paths.stop();self.tmp.cleanup()
 def add(self,url="https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM1nnn/GSM1000/suppl/GSM1000.txt"):
  m.add_file("GSE1","GSM1000",{"title":["test"]},"DNA methylation",0,url,{})
  with m.connect() as c:return dict(c.execute("SELECT * FROM files WHERE url=?",(url,)).fetchone())
 def response(self,payload,status,start=0,total=None):
  r=io.BytesIO(payload);r.status=status;r.headers={"Content-Range":f"bytes {start}-{start+len(payload)-1}/{total or len(payload)}"};return r
 def test_soft_empty_metadata_and_values_containing_equals(self):
  p=m.BASE/"test.soft.gz"
  with gzip.open(p,"wt") as f:f.write("^SERIES = GSE1\n!Series_title = \n^SAMPLE = GSM1\n!Sample_description = a = b\n")
  s,x=m.parse_soft(p)
  self.assertEqual(s["title"],[""]);self.assertEqual(x[0]["description"],["a = b"])
 def test_urls_restrict_host_and_exclude_raw_reads(self):
  self.assertIsNone(m.normalize_url("https://example.com/geo/GSM1.bed.gz"))
  self.assertIsNone(m.normalize_url("https://ftp.ncbi.nlm.nih.gov/geo/GSM1.fastq.gz"))
  self.assertEqual(m.normalize_url("ftp://ftp.ncbi.nlm.nih.gov/geo/GSM1.bed.gz"),"https://ftp.ncbi.nlm.nih.gov/geo/GSM1.bed.gz")
 def test_partial_own_reservation_is_not_charged_twice(self):
  r=self.add();dest=Path(r["destination"]);dest.parent.mkdir(parents=True)
  payload=b"0123456789"*6;dest.with_suffix(".txt.part").write_bytes(payload[:20])
  m.finish(r["url"],reserved_bytes=60);r["reserved_bytes"]=60
  with patch.object(m,"remote_info",return_value=(60,None,None)),patch.object(m,"request",return_value=self.response(payload[20:],206,start=20,total=60)):
   m.download_one(r,self.args)
  self.assertEqual(dest.read_bytes(),payload)
  with m.connect() as c:
   row=c.execute("SELECT * FROM files WHERE url=?",(r["url"],)).fetchone()
   self.assertEqual(row["status"],"downloaded");self.assertEqual(row["reserved_bytes"],60)
 def test_server_ignoring_range_restarts_cleanly(self):
  r=self.add();dest=Path(r["destination"]);dest.parent.mkdir(parents=True)
  dest.with_suffix(".txt.part").write_bytes(b"stale partial")
  payload=b"valid data"*5
  with patch.object(m,"remote_info",return_value=(50,None,None)),patch.object(m,"request",return_value=self.response(payload,200)):
   m.download_one(r,self.args)
  self.assertEqual(dest.read_bytes(),payload)
 def test_failed_download_releases_unused_reservation(self):
  r=self.add();dest=Path(r["destination"]);dest.parent.mkdir(parents=True)
  dest.with_suffix(".txt.part").write_bytes(b"partial"*2)
  with patch.object(m,"remote_info",return_value=(60,None,None)),patch.object(m,"request",side_effect=ValueError("rejected payload")):
   m.download_one(r,self.args)
  with m.connect() as c:row=c.execute("SELECT status,reserved_bytes FROM files WHERE url=?",(r["url"],)).fetchone()
  self.assertEqual(row["status"],"download_failed");self.assertEqual(row["reserved_bytes"],14)
 def test_bounded_ranges_assemble_and_check_revision(self):
  payload=b"0123456789"*5;part=m.RAW/"range.part"
  def request(url,headers,timeout):
   first,last=map(int,headers["Range"].split("=")[1].split("-"))
   r=self.response(payload[first:last+1],206,start=first,total=len(payload))
   r.headers["ETag"]="stable";r.headers["Last-Modified"]="today";return r
  with patch.object(m,"RANGE_BYTES",16),patch.object(m,"request",side_effect=request):
   self.assertEqual(m.range_download("https://ftp.ncbi.nlm.nih.gov/geo/test",part,50,"stable","today"),50)
  self.assertEqual(part.read_bytes(),payload)
 def test_truncated_range_does_not_append(self):
  part=m.RAW/"range.part";r=self.response(b"too short",206,total=50)
  r.headers["Content-Range"]="bytes 0-15/50"
  with patch.object(m,"RANGE_BYTES",16),patch.object(m,"request",return_value=r):
   with self.assertRaises(OSError):m.range_download("https://ftp.ncbi.nlm.nih.gov/geo/test",part,50,None,None)
  self.assertFalse(part.exists())
 def test_other_files_reserve_budget(self):
  r=self.add();other=self.add("https://ftp.ncbi.nlm.nih.gov/geo/GSM2.txt")
  m.finish(other["url"],reserved_bytes=80,status="downloaded")
  with patch.object(m,"remote_info",return_value=(30,None,None)),patch.object(m,"request") as req:m.download_one(r,self.args)
  req.assert_not_called()
  with m.connect() as c:self.assertEqual(c.execute("SELECT status FROM files WHERE url=?",(r["url"],)).fetchone()[0],"budget_deferred")
 def test_array_assay_without_methylation_word_and_rna_exclusion(self):
  p=m.BASE/"metadata/GSE1_family.soft.gz"
  with gzip.open(p,"wt") as f:f.write(
   "^SERIES = GSE1\n!Series_type = Methylation profiling by array\n"
   "^SAMPLE = GSM1\n!Sample_title = marrow\n!Sample_organism_ch1 = Homo sapiens\n!Sample_molecule_ch1 = genomic DNA\n"
   "!Sample_data_processing = minfi beta values\n!Sample_supplementary_file = https://ftp.ncbi.nlm.nih.gov/geo/GSM1.txt.gz\n"
   "^SAMPLE = GSM2\n!Sample_title = PBMC methylation-related expression\n!Sample_organism_ch1 = Homo sapiens\n!Sample_molecule_ch1 = total RNA\n"
   "!Sample_supplementary_file = https://ftp.ncbi.nlm.nih.gov/geo/GSM2.txt.gz\n")
  with m.connect() as c:c.execute("INSERT INTO series VALUES(?,?,?,?,?,?,?)",("GSE1","test",2,0,"pending","",""))
  m.scan_one(dict(accession="GSE1",priority=0),{})
  with m.connect() as c:rows=c.execute("SELECT sample FROM files").fetchall()
  self.assertEqual([r[0] for r in rows],["GSM1"])

 def test_scoped_retry_and_claim_skip_other_series(self):
  a=self.add();b=self.add("https://ftp.ncbi.nlm.nih.gov/geo/GSM2.txt")
  with m.connect() as c:
   c.execute("UPDATE files SET status='budget_deferred'")
   c.execute("UPDATE files SET accession='GSE2' WHERE url=?",(b["url"],))
  self.args.allowed_series=["GSE1"];m.retry_missing(self.args)
  self.assertEqual(m.claim(self.args)["url"],a["url"])
  self.assertIsNone(m.claim(self.args))
  with m.connect() as c:self.assertEqual(c.execute("SELECT status FROM files WHERE url=?",(b["url"],)).fetchone()[0],"budget_deferred")
 def test_completed_files_are_verified_and_missing_ones_requeued(self):
  a=self.add();b=self.add("https://ftp.ncbi.nlm.nih.gov/geo/GSM2.txt")
  p=Path(a["destination"]);p.parent.mkdir(parents=True);p.write_bytes(b"saved data")
  m.finish(a["url"],status="downloaded",bytes=10,sha256=m.sha(p),reserved_bytes=10)
  m.finish(b["url"],status="downloaded",bytes=20,sha256="0"*64,reserved_bytes=20)
  result=m.reconcile_completed("sha256")
  self.assertEqual(result["present"],1);self.assertEqual(result["requeued_missing"],1)
  self.assertEqual(m.claim(self.args)["url"],b["url"])
 def test_changed_completed_file_is_not_silently_redownloaded(self):
  a=self.add();p=Path(a["destination"]);p.parent.mkdir(parents=True);p.write_bytes(b"changed")
  m.finish(a["url"],status="downloaded",bytes=10,sha256="0"*64,reserved_bytes=10)
  with self.assertRaises(ValueError):m.reconcile_completed("sha256")
  self.assertEqual(p.read_bytes(),b"changed")
 def test_explicit_budget_increase_persists_for_plain_resume(self):
  self.args.max_bytes=200;m.initialize(self.args)
  self.args.max_bytes=None;m.initialize(self.args)
  self.assertEqual(self.args.max_bytes,200)
 def test_companion_filter_retains_existing_downloads(self):
  a=self.add("https://ftp.ncbi.nlm.nih.gov/geo/GSM1.contact.tar.gz")
  b=self.add("https://ftp.ncbi.nlm.nih.gov/geo/GSM2.pairs.gz")
  m.finish(b["url"],status="downloaded")
  self.assertEqual(m.exclude_companion_files(self.args),1)
  with m.connect() as c:
   self.assertEqual(c.execute("SELECT status FROM files WHERE url=?",(a["url"],)).fetchone()[0],"excluded_companion")
   self.assertEqual(c.execute("SELECT status FROM files WHERE url=?",(b["url"],)).fetchone()[0],"downloaded")

if __name__=="__main__":unittest.main()
