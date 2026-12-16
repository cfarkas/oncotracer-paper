"""Frozen-download reproduction: exact inputs, fresh catalogs, drift and reuse."""
import gzip
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

spec=importlib.util.spec_from_file_location("manifest_collection",Path(__file__).resolve().parents[1]/"scripts/gather_blood_methylomes.py")
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
f=m.frozen
from blood_collection_storage import Storage


class ManifestTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.root=Path(self.tmp.name)
        self.paths=patch.multiple(m,ROOT=self.root,BASE=self.root/"catalog",RAW=self.root/"raw",DB=self.root/"catalog/collection.sqlite",STORAGE=None)
        self.paths.start();m.STOP.clear()
        self.args=SimpleNamespace(max_bytes=2_000_000,reserve_free_bytes=0,unknown_file_reservation=1000,
            workers=1,archive_7z=False,archive_threads=1,archive_level=1,archive_min_bytes=0,
            archive_min_saving=.05,restore_archive=None)
        m.initialize(self.args)
        self.url="https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM1nnn/GSM1000/suppl/GSM1000.txt"
        with m.connect() as db:db.execute("INSERT INTO series VALUES(?,?,?,?,?,?,?)",("GSE1","test",1,0,"screened","",""))
        m.add_file("GSE1","GSM1000",{"title":["counts"],"characteristics_ch1":["cell type: monocyte"]},"Bisulfite-Seq",0,self.url,{})
        with m.connect() as db:self.row=dict(db.execute("SELECT * FROM files WHERE url=?",(self.url,)).fetchone())
        self.path=Path(self.row["destination"]);self.path.parent.mkdir(parents=True)
        self.data=b"chr1\t1234\t1\t2\n"*10000;self.path.write_bytes(self.data)
        m.finish(self.url,status="downloaded",bytes=len(self.data),reserved_bytes=len(self.data),sha256=m.sha(self.path))
        self.manifest=self.root/"snapshot.json.gz"
        f.freeze(m,self.manifest);self.doc=f.load(m,self.manifest)

    def tearDown(self):
        m.STOP.clear();self.paths.stop();self.tmp.cleanup()

    def fresh_catalog(self):
        m.BASE=self.root/"fresh_catalog";m.DB=m.BASE/"collection.sqlite";m.initialize(self.args)

    def response(self,data):
        r=io.BytesIO(data);r.status=200;r.headers={};return r

    def test_fresh_catalog_retrieves_only_frozen_objects_without_search(self):
        self.path.unlink();self.fresh_catalog()
        with patch.object(m,"discover_series",side_effect=AssertionError("live search must not run")):
            f.install(m,self.args,self.doc)
            row=m.claim(self.args)
            with patch.object(m,"remote_info",return_value=(len(self.data),None,None)),patch.object(m,"request",return_value=self.response(self.data)):
                m.download_one(row,self.args)
        self.assertEqual(self.path.read_bytes(),self.data)
        self.assertEqual(f.result(m,self.args.manifest_digest)["status"],"complete")

    def test_changed_remote_content_is_not_accepted(self):
        self.path.unlink();self.fresh_catalog();f.install(m,self.args,self.doc)
        row=m.claim(self.args);changed=b"x"*len(self.data)
        with patch.object(m,"remote_info",return_value=(len(changed),None,None)),patch.object(m,"request",return_value=self.response(changed)):
            m.download_one(row,self.args)
        self.assertFalse(self.path.exists())
        with m.connect() as db:r=db.execute("SELECT status,error FROM files").fetchone()
        self.assertEqual(r["status"],"download_failed");self.assertIn("frozen",r["error"])
        self.assertEqual(f.result(m,self.args.manifest_digest)["status"],"incomplete")

    def test_existing_payload_is_hashed_and_reused_without_network(self):
        self.fresh_catalog();f.install(m,self.args,self.doc);row=m.claim(self.args)
        with patch.object(m,"remote_info",side_effect=AssertionError("No download needed")):
            m.download_one(row,self.args)
        with m.connect() as db:self.assertEqual(db.execute("SELECT status FROM files").fetchone()[0],"reused_existing")

    def test_extra_url_in_same_series_is_outside_frozen_scope(self):
        f.install(m,self.args,self.doc)
        m.add_file("GSE1","GSM1001",{"title":["new"]},"Bisulfite-Seq",-999,
                   self.url.replace("GSM1000.txt","GSM1001.txt"),{})
        self.assertIsNone(m.claim(self.args))

    def test_remote_size_drift_fails_before_payload_download(self):
        self.path.unlink();self.fresh_catalog();f.install(m,self.args,self.doc)
        with patch.object(m,"remote_info",return_value=(len(self.data)+1,None,None)),patch.object(m,"request") as request:
            m.download_one(m.claim(self.args),self.args)
        request.assert_not_called()
        self.assertEqual(f.result(m,self.args.manifest_digest)["unresolved_files"],1)

    @unittest.skipUnless(shutil.which("7z") or shutil.which("7zz"),"7-Zip unavailable")
    def test_existing_verified_archive_is_reused_in_new_catalog(self):
        with m.connect() as db:row=dict(db.execute("SELECT * FROM files").fetchone())
        storage=Storage(m,self.args);self.assertTrue(storage.archive_one(row))
        self.fresh_catalog();f.install(m,self.args,self.doc)
        self.assertIsNone(m.claim(self.args))
        self.assertEqual(f.result(m,self.args.manifest_digest)["status"],"complete")
        self.assertFalse(self.path.exists())

    def test_unsafe_destination_in_manifest_is_rejected(self):
        doc=dict(self.doc);doc["files"]=[dict(self.doc["files"][0],filename="../outside")]
        with gzip.open(self.manifest,"wt") as out:json.dump(doc,out)
        with self.assertRaises(ValueError):f.load(m,self.manifest)


    def test_cli_reproduction_builds_fresh_catalog_and_finishes_without_search(self):
        catalog=self.root/"cli_catalog"
        destination=self.root/"destination with spaces"
        copied=destination/"GSE1"/self.path.name
        copied.parent.mkdir(parents=True);shutil.copy2(self.path,copied)
        command=[sys.executable,m.__file__,"--manifest",str(self.manifest),
                 "--catalog-dir",str(catalog),"--destination",str(destination)+"/",
                 "--verify-existing","size","--reserve-free-bytes","0","--workers","1"]
        result=subprocess.run(command,capture_output=True,text=True,timeout=45)
        self.assertEqual(result.returncode,0,result.stderr+result.stdout)
        report=json.loads((catalog/"reproduction_status.json").read_text())
        self.assertEqual(report["status"],"complete")
        self.assertEqual(report["files_by_status"],{"reused_existing":1})
        self.assertFalse((catalog/"metadata/esearch.json").exists())
        self.assertEqual(copied.read_bytes(),self.data)
        resumed=subprocess.run([sys.executable,m.__file__,"--catalog-dir",str(catalog),"--status"],
                               capture_output=True,text=True,timeout=15)
        self.assertEqual(resumed.returncode,0,resumed.stderr)
        self.assertEqual(json.loads(resumed.stdout)["physical_raw_directory"],str(destination.resolve()))


if __name__=="__main__":
    unittest.main()
