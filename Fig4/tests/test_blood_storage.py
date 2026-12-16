"""Lossless storage, recovery, and deletion boundaries for public methylomes."""
import gzip
import hashlib
import importlib.util
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

spec=importlib.util.spec_from_file_location("storage_collection",Path(__file__).resolve().parents[1]/"scripts/gather_blood_methylomes.py")
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
from blood_collection_storage import Storage

class StorageTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        root=Path(self.tmp.name)/"figure"
        self.paths=patch.multiple(m,ROOT=root,BASE=root/"blood",RAW=root/"raw_data/new",DB=root/"blood/collection.sqlite",STORAGE=None)
        self.paths.start()
        m.STOP.clear()
        self.args=SimpleNamespace(max_bytes=20_000_000,reserve_free_bytes=0,unknown_file_reservation=1000,
             workers=1,archive_7z=False,archive_threads=2,archive_level=1,archive_min_bytes=0,
             archive_min_saving=.05,restore_archive=None)
        m.initialize(self.args)
        self.storage=Storage(m,self.args)

    def tearDown(self):
        m.STOP.clear()
        self.paths.stop()
        self.tmp.cleanup()

    def payload(self,name="GSM1 text [literal].txt",data=None,status="downloaded"):
        data=(b"chr1\t1234\t1\t2\n"*50000) if data is None else data
        url="https://ftp.ncbi.nlm.nih.gov/geo/test/"+name
        m.add_file("GSE1","GSM1",{"title":["test"]},"DNA methylation",0,url,{})
        with m.connect() as db:
            row=dict(db.execute("SELECT * FROM files WHERE url=?",(url,)).fetchone())
        path=Path(row["destination"]);path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)
        m.finish(url,status=status,bytes=len(data),reserved_bytes=len(data),sha256=m.sha(path),completed_at=m.now())
        with m.connect() as db:row=dict(db.execute("SELECT * FROM files WHERE url=?",(url,)).fetchone())
        return row,path,data

    def test_cleanup_only_failed_partials(self):
        failed,original,data=self.payload(status="download_failed")
        Path(str(original)+".part").write_bytes(b"broken")
        active,active_path,_=self.payload("GSM2.txt",status="downloading")
        active_part=Path(str(active_path)+".part");active_part.write_bytes(b"resume me")
        result=self.storage.clean_failed()
        self.assertEqual(result,dict(removed_files=1,freed_bytes=6))
        self.assertEqual(original.read_bytes(),data)
        self.assertTrue(active_part.exists())
        with m.connect() as db:
            r=db.execute("SELECT status,reserved_bytes FROM files WHERE url=?",(failed["url"],)).fetchone()
            self.assertEqual(tuple(r),("download_failed",0))
            self.assertEqual(db.execute("SELECT count(*) FROM cleanup_events WHERE action='removed'").fetchone()[0],1)

    def test_obsolete_metadata_partial_removed_after_completed_retrieval(self):
        with m.connect() as db:
            db.execute("INSERT INTO series VALUES(?,?,?,?,?,?,?)",("GSE1","test",1,0,"screened","",""))
        path=m.BASE/"metadata/GSE1_family.soft.gz"
        path.write_bytes(gzip.compress(b"^SERIES = GSE1"))
        part=path.with_suffix(".part");part.write_bytes(b"old interrupted response")
        self.storage.clean_failed(metadata=True)
        self.assertTrue(path.exists());self.assertFalse(part.exists())

    def test_cleanup_refuses_symlink(self):
        row,path,_=self.payload(status="download_failed")
        outside=Path(self.tmp.name)/"keep";outside.write_bytes(b"keep")
        part=Path(str(path)+".part");part.symlink_to(outside)
        result=self.storage.clean_failed()
        self.assertEqual(result["freed_bytes"],0)
        self.assertEqual(outside.read_bytes(),b"keep")
        self.assertTrue(part.is_symlink())

    def test_interrupted_existing_reference_returns_to_hashing(self):
        row,path,_=self.payload()
        old=m.ROOT/"raw_data/single_cell_methylomes/GSM1.txt"
        old.parent.mkdir(parents=True);old.write_bytes(b"original reference")
        m.finish(row["url"],status="downloading",destination=str(old))
        m.initialize(self.args)
        with m.connect() as db:self.assertEqual(db.execute("SELECT status FROM files WHERE url=?",(row["url"],)).fetchone()[0],"existing_pending")

    def test_existing_reference_and_packed_files_not_archived(self):
        row,path,_=self.payload("GSM1.txt.gz")
        self.assertIsNone(self.storage.next_archive())
        outside=m.ROOT/"raw_data/single_cell_methylomes/GSM2.txt"
        outside.parent.mkdir(parents=True);outside.write_bytes(b"keep")
        row2,path2,_=self.payload("GSM2.txt")
        m.finish(row2["url"],destination=str(outside))
        self.assertIsNone(self.storage.next_archive())

    @unittest.skipUnless(shutil.which("7z") or shutil.which("7zz"),"7-Zip unavailable")
    def test_roundtrip_restore_and_budget(self):
        row,path,data=self.payload()
        self.assertTrue(self.storage.archive_one(row))
        self.assertFalse(path.exists())
        with m.connect() as db:
            r=db.execute("SELECT status,reserved_bytes FROM files WHERE url=?",(row["url"],)).fetchone()
            self.assertEqual(tuple(r),("archived",len(data)))
        status=m.status()
        self.assertEqual(status["new_payload_bytes_completed"],len(data))
        self.assertEqual(status["seven_zip_storage"]["files"],1)
        self.storage.restore(path)
        self.assertEqual(path.read_bytes(),data)
        self.assertTrue(Path(str(path)+".7z").exists())
        self.assertIsNone(self.storage.next_archive())

    @unittest.skipUnless(shutil.which("7z") or shutil.which("7zz"),"7-Zip unavailable")
    def test_bad_roundtrip_keeps_original(self):
        row,path,data=self.payload()
        with patch.object(self.storage,"_stream_member",return_value=(len(data),"0"*64)):
            self.assertFalse(self.storage.archive_one(row))
        self.assertEqual(path.read_bytes(),data)
        self.assertFalse(Path(str(path)+".7z").exists())

    @unittest.skipUnless(shutil.which("7z") or shutil.which("7zz"),"7-Zip unavailable")
    def test_no_space_gain_keeps_original(self):
        row,path,data=self.payload(data=os.urandom(32768))
        self.assertFalse(self.storage.archive_one(row))
        self.assertEqual(path.read_bytes(),data)
        with m.connect() as db:self.assertEqual(db.execute("SELECT state FROM archives WHERE url=?",(row["url"],)).fetchone()[0],"skipped_not_smaller")

    @unittest.skipUnless(shutil.which("7z") or shutil.which("7zz"),"7-Zip unavailable")
    def test_recovery_commits_verified_archive_and_corruption_blocks_restore(self):
        row,path,data=self.payload()
        self.assertTrue(self.storage.archive_one(row))
        path.write_bytes(data)
        m.finish(row["url"],status="downloaded")
        self.storage.recover()
        self.assertFalse(path.exists())
        archive=Path(str(path)+".7z")
        with archive.open("ab") as f:f.write(b"corruption")
        with self.assertRaises(ValueError):self.storage.restore(path)
        self.assertFalse(path.exists())


    @unittest.skipUnless(shutil.which("7z") or shutil.which("7zz"),"7-Zip unavailable")
    def test_archive_check_and_restore_after_root_relocation(self):
        row,path,data=self.payload()
        self.assertTrue(self.storage.archive_one(row))
        relocated=Path(self.tmp.name)/"disk4";shutil.move(str(m.RAW),relocated)
        m.RAW.symlink_to(relocated,target_is_directory=True)
        result=m.reconcile_completed("sha256")
        self.assertEqual(result["present"],1)
        self.storage.restore(path)
        self.assertEqual(path.read_bytes(),data)
        self.assertEqual((relocated/path.relative_to(m.RAW)).read_bytes(),data)


    def test_temporary_file_links_are_not_compressed_during_migration(self):
        row,path,data=self.payload()
        destination=m.RAW/"physical"/path.name;destination.parent.mkdir()
        path.rename(destination);path.symlink_to(destination)
        self.assertIsNone(self.storage.next_archive())
        self.assertEqual(destination.read_bytes(),data)

if __name__=="__main__":unittest.main()
