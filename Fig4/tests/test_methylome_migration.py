"""Migration integrity and interruption recovery for large reference collections."""
import hashlib
import concurrent.futures
import json
import io
import sqlite3
from types import SimpleNamespace
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("migration", Path(__file__).resolve().parents[1] / "scripts/migrate_methylome_storage.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class MigrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.src = self.root / "source" / "dataset.bin"
        self.dst = self.root / "destination" / "dataset.bin"
        self.src.parent.mkdir()
        self.data = b"methylation counts\n" * 4096
        self.src.write_bytes(self.data)
        self.entry = dict(source=str(self.src), target=str(self.dst), bytes=len(self.data),
                          sha256=hashlib.sha256(self.data).hexdigest())
        self.db = m.connect_ledger(self.root / "ledger.sqlite")
        m.STOP = False

    def tearDown(self):
        self.db.close()
        self.tmp.cleanup()

    def test_verified_move_frees_source_and_preserves_logical_path(self):
        m.transfer_file(self.entry, self.db)
        self.assertTrue(self.src.is_symlink())
        self.assertEqual(self.src.read_bytes(), self.data)
        self.assertEqual(self.dst.read_bytes(), self.data)
        self.assertEqual(self.db.execute("select state from transfers").fetchone()[0], "linked")
        m.collapse_root(self.src.parent, self.dst.parent)
        self.assertTrue(self.src.parent.is_symlink())
        self.assertFalse(self.src.is_symlink())
        self.assertEqual(self.src.read_bytes(), self.data)
        self.assertFalse(self.src.parent.with_name("source.migrated-links").exists())
        m.transfer_file(self.entry, self.db)

    def test_wrong_catalog_checksum_preserves_source(self):
        self.entry["sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            m.transfer_file(self.entry, self.db)
        self.assertFalse(self.src.is_symlink())
        self.assertEqual(self.src.read_bytes(), self.data)
        self.assertFalse(self.dst.exists())

    def test_interruption_after_verification_recovers_without_redownload(self):
        with patch.object(m, "replace_with_link", side_effect=InterruptedError("stop")):
            with self.assertRaises(InterruptedError):
                m.transfer_file(self.entry, self.db)
        self.assertEqual(self.db.execute("select state from transfers").fetchone()[0], "verified")
        self.assertFalse(self.src.is_symlink())
        m.transfer_file(self.entry, self.db)
        self.assertTrue(self.src.is_symlink())
        self.assertEqual(self.dst.read_bytes(), self.data)

    def test_conflicting_destination_preserves_both_files(self):
        self.dst.parent.mkdir()
        self.dst.write_bytes(b"other data")
        with self.assertRaises(ValueError):
            m.transfer_file(self.entry, self.db)
        self.assertFalse(self.src.is_symlink())
        self.assertEqual(self.src.read_bytes(), self.data)
        self.assertEqual(self.dst.read_bytes(), b"other data")

    def test_bad_destination_copy_preserves_source(self):
        with patch.object(m, "digest", return_value="0" * 64):
            with self.assertRaises(ValueError):
                m.transfer_file(self.entry, self.db)
        self.assertFalse(self.src.is_symlink())
        self.assertEqual(self.src.read_bytes(), self.data)

    def test_collapse_refuses_unmoved_files(self):
        self.dst.parent.mkdir()
        with self.assertRaises(ValueError):
            m.collapse_root(self.src.parent, self.dst.parent)
        self.assertTrue(self.src.is_file())
        self.assertFalse(self.src.parent.is_symlink())


    def test_two_copy_workers_keep_distinct_files_and_ledger_consistent(self):
        entries=[]
        for i in range(4):
            src=self.src.parent/f"part{i}.bin";data=(str(i)*4096).encode();src.write_bytes(data)
            entries.append(dict(source=str(src),target=str(self.dst.parent/src.name),
                                bytes=len(data),sha256=hashlib.sha256(data).hexdigest()))
        def run(entry):
            db=m.connect_ledger(self.root/"ledger.sqlite")
            try:return m.transfer_file(entry,db)
            finally:db.close()
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            self.assertEqual(sum(pool.map(run,entries)),4*4096)
        self.assertEqual(self.db.execute("select count(*) from transfers where state='linked'").fetchone()[0],4)
        for entry in entries:
            self.assertTrue(Path(entry["source"]).is_symlink())
            self.assertEqual(m.digest(Path(entry["target"])),entry["sha256"])

    def test_downloader_relocation_keeps_completed_catalog_paths(self):
        paper=self.root/"paper";base=paper/"Fig4/blood_menet";base.mkdir(parents=True)
        (base/"logs").mkdir();old=paper/"Fig4/raw_data/blood_methylomes_1TB"
        with sqlite3.connect(base/"collection.sqlite") as db:
            db.execute("create table files(url text,destination text,accession text,status text)")
            db.execute("create table settings(name text primary key,value text)")
            db.executemany("insert into files values(?,?,?,?)",[
                ("done",str(old/"GSE1/complete.gz"),"GSE1","downloaded"),
                ("pending",str(old/"GSE1/missing.gz"),"GSE1","budget_deferred")])
        args=SimpleNamespace(max_bytes=2000,reserve_free_bytes=100)
        with patch.multiple(m,PAPER=paper,BASE=base),patch.object(m.subprocess,"Popen") as spawn:
            spawn.return_value.pid=12345
            launch=m.start_collector(self.root/"disk4",base,args,[])
        self.assertEqual(launch["pid"],12345)
        with sqlite3.connect(base/"collection.sqlite") as db:
            paths=dict(db.execute("select url,destination from files"))
        self.assertEqual(paths["done"],str(old/"GSE1/complete.gz"))
        self.assertEqual(paths["pending"],str(self.root/"disk4/Fig4/raw_data/blood_methylomes_1TB/GSE1/missing.gz"))
        self.assertIn("--raw-dir",launch["command"])


    def test_completed_move_can_resume_after_original_was_archived(self):
        m.transfer_file(self.entry,self.db)
        m.collapse_root(self.src.parent,self.dst.parent)
        self.dst.unlink()
        self.dst.with_suffix(".7z").write_bytes(b"archive represented by the storage catalog")
        paper=self.root/"paper";base=paper/"Fig4/blood_menet"
        audit=base/"provenance/storage_migration_20261120";audit.mkdir(parents=True)
        plan=dict(destination=str(self.dst.parent),roots=[dict(source=str(self.src.parent),target=str(self.dst.parent))],
                  files=[self.entry],original_links=[],payload_bytes=len(self.data),source_allocated_bytes=len(self.data))
        (audit/"plan.json").write_text(json.dumps(plan))
        with sqlite3.connect(audit/"transfers.sqlite") as target:self.db.backup(target)
        with patch.multiple(m,PAPER=paper,BASE=base),patch.object(m.sys,"argv",["move","--destination",str(self.dst.parent)]),patch.object(m,"transfer_file") as copy,patch.object(m.sys,"stdout",io.StringIO()):
            m.main()
        copy.assert_not_called()
        state=json.loads((base/"storage_migration_status.json").read_text())
        self.assertEqual(state["state"],"migration_complete")
        self.assertTrue(self.src.parent.is_symlink())


if __name__ == "__main__":
    unittest.main()
