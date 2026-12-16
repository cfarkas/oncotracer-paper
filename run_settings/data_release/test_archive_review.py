"""Exercise archive rules with synthetic library labels and tiny in-memory records."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import archive_review as review
from inventory import save, table


class ArchiveReview(unittest.TestCase):
    def setUp(self):
        sandbox = TemporaryDirectory()
        self.addCleanup(sandbox.cleanup)
        self.path = Path(sandbox.name)
        change = patch.multiple(review, OUT=self.path, F1=self.path)
        change.start()
        self.addCleanup(change.stop)
        self.libraries = {}
        self.records = {}
        for i in range(64):
            name = "library" + str(i)
            specimen = "group" + str(i - 27 if 27 <= i < 34 else i)
            self.libraries[name] = dict(library=name, specimen=specimen, platform="ONT" if i < 27 else "Illumina")
            for acq in range(2 if i < 8 else 1):
                for kind in (["fastq_pass", "pod5_pass", "bam_pass"] if i < 27 else ["R1", "R2"]):
                    key = f"{name}_{acq}_{kind}"
                    self.records[key] = dict(self.libraries[name], kind=kind, acquisition=acq, name=key, bytes=5)
        save(self.path / "key.tsv", [dict(x, library_id=k) for k,x in self.libraries.items()])
        save(self.path / "library_review.tsv", list(self.libraries.values()))
        linked = {}
        for k, x in self.libraries.items():
            linked.setdefault(x["specimen"], []).append(k)
        save(self.path / "selected_cna_summary.tsv", [
            dict(library_id=g[0], selected_library_id=g[-1], represented_libraries=";".join(g))
            for g in linked.values()])
        save(self.path / "figure_row_metadata.tsv", [
            dict(selected_library_id=g[-1], specimen_type="cfDNA" if g[-1]=="library63" else "tissue")
            for g in linked.values()])

    def test_cell_free_and_duplicate_formats_are_excluded(self):
        keep, all_libraries = review.cohort()
        self.assertEqual(len(all_libraries), 64)
        self.assertNotIn("library63", keep)
        seq, signal = review.drafts(keep, self.records, {})
        self.assertEqual((len(seq), len(signal)), (107, 35))
        self.assertTrue(all(r["library"] != "library63" and r["kind"] != "bam_pass"
                            and r["release"] == "hold" for r in seq + signal))
        self.assertEqual(len(table(self.path / "scope_review.tsv")), 64)

    def test_reject_missing_mate(self):
        del self.records["library55_0_R2"]
        with self.assertRaisesRegex(ValueError, "read layout"):
            review.drafts(review.cohort()[0], self.records, {})

    def test_reject_unmatched_second_acquisition(self):
        del self.records["library2_1_pod5_pass"]
        with self.assertRaisesRegex(ValueError, "Unmatched raw signal"):
            review.drafts(review.cohort()[0], self.records, {})

    def test_reject_wrong_source_checksum(self):
        row = dict(name="test", bytes="50", mtime_ns="123", md5="0"*32, sha256="0"*64)
        save(self.path / "original_checksums.tsv", [row])
        with self.assertRaisesRegex(ValueError, "Digest mismatch"):
            review.receipts({"test": dict(row, prior_sha256="1"*64)})


if __name__ == "__main__":
    unittest.main()
