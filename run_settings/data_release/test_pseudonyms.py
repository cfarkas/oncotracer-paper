"""Test header replacement and local archive verification using synthetic data."""
import gzip
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pseudonyms
import ega_check
from inventory import save


class HeaderTests(unittest.TestCase):
    sample = "P" + "1a" * 12
    group = "G" + "b2" * 12
    source = (b"@first sample_id=original protocol_group_id=original other=value\nACGT\n+first\nIIII\n"
              b"@second extra\nTGCA\n+\n@@++\n")

    def test_every_record_and_annotation(self):
        out = io.BytesIO()
        expected = pseudonyms.recode(io.BytesIO(self.source), out, self.sample, self.group)
        for token in (b"first", b"second", b"original", b"other", b"extra"):
            self.assertNotIn(token,out.getvalue())
        self.assertEqual(expected["reads"], 2)
        self.assertEqual(expected["bases"], 8)
        self.assertEqual(expected["payload_sha256"], hashlib.sha256(b"ACGT\nIIII\nTGCA\n@@++\n").hexdigest())
        out.seek(0)
        self.assertEqual(pseudonyms.recode(out,None,self.sample,self.group,verify=True),expected)

    def test_reject_truncation_and_extra_metadata(self):
        for raw in (self.source[:-2], b"", b"@id\nAA\n+\n!\n"):
            with self.assertRaises(ValueError):
                pseudonyms.recode(io.BytesIO(raw),io.BytesIO(),self.sample,self.group)
        with self.assertRaises(ValueError):
            pseudonyms.recode(io.BytesIO(self.source),None,self.sample,self.group,verify=True)

    def test_no_file_name_or_timestamp(self):
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/"private.fastq.gz"
            path.write_bytes(gzip.compress(self.source))
            before=path.read_bytes()
            record=pseudonyms.make_copy(path,pseudonyms.digest(path),self.sample,self.group,Path(root))
            self.assertEqual(path.read_bytes(),before)
            self.assertEqual(record["reads"],2)
            self.assertEqual(record["release"],"restricted")
            result=Path(root)/(self.sample+".fastq.gz")
            self.assertEqual(result.read_bytes()[:8],b"\x1f\x8b\x08\0\0\0\0\0")

    def test_receipt_mismatch_blocks_completion(self):
        with tempfile.TemporaryDirectory() as root:
            d=Path(root)
            (d/"metadata").mkdir()
            (d/"receipts").mkdir()
            save(d/"original_checksums.tsv",[dict(name="test",bytes=9,md5="d"*32,sha256="b"*64)])
            save(d/"metadata/files.tsv",[dict(file="test.c4gh",use="primary",role="R1",status="hold",
                                               source_md5="d"*32,bytes=9)])
            wrong=dict(file="test.c4gh",state="local_only",role="sequence",source_sha256="c"*64)
            (d/"receipts/test.c4gh.json").write_text(json.dumps(wrong))
            with patch.multiple(ega_check,HERE=d,OUT=d), self.assertRaisesRegex(ValueError,"Checksum"):
                ega_check.reconcile()


if __name__=="__main__":
    unittest.main()
