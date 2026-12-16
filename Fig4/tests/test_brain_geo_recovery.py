import gzip
import hashlib
import io
import json
from pathlib import Path
import shutil
import sqlite3
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import brain_geo_fallback as geo
import download_reference_expansion as collector


class BrainGeoRecoveryTests(unittest.TestCase):
    def test_exact_cell_fallback_is_atomic_and_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / 'brain'
            raw = root / 'payload'
            raw.mkdir()
            (root / 'discovery').mkdir()
            (root / 'discovery/tian_geo.txt').write_text('!Series_overall_design = GSE123456 https://example.org\n')
            cells = ['HBA_cell1', 'HBA_cell2', 'HBA_cell3', 'HBA_cell4']
            sources = [dict(kind='NEMO_ALLC', accession=geo.PARENT, sample=c, url='https://data.nemoarchive.org/'+c,
                            annotations={'donor': 2, 'cell_id': c}, expected_bytes=50, publisher_md5='a'*32) for c in cells]
            manifest = {'files': sources}
            catalog = b'#Archive/File\tName\tTime\tSize\tType\n'
            for i, cell in enumerate(cells):
                size = 60 if i == 3 else 40
                catalog += f'File\tGSM700{i}_{cell}.allc.tsv.gz\tdate\t{size}\tTSV\n'.encode()
            with patch.object(geo, 'listing', return_value=(catalog, 'official listing')) as fetch:
                geo.build_index(base, manifest)
                geo.build_index(base, manifest)
                self.assertEqual(fetch.call_count, 1)
            db = sqlite3.connect(':memory:')
            self.addCleanup(db.close)
            db.row_factory = sqlite3.Row
            db.execute('''CREATE TABLE files(url TEXT PRIMARY KEY,accession TEXT,sample TEXT,title TEXT,annotations TEXT,
                       assay TEXT,priority INTEGER,destination TEXT,expected_bytes INTEGER,reserved_bytes INTEGER,
                       status TEXT,bytes INTEGER,sha256 TEXT,etag TEXT,last_modified TEXT,error TEXT,completed_at TEXT)''')
            for i, src in enumerate(sources):
                db.execute('INSERT INTO files VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                           (src['url'], geo.PARENT, cells[i], 'label','{}','snmC',i,str(raw/cells[i]),50,
                            0,'downloaded' if i==1 else 'source_unavailable',None,None,None,None,'HTTP 403',None))
            Path(str(raw/cells[2])+'.part').write_bytes(b'partial')
            db.commit()
            with db:
                accepted = geo.activate(base, db, manifest, raw)
            with db:
                self.assertEqual(geo.activate(base, db, manifest, raw), accepted)
            self.assertEqual([e['sample'] for e in accepted], [cells[0]])
            entry = accepted[0]
            self.assertEqual(entry['annotations']['donor'], 2)
            self.assertEqual(entry['annotations']['original_archive'], sources[0]['url'])
            self.assertTrue(entry['url'].endswith('GSM7000_HBA_cell1.allc.tsv.gz'))
            self.assertEqual(entry['publisher_md5'], '')
            states = dict(db.execute('SELECT url,status FROM files'))
            self.assertEqual(states[sources[0]['url']], 'alternate_selected')
            self.assertEqual(states[entry['url']], 'queued')
            self.assertEqual(states[sources[1]['url']], 'downloaded')
            self.assertEqual(states[sources[2]['url']], 'source_unavailable')
            self.assertEqual(states[sources[3]['url']], 'source_unavailable')

    def test_alternate_requires_allc_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'GSM123_HBA_a.allc.tsv.gz'
            path.write_bytes(gzip.compress(b'chr1\t1\t+\tCGA\t1\t3\t1\n'))
            geo.check_allc(path)
            path.write_bytes(gzip.compress(b'chr1\t1\t+\tCGA\t4\t3\t1\n'))
            with self.assertRaises(ValueError):
                geo.check_allc(path)

    def test_plain_tar_requires_valid_inner_gzip_before_verification(self):
        tool=shutil.which('7zz') or shutil.which('7z')
        if not tool:self.skipTest('7-Zip unavailable')
        with tempfile.TemporaryDirectory() as tmp, patch.object(collector, 'BASE', Path(tmp)):
            root=Path(tmp)
            rel='GSE213950_HPC_adult_allc.tar.gz'
            path=root/(rel+'.part')
            inner=gzip.compress(b'chr1\t1\t+\tCGA\t1\t3\t1\n')
            for corrupt in (False,True):
                with tarfile.open(path,'w',format=tarfile.USTAR_FORMAT) as archive:
                    member=tarfile.TarInfo('allc_HPC-adult-Astro.tsv.gz');member.size=len(inner)
                    payload=inner[:-8]+b'\0'*8 if corrupt else inner
                    archive.addfile(member,io.BytesIO(payload))
                entry={'accession':'GSE213950','url':'https://ftp.ncbi.nlm.nih.gov/geo/test','expected_bytes':path.stat().st_size,
                       'relative_path':rel,'publisher_md5':''}
                check=collector.PayloadVerifier({'files':[entry]},root,tool)
                if corrupt:
                    with self.assertRaises(ValueError):check(path)
                else:
                    self.assertEqual(check(path),hashlib.sha256(path.read_bytes()).hexdigest())
                    receipt=json.loads(next((root/'integrity').glob('*.json')).read_text())
                    self.assertEqual(receipt['inner_gzip_members_verified'],1)


if __name__=='__main__':
    unittest.main()
