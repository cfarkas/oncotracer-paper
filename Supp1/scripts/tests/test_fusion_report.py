"""Native report projections preserve classifier output and reject altered inputs."""
import json,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
SUPP1=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(SUPP1/'scripts/lib'));sys.path.insert(0,str(SUPP1));sys.path.insert(0,str(SUPP1/'tests'))
import fusion_report
import fusion_analysis as fa
import test_fusion_analysis as fixture
from supplementary_data import sha

class NativeReportTests(unittest.TestCase):
 def prepare(self,root):
  fig=root/'Supp1';fig.mkdir();annotation=fixture.write_gtf(root/'genes.gtf')
  bam=fixture.write_bam(root/'sample.bam',[fixture.alignment('r'+str(i)) for i in range(4)])
  manifest=root/'samples.csv';fa.write_csv(manifest,['collection','sample','bam','specimen_id','role'],[dict(collection='FFPE',sample='TEST',bam=str(bam),specimen_id='',role='tumor')])
  code=fa.main(['--paper',str(root),'--manifest',str(manifest),'--annotation',str(annotation),'--annotation-format','gtf','--outdir',str(fig/'results'),'--stable-seconds','0','--no-progress'])
  self.assertEqual(code,0);return (fig/'results/latest').resolve()
 def test_native_labels_and_counts_are_preserved(self):
  with tempfile.TemporaryDirectory() as folder:
   root=Path(folder);out=self.prepare(root);before=sha(out/'sample_fusion_candidates.csv')
   with patch.object(fusion_report,'PAPER',root):r=fusion_report.report()
   self.assertEqual(r['good_count'],1);self.assertEqual(r['strong_count'],0)
   self.assertEqual(before,sha(out/'sample_fusion_candidates.csv'))
   self.assertEqual((root/'Supp1/reports/current/latest').resolve(),Path(r['report_directory']))
   self.assertTrue(Path(r['workbook']).is_file())
   self.assertIn('Supplementary Figure 1',Path(r['html']).read_text())
   self.assertNotIn('Figure 2',Path(r['html']).read_text())
   for name in ['good_fusion_candidates.csv','strong_fusion_candidates.csv','candidate_read_evidence.csv']:
    self.assertEqual((Path(r['report_directory'])/name).resolve(),out/name)
   pointer=root/'Supp1/reports/latest.html'
   self.assertFalse(pointer.is_symlink())
   self.assertIn('url=current/latest/',pointer.read_text())
 def test_altered_native_candidates_are_rejected(self):
  with tempfile.TemporaryDirectory() as folder:
   root=Path(folder);out=self.prepare(root);(out/'good_fusion_candidates.csv').write_text('altered')
   with patch.object(fusion_report,'PAPER',root):
    with self.assertRaisesRegex(ValueError,'checksum mismatch'):fusion_report.report()
 def test_unclassified_export_requires_native_screen(self):
  with tempfile.TemporaryDirectory() as folder:
   root=Path(folder);out=self.prepare(root);p=out/'run_manifest.json';m=json.loads(p.read_text());m['schema']='dna-fusion-screen-v1';p.write_text(json.dumps(m))
   with patch.object(fusion_report,'PAPER',root):
    with self.assertRaisesRegex(ValueError,'native classifications'):fusion_report.report()
if __name__=='__main__':unittest.main()
