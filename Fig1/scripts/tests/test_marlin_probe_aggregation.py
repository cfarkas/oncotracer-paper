import contextlib, importlib.util, io, tempfile, unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('aggregation', ROOT/'lib/runners/marlin_probe_aggregation.py')
MOD = importlib.util.module_from_spec(SPEC); SPEC.loader.exec_module(MOD)

class ProbeAggregationTests(unittest.TestCase):
    def test_native_exact_join_combines_strands_and_retains_second_strand_only(self):
        with tempfile.TemporaryDirectory() as temp:
            d=Path(temp); probes=d/'probes.bed'; pile=d/'calls.pileup'; out=d/'out.bed'
            probes.write_text('chr1\t10\t11\tA\nchr1\t11\t12\tA\nchr1\t12\t13\tB\nchr1\t13\t14\tB\nchr1\t20\t21\tC\nchr1\t21\t22\tC\nchr1\t30\t31\tD\nchr1\t31\t32\tD\n')
            def row(pos, valid, modified): return f'chr1\t{pos}\t{pos+1}\tm\t0\t+\t{pos}\t{pos+1}\t0\t{valid}\t0\t{modified}\n'
            # A weighted beta is 1/4; B receives no adjacent-site leakage.
            pile.write_text(row(10,1,1)+row(11,3,0)+row(13,1,1)+row(21,1,0))
            with contextlib.redirect_stdout(io.StringIO()): n=MOD.convert('pileup',pile,probes,out)
            rows={r.split('\t')[4]:r.split('\t') for r in out.read_text().splitlines()}
            self.assertEqual(n,3); self.assertEqual(len(rows),4)
            self.assertEqual(float(rows['A'][3]),.25); self.assertEqual(float(rows['B'][3]),1)
            self.assertEqual(float(rows['C'][3]),0); self.assertEqual(rows['D'][3],'NA')
            self.assertEqual(rows['A'][1:3],['10','12'])

    def test_duplicate_probe_input_fails_instead_of_first_match(self):
        with tempfile.TemporaryDirectory() as temp:
            d=Path(temp); p=d/'probes'; x=d/'input'; o=d/'output'
            p.write_text('chr1\t10\t11\tA\nchr1\t11\t12\tA\n')
            x.write_text('chr1\t10\t11\tNA\tA\nchr1\t11\t12\t1\tA\n')
            with self.assertRaisesRegex(ValueError,'Duplicate probe ID'): MOD.convert('marlin_bed',x,p,o)

    def test_invalid_modified_count_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            d=Path(temp); p=d/'probes'; x=d/'input'; o=d/'output'
            p.write_text('chr1\t10\t11\tA\n'); x.write_text('chr1\t10\t11\tm\t0\t+\t10\t11\t0\t1\t0\t2\n')
            with self.assertRaisesRegex(ValueError,'Invalid modkit coverage'): MOD.convert('pileup',x,p,o)

    def test_embedded_runner_is_the_tested_converter(self):
        text=(ROOT/'lib/runners/run_ont_marlin_leukemia.sh').read_text()
        embedded=text.split("cat > \"$CONVERT_PY\" <<'PYTHON'\n",1)[1].split('\nPYTHON',1)[0]
        self.assertEqual(embedded.strip(),(ROOT/'lib/runners/marlin_probe_aggregation.py').read_text().strip())
        self.assertIn('anyDuplicated(dt$probe_id)',text)

if __name__=='__main__': unittest.main()
