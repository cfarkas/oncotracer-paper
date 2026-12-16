import hashlib, importlib, sys, tempfile, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import prepare_reference_expansion as prep
import download_reference_expansion as dl
from reference_expansion_common import safe_url

class ReferenceExpansionTests(unittest.TestCase):
    def sample(self,acc,**fields):
        return prep.sample_role(acc,dict(organism_ch1=['Homo sapiens'],characteristics_ch1=[k+': '+str(v) for k,v in fields.items()]))
    def test_disease_control_filter(self):
        for dx in ['Schizo','non-control','unknown','']:
            self.assertFalse(self.sample('GSE107729',**{'disease state':dx})['eligible_for_reference_review'])
        self.assertTrue(self.sample('GSE107729',**{'disease state':'Control'})['eligible_for_reference_review'])
    def test_fetal_not_adult(self):
        for age in ['GA18w','7 months','17 yo']:
            self.assertFalse(self.sample('GSE213950',**{'developmental stage/age':age})['eligible_for_reference_review'])
        self.assertTrue(self.sample('GSE213950',**{'developmental stage/age':'30 yo'})['eligible_for_reference_review'])
    def test_blood_not_skin(self):
        self.assertTrue(self.sample('GSE286948',tissue='Blood')['eligible_for_reference_review'])
        self.assertFalse(self.sample('GSE286948',tissue='Skin')['eligible_for_reference_review'])
    def test_failed_sample_excluded(self):
        r=prep.sample_role('GSE103541',dict(organism_ch1=['Homo sapiens'],title=['Patient0 B-cells']))
        self.assertFalse(r['eligible_for_reference_review'])
    def test_activation_excluded(self):
        self.assertFalse(self.sample('GSE59858',activation='anti-CD3/CD28 beads')['eligible_for_reference_review'])
        self.assertTrue(self.sample('GSE59858',activation='None')['eligible_for_reference_review'])
    def test_no_automatic_training(self):
        self.assertFalse(self.sample('GSE191200',diagnosis='Control')['training_approved'])
    def test_budget_and_duplicate_identity(self):
        rows=[dict(url='u'+str(i),expected_bytes=n,publisher_md5=h) for i,(n,h) in enumerate([(8,'a'),(8,'a'),(4,'b'),(2,'c')])]
        selected,n=prep.choose_budget(rows,10)
        self.assertEqual(n,10);self.assertEqual([r['publisher_md5'] for r in selected],['a','c'])
    def test_round_robin_donors(self):
        rows=[dict(major='x',donor=d,cell_id=d+str(i),reads=str(i)) for d in ['a','b'] for i in range(4)]
        got=list(prep.hierarchical_order(rows,['major','donor']))
        self.assertEqual([r['donor'] for r in got[:4]],['a','b','a','b'])
    def test_fetch_crlf(self):
        got=list(prep.iter_fetch(b'https://x/a\t12\tdata/a\r\n'))
        self.assertEqual(got,[('https://x/a',12,'data/a')])
    def test_url_policy(self):
        for u in ['http://data.nemoarchive.org/biccn/a','https://evil.com/biccn/a','https://data.nemoarchive.org/biccn/%2e%2e/a']:
            with self.assertRaises(ValueError):safe_url(u)
    def test_payload_rejects_bad_md5_and_sha(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);dl.BASE=root;p=root/'file.txt.part';p.write_bytes(b'abc')
            f=dict(relative_path='file.txt',url='https://ftp.ncbi.nlm.nih.gov/geo/a',expected_bytes=3,publisher_md5='0'*32)
            v=dl.PayloadVerifier(dict(files=[f]),root,'7z')
            with self.assertRaisesRegex(ValueError,'MD5'):v(p)
            f['publisher_md5']=hashlib.md5(b'abc').hexdigest();f['expected_sha256']='0'*64
            with self.assertRaisesRegex(ValueError,'SHA256'):v(p)
            f['expected_sha256']=hashlib.sha256(b'abc').hexdigest()
            self.assertEqual(v(p),f['expected_sha256'])
    def test_manifest_cannot_escape_destination(self):
        f=dict(url='https://ftp.ncbi.nlm.nih.gov/geo/a',relative_path='../a',expected_bytes=1,kind='GEO_processed',bundle='a')
        m=dict(files=[f],selected_new_payload_bytes=1,additional_byte_ceiling=2)
        with self.assertRaises(ValueError):dl.validate_manifest(m,Path('/tmp/safe'))

if __name__=='__main__':unittest.main()
