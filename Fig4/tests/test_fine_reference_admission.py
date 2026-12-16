import importlib.util,sys,unittest,gzip,csv
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'blood_menet/scripts'))
spec=importlib.util.spec_from_file_location('fine_refs',ROOT/'blood_menet/scripts/43_prepare_fine_cell_references.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class AdmissionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _,cls.records=m.read_metadata(ROOT/'reference_expansion_20261123/metadata/GSE184269_family.soft.gz')
        cls.header=['ID_RED']
        for x in cls.records.values():
            chips=set(m.re.findall(m.ARRAY_PATTERN,' '.join(x.get('supplementary_file',[]))))
            if len(chips)!=1:raise ValueError('Unresolved source identity')
            cls.header.extend([next(iter(chips)),'Detection_Pval'])
    def test_whole_donors_held_out_and_broad_labels_not_invented(self):
        rows,excluded,held=m.selected_manifest(self.records,self.header)
        fit={r['donor'] for r in rows if r['role']=='auxiliary_fine_reference'}
        test={r['donor'] for r in rows if r['role']=='unseen_donor_check'}
        self.assertFalse(fit&test);self.assertEqual((len(fit),len(test)),(18,6))
        self.assertEqual(len(excluded),48)
        gran=[r for r in rows if r['source']=='Granulocytes']
        self.assertEqual(len(gran),10);self.assertTrue(all(r['fine']=='' for r in gran))
        self.assertEqual(sum(r['fine']=='Naive B cell' for r in rows),23)
    def test_array_mapping_independent_of_column_order(self):
        header=['ID_RED']+[x for pair in reversed(list(zip(self.header[1::2],self.header[2::2]))) for x in pair]
        rows,_,_=m.selected_manifest(self.records,header)
        self.assertTrue(all(header[r['beta_column']]==r['array_id'] for r in rows))
    def test_invalid_detection_column_pair_is_rejected(self):
        header=list(self.header)
        # First purified profile is after the initial whole-blood samples.
        key=next(x for x in self.records.values() if x['source_name_ch1'][0] in m.LABELS)
        chip=next(iter(set(m.re.findall(m.ARRAY_PATTERN,' '.join(key['supplementary_file'])))))
        header[header.index(chip)+1]='Wrong_Pval'
        with self.assertRaises(ValueError):m.selected_manifest(self.records,header)
if __name__=='__main__':unittest.main()
