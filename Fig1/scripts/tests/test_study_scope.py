import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'lib'))
from study_rows import build_rows
from model_scope import sturgeon_eligible,marlin_eligible,model_eligible

def row(key,links='',diagnosis='Acute lymphoblastic leukemia',role='tumor'):
 col,_,sample=key.partition(':')
 return dict(library_id=key,collection=col,sample=sample,linked_illumina_libraries=links,clinical_diagnosis=diagnosis,analysis_role=role,pathology_family='Lymphoma' if col=='FFPE' else '')
class StudyScopeTests(unittest.TestCase):
 def test_pair_is_displayed_once_and_uses_correct_technology(self):
  r=build_rows([row('FFPE:F'),row('Illumina_fresh:S'),row('ONT:O','Illumina_fresh:S')])
  self.assertEqual(len(r),2);self.assertEqual(r[0]['figure_panel'],'A')
  self.assertEqual(r[1]['selected_library_id'],'Illumina_fresh:S');self.assertEqual(r[1]['ont_library_id'],'ONT:O')
  self.assertEqual(set(r[1]['represented_libraries'].split(';')),{'ONT:O','Illumina_fresh:S'})
 def test_unpaired_illumina_has_no_ont_methylome(self):
  r=build_rows([row('Illumina_fresh:S')])[0]
  self.assertEqual(r['selected_library_id'],'Illumina_fresh:S');self.assertEqual(r['ont_library_id'],'')
 def test_missing_or_ambiguous_pair_rejected(self):
  with self.assertRaises(ValueError):build_rows([row('ONT:O','Illumina_fresh:missing')])
  with self.assertRaises(ValueError):build_rows([row('Illumina_fresh:S'),row('ONT:O','Illumina_fresh:S'),row('ONT:O2','Illumina_fresh:S')])
 def test_cns1_leukemia_does_not_enable_sturgeon(self):
  self.assertFalse(sturgeon_eligible(row('ONT:O',diagnosis='B-cell acute lymphoblastic leukemia; CNS1')))
 def test_only_documented_ont_cns_is_eligible(self):
  self.assertTrue(sturgeon_eligible(row('ONT:O',diagnosis='Pilocytic astrocytoma')))
  self.assertFalse(sturgeon_eligible(row('FFPE:F',diagnosis='Glioblastoma')))
  self.assertFalse(sturgeon_eligible(row('ONT:C',diagnosis='Glioma',role='control')))
 def test_no_marlin_for_cns_even_with_completed_old_result(self):
  self.assertFalse(marlin_eligible(row('ONT:CNS',diagnosis='Pilocytic astrocytoma')))
  r=row('ONT:TISSUE',diagnosis='Clinical diagnosis unavailable');r['specimen_compartment']='CNS tissue'
  self.assertFalse(marlin_eligible(r))
 def test_no_sturgeon_for_blood_even_with_cns_diagnosis(self):
  for specimen in ['PBMCs','Peripheral blood','Bone marrow','Peripheral blood / bone marrow']:
   r=row('ONT:PB',diagnosis='Glioma');r['specimen_type']=specimen
   self.assertFalse(sturgeon_eligible(r))
 def test_leukemia_cns1_and_controls_remain_marlin_comparators(self):
  self.assertTrue(marlin_eligible(row('ONT:ALL',diagnosis='B-cell acute lymphoblastic leukemia; CNS1')))
  self.assertTrue(marlin_eligible(row('ONT:CTRL',diagnosis='Non-oncological control',role='control')))
if __name__=='__main__':unittest.main()
