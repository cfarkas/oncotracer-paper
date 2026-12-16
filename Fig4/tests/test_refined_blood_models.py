"""Scientific invariants for expanded markers, sparse training and native ISH."""
import argparse
import gzip
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch
SCRIPTS=Path(__file__).resolve().parents[1]/"blood_menet/scripts"
sys.path.insert(0,str(SCRIPTS))
def load(name,filename):
 spec=importlib.util.spec_from_file_location(name,SCRIPTS/filename)
 mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod
train=load("refined_train_test","11_train_refined_models.py")
prep=load("refined_prepare_test","09_prepare_refined_references.py")
reads=load("refined_reads_test","10_prepare_refined_reads.py")
celfie=load("refined_celfie_test","12_assess_celfie_ish.py")
assembly=load("refined_assembly_test","10b_complete_refined_reads.py")
report=load("refined_report_test","13_summarize_refined_models.py")
torch.set_num_threads(1)

class RefinedModelTests(unittest.TestCase):
 def fixture(self):
  labels=np.array(["A","B"]*8)
  beta=np.repeat(np.where(labels=="A",.1,.9)[:,None],256,axis=1).astype(np.float32)
  return dict(beta=beta,study=np.array(["S"+str(i//4) for i in range(16)]),
   fold=np.array([0,0,1,1,2,2,1,1,2,2,1,1,2,2,1,1]),group=np.array(["D"+str(i//2) for i in range(16)]),
   role=np.array(["train"]*16),features=np.array(["F"+str(i) for i in range(256)])),labels
 def test_outer_groups_prevent_donor_leakage(self):
  ref,labels=self.fixture();fit,test=train.groups_for(ref,labels,0)
  self.assertFalse(set(ref["group"][fit])&set(ref["group"][test]))
  ref["group"][2]=ref["group"][0]
  with self.assertRaisesRegex(ValueError,"leakage"):train.groups_for(ref,labels,0)
 def test_external_and_leukemia_profiles_cannot_train(self):
  ref,labels=self.fixture();ref["role"]=ref["role"].astype("U30")
  ref["role"][2]="external_sorted_test";ref["role"][3]="leukemia_challenge"
  fit,_=train.groups_for(ref,labels,-1)
  self.assertNotIn(2,fit);self.assertNotIn(3,fit)
 def test_marker_selection_cannot_see_outer_test(self):
  ref,labels=self.fixture();fit,test=train.groups_for(ref,labels,0)
  a=train.select_features(ref,labels,["A","B"],fit)
  ref["beta"][test]=np.random.default_rng(7).random((len(test),256))
  b=train.select_features(ref,labels,["A","B"],fit)
  for key in ["ix","A","imputation","supported"]:np.testing.assert_array_equal(a[key],b[key])
 def test_inner_groups_are_disjoint_and_keep_training_classes(self):
  ref,labels=self.fixture();outer,_=train.groups_for(ref,labels,0)
  fit,test=train.inner_groups(ref,labels,outer,4)
  self.assertFalse(set(ref["group"][fit])&set(ref["group"][test]))
  self.assertEqual(set(labels[fit]),set(labels[outer]))
 def test_simulation_preserves_missing_reference_and_patient_sites(self):
  ref,labels=self.fixture();fit,test=train.groups_for(ref,labels,0)
  features=train.select_features(ref,labels,["A","B"],fit)
  ix=features["ix"];ref["beta"][test,ix[0]]=np.nan
  sites=np.full((2,256),3);sites[:,ix[1]]=0
  sim=train.Simulator(ref,dict(sites=sites),labels,["A","B"],test,features,4)
  x,w,n=sim.draw(64)
  self.assertTrue((n[:,0:2]==0).all())
  np.testing.assert_allclose(w.sum(1),1,atol=1e-6)
  self.assertTrue(torch.isfinite(x).all())
 def test_hierarchical_mass_conservation_and_finite_gradients(self):
  classes=["Naive B cell","Memory B cell","Naive CD4 T cell","Regulatory T cell","Monocyte"]
  net=train.CompositionNet(12,classes,"coverage_hierarchy",hidden=16,dropout=0)
  x=torch.rand((5,12));n=torch.ones_like(x)
  z=net.encoder(torch.cat([x,n,torch.log1p(n)/np.log(101)],1))
  parent=torch.softmax(net.parent(z),1)
  pred=net(x,n)
  for j,idx in enumerate(net.indices):torch.testing.assert_close(pred[:,idx].sum(1),parent[:,j])
  torch.testing.assert_close(pred.sum(1),torch.ones(5))
  (-torch.log(pred[:,0])).sum().backward()
  self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))
 def test_unobserved_methylation_values_cannot_affect_coverage_model(self):
  net=train.CompositionNet(5,["A","B"],"coverage_flat",hidden=8,dropout=0).eval()
  x=torch.rand((3,5));n=torch.ones_like(x);n[:,2]=0
  before=net(x,n);x[:,2]=float("nan")
  torch.testing.assert_close(before,net(x,n))
 def test_matrix_missing_cells_preserve_trailing_columns(self):
  with tempfile.TemporaryDirectory() as d,patch.object(prep,"BASE",Path(d)):
   base=Path(d);(base/"cache").mkdir();(base/"raw_data").mkdir();(base/"inputs").mkdir()
   (base/"inputs/candidate_regions.tsv").write_text("fixture\n")
   with gzip.open(base/"raw_data/GSE63409_series_matrix.txt.gz","wt") as f:
    f.write('!series_matrix_table_begin\n"ID_REF"\t"S1"\t"S2"\n"cg1"\t0.2\t\n"cg2"\t\t0.8\n!series_matrix_table_end\n')
   file=prep.matrix_arrays([dict(id="S1"),dict(id="S2")],[{},{}],{"cg1":0,"cg2":1})
   z=prep.load_npz(file)
   np.testing.assert_allclose(z["beta"],[[.2,np.nan],[np.nan,.8]],equal_nan=True)
   np.testing.assert_array_equal(z["observations"],[[1,0],[0,1]])
 def test_native_aggregation_counts_unique_sites_not_reads(self):
  # The third site belongs only to the per-CpG atlas, outside regional candidates.
  z=dict(cpg_idx=np.array([0,0,1,2]),flags=np.array([12,4,12,12]),
         cpg_feature=np.array([0,0,-1]))
  x,n,c,m=reads.aggregate_reads(z,2)
  self.assertAlmostEqual(x[0],.75);self.assertTrue(np.isnan(x[1]))
  np.testing.assert_array_equal(n,[2,0]);np.testing.assert_array_equal(c,[3,0])
  np.testing.assert_array_equal(m,[2,0])
 def test_training_checkpoint_reuses_identical_inputs_and_rejects_changes(self):
  ref,labels=self.fixture();ref["broad"]=labels
  patient=dict(sites=np.full((2,256),4),X=np.full((2,256),.5))
  with tempfile.TemporaryDirectory() as d,patch.object(train,"BASE",Path(d)),patch.object(train,"status"):
   base=Path(d);(base/"inputs").mkdir()
   for name in ["references.npz","patients.npz","policy.json"]:(base/"inputs"/name).write_text("fixture")
   args=argparse.Namespace(device="cpu",max_steps=2,batch_size=8)
   result=train.fit(ref,patient,"broad","coverage_flat",0,4,args)
   first=train.predict(result["model"],np.full((1,len(result["features"]["ix"])),.5),np.full((1,len(result["features"]["ix"])),4),"cpu")
   again=train.fit(ref,patient,"broad","coverage_flat",0,4,args)
   second=train.predict(again["model"],np.full((1,len(result["features"]["ix"])),.5),np.full((1,len(result["features"]["ix"])),4),"cpu")
   np.testing.assert_array_equal(first,second)
   args.batch_size=16
   with self.assertRaisesRegex(ValueError,"identity changed"):train.fit(ref,patient,"broad","coverage_flat",0,4,args)
 def test_nnls_abstains_on_low_effective_evidence(self):
  self.assertIsNone(train.baseline(np.ones((49,2)),np.ones(49),np.ones(49)*10))
  A=np.ones((100,2));A[0:60,0]=np.nan
  self.assertIsNone(train.baseline(A,np.ones(100),np.ones(100)*10))

class NativeBoundaryTests(unittest.TestCase):
 def fixture(self):
  old=dict(cpg_coordinate=np.array([100,999,1100],np.uint64),cpg_feature=np.array([0,0,1]),
   cpg_idx=np.array([0,1,2]),read_idx=np.array([0,1,1]),flags=np.array([12,4,4]))
  new=dict(cpg_coordinate=np.array([100,1100],np.uint64),cpg_feature=np.array([2,3]),
   cpg_idx=np.array([0,1]),read_idx=np.array([0,1]),flags=np.array([12,4]))
  return old,new
 def test_boundary_harmonization_preserves_exact_interior_counts(self):
  old,new=self.fixture();r=assembly.audit_native(old,new,np.array([2,3]),4)
  self.assertEqual(r["legacy_boundary_CpGs_excluded"],1)
  self.assertTrue(r["interior_native_count_parity"])
 def test_altered_methylation_must_not_pass_boundary_audit(self):
  old,new=self.fixture();new["flags"][0]=4
  with self.assertRaisesRegex(ValueError,"methylated/total"):assembly.audit_native(old,new,np.array([2,3]),4)

class RefinedDecisionTests(unittest.TestCase):
 def test_improvement_without_absolute_accuracy_cannot_pass(self):
  policy={"validation":{"median_TV_target":.15,"p90_TV_target":.3,"relative_improvement_over_matched_NNLS":.1}}
  self.assertFalse(report.gate({"median_TV":.3,"p90_TV":.4},{"median_TV":.5},policy)["passes"])
  self.assertFalse(report.gate({"median_TV":.1,"p90_TV":.2},{"median_TV":.105},policy)["passes"])
  self.assertTrue(report.gate({"median_TV":.1,"p90_TV":.2},{"median_TV":.2},policy)["passes"])

class CelfiePatternTests(unittest.TestCase):
 def atlas(self):
  return dict(coordinate=np.array([10,20,30,40],np.uint64),
   beta=np.array([[.1,.9],[.2,.8],[.1,.9],[.2,.8]]),
   region=np.array([0,0,1,1]),cells=np.array(["A","B"]))
 def calls(self):
  return dict(read=np.repeat(np.arange(10),4),site=np.tile(np.arange(4),10),
   meth=np.repeat(np.arange(10)%2,4))
 def test_native_em_parity(self):
  self.assertLess(celfie.verify_native_parity()["max_fraction_difference"],1e-8)
 def test_known_composition_recovered_from_patterns(self):
  rng=np.random.default_rng(91);truth=np.r_[np.zeros(700,int),np.ones(300,int)]
  beta=np.array([[.05]*8,[.95]*8]);X=rng.binomial(1,beta[truth])+1
  upstream=celfie.native.CelfieISH([X],[beta])
  fit=celfie.fit_log_terms(np.hstack(upstream.log_term1),restarts=2)
  np.testing.assert_allclose(fit["fractions"],[.7,.3],atol=.03)
 def test_holdouts_keep_all_windows_of_read_together(self):
  a,b=celfie.split_reads(self.calls())
  self.assertFalse(set(a["read"])&set(b["read"]))
  self.assertEqual(len(a["read"])+len(b["read"]),40)
 def test_whole_read_combines_window_likelihoods_once(self):
  r=celfie.likelihood_terms(self.calls(),self.atlas(),2)
  self.assertEqual(r["L"].shape,(2,20));self.assertEqual(r["whole_L"].shape,(2,10))
  for i,rid in enumerate(r["read_ids"]):
   np.testing.assert_allclose(r["whole_L"][:,i],r["L"][:,r["origin"]==rid].sum(1))
  np.testing.assert_array_equal(r["whole_counts"],[4]*10)
  self.assertIsNone(celfie.likelihood_terms(self.calls(),self.atlas(),3))
 def test_exact_coordinates_not_region_beta_repetition(self):
  z=dict(cpg_coordinate=np.array([10,11,30,41]),cpg_idx=np.arange(4),
   read_idx=np.arange(4),flags=np.array([12,12,4,12]))
  r=celfie.sample_calls(z,self.atlas())
  np.testing.assert_array_equal(r["site"],[0,2])
  np.testing.assert_array_equal(r["meth"],[1,0])
 def test_missing_reference_cannot_become_unmethylated(self):
  atlas=self.atlas();atlas["beta"][0,0]=np.nan
  with self.assertRaisesRegex(ValueError,"Missing reference"):
   celfie.likelihood_terms(self.calls(),atlas)
 def test_empty_calls_are_insufficient_not_a_composition(self):
  z={k:v[:0] for k,v in self.calls().items()}
  self.assertIsNone(celfie.likelihood_terms(z,self.atlas()))
if __name__=="__main__":unittest.main()
