"""Scientific checks for the expanded model's holdouts and sparse simulations."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

SCRIPTS = Path(__file__).resolve().parents[1] / "blood_menet/scripts"
sys.path.insert(0, str(SCRIPTS))
def module(name, filename):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / filename)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result
train = module("expanded_train_test", "06_train_expanded.py")
prep = module("expanded_prepare_test", "05_prepare_expanded.py")
pbmc = module("expanded_pbmc_test", "07_project_single_cells.py")

class ExpandedBloodTests(unittest.TestCase):
    def fixture(self):
        beta = np.array([[.1]*256,[.2]*256,[.8]*256,[.9]*256,[.3]*256,[.7]*256], np.float32)
        return dict(beta=beta, study=np.array(["S1","S2","S1","S2","S3","S3"]),
                    fold=np.array([1,2,1,2,0,0]), group=np.array(["a","b","c","d","e","f"])), np.array(["A","A","B","B","A","B"])
    def test_donor_or_study_cannot_cross_split(self):
        ref, labels = self.fixture()
        ref["group"][4] = ref["group"][0]
        with self.assertRaisesRegex(ValueError, "leakage"):
            train.split_groups(ref, labels, 0)
    def test_marker_selection_ignores_heldout_values(self):
        ref, labels = self.fixture()
        fitting, held = train.split_groups(ref, labels, 0)
        before = train.select_features(ref, labels, ["A","B"], fitting)
        ref["beta"][held] = np.random.default_rng(9).uniform(size=ref["beta"][held].shape)
        after = train.select_features(ref, labels, ["A","B"], fitting)
        for a,b in zip(before,after):
            np.testing.assert_array_equal(a,b)
    def test_unavailable_classes_never_enter_simulated_truth(self):
        w = train.mixture_weights(np.random.default_rng(1),128,np.array([0,2]),4)
        np.testing.assert_allclose(w.sum(axis=1),1,atol=1e-6)
        self.assertTrue((w>=0).all())
        self.assertTrue((w[:,[1,3]]==0).all())
    def test_missing_test_reference_and_patient_sites_stay_unobserved(self):
        ref, labels = self.fixture()
        fitting, held = train.split_groups(ref, labels, 0)
        ix,A,imputation,_ = train.select_features(ref,labels,["A","B"],fitting)
        ref["beta"][held,ix[0]]=np.nan
        sites=np.full((2,256),4,np.int32);sites[:,ix[1]]=0
        sim=train.Simulator(ref,dict(sites=sites),labels,["A","B"],held,ix,A,imputation,3,False)
        x,w,n=sim.draw(32)
        self.assertTrue((n[:,:2]==0).all())
        np.testing.assert_allclose(x[:,:2],np.broadcast_to(imputation[:2],(32,2)))
    def test_matched_baseline_recovers_known_fraction(self):
        A=np.array([[.05,.95],[.9,.1],[.2,.8],[.7,.2]])
        truth=np.array([.35,.65])
        result=train.matched_nnls(A,A@truth,np.full(4,20),np.array([True,True]))
        np.testing.assert_allclose(result,truth,atol=1e-6)
    def test_forward_reverse_cytosines_share_one_cpg_anchor(self):
        anchors, valid = pbmc.dyad_anchors("AACGTTACGTT", np.array([3,4,8,9,6]))
        np.testing.assert_array_equal(anchors[:4], [2,2,7,7])
        np.testing.assert_array_equal(valid, [True,True,True,True,False])

    def test_secondary_shared_class_report_keeps_primary_failures(self):
        rows=[]
        for fold in range(3):
            for method,error in [("expanded_MEnet",.1),("matched_NNLS",.2)]:
                rows.append(dict(fold=fold,method=method,evaluable=True,reason="",total_variation=error))
                rows.append(dict(fold=fold,method=method,evaluable=False,
                    reason="heldout_class_missing_in_training",total_variation=1.))
        report=train.assessment(rows,[])
        self.assertFalse(report["gates"]["all_attempts_evaluable"])
        self.assertEqual(report["summary"][0]["attempted"],6)
        self.assertEqual(report["shared_class_summary"][0]["attempted"],3)
        self.assertEqual(report["shared_class_summary"][0]["structurally_unrepresented_attempts"],3)

    def test_source_basophil_abbreviation_is_admitted(self):
        row=dict(annotations=json.dumps({"description":["Bas"]}))
        self.assertEqual(prep.identify_salas(row)[0],("Granulocyte","Basophil"))

    def test_no_cpg_evidence_does_not_become_reported_cell_percentages(self):
        patient=dict(X=np.full((1,128),np.nan,np.float32),sites=np.zeros((1,128),np.int32),samples=np.array(["empty"]))
        model=dict(ix=np.arange(128),imputation=np.full(128,.5,np.float32),model=None,classes=["A","B"])
        report=dict(class_assessment=[dict(cell_type=c,supported=True) for c in ["A","B"]],passes_global_synthetic_gates=False)
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/"source_data").mkdir()
            with patch.object(train,"predict",return_value=np.array([[.5,.5]])):
                rows=train.project(patient,"broad",[model]*3,report,root,dict(device="cpu"))
        self.assertTrue(all(r["percent"] is None for r in rows))
        self.assertTrue(all(r["estimate_status"]=="insufficient_observed_evidence" for r in rows))
        self.assertEqual(rows[0]["raw_model_percent"],50.)

    def test_external_projection_reads_matrix_once_and_preserves_predictions(self):
        import torch
        X=np.array([[.15,np.nan,.85],[np.nan,.4,np.nan]],np.float32)
        indices=np.array([0,2])
        imputation=np.array([.3,.7],np.float32)
        expected={}
        original_load=np.load
        accesses=[]
        class CountedArchive:
            def __init__(self,archive):self.archive=archive
            def __enter__(self):return self
            def __exit__(self,*args):self.archive.close()
            def __getitem__(self,key):
                accesses.append(key)
                return self.archive[key]
        with tempfile.TemporaryDirectory() as folder:
            base=Path(folder);run=base/"runs/test"
            (base/"provenance").mkdir()
            (base/"provenance/external_pbmc_preparation.json").write_text("{}")
            path=base/"cells.npz"
            np.savez_compressed(path,X=X,barcodes=np.array(["cell1","cell2"]),
                                author_label=np.array(["known1","known2"]))
            for task in ("broad","fine"):
                predictions=[]
                for seed in range(3):
                    torch.manual_seed(seed)
                    model=train.new_model(2,2,"cpu")
                    modeldir=run/"models"/f"{task}_fold-1_seed{seed}"
                    modeldir.mkdir(parents=True)
                    torch.save(model.state_dict(),modeldir/"weights.pt")
                    np.savez(modeldir/"features.npz",indices=indices,classes=np.array(["A","B"]),imputation=imputation)
                    (modeldir/"training.json").write_text(json.dumps(dict(weights=pbmc.stamp(modeldir/"weights.pt"))))
                    selected=X[:,indices]
                    predictions.append(train.predict(model,np.where(np.isfinite(selected),selected,imputation),"cpu"))
                expected[task]=np.stack(predictions).mean(axis=0)
            def counted_load(name,*args,**kwargs):
                result=original_load(name,*args,**kwargs)
                return CountedArchive(result) if Path(name)==path else result
            with patch.object(pbmc,"BASE",base),patch.object(pbmc.np,"load",side_effect=counted_load):
                pbmc.project(path,run,"cpu")
            self.assertEqual(accesses.count("X"),1)
            self.assertEqual(accesses.count("barcodes"),1)
            self.assertEqual(accesses.count("author_label"),1)
            for task in ("broad","fine"):
                rows=pbmc.read_tsv(run/"source_data"/f"{task}_external_pbmc_projections.tsv")
                percentages=np.array([float(r["percent"]) for r in rows]).reshape(2,2)
                np.testing.assert_allclose(percentages,100*expected[task],atol=1e-5)
                self.assertEqual([int(r["observed_regions"]) for r in rows],[2,2,0,0])
                self.assertEqual([r["published_label"] for r in rows],["known1","known1","known2","known2"])
            receipt=json.loads((run/"provenance/external_pbmc_projection.json").read_text())
            self.assertFalse(receipt["independent_accuracy_claim"])
            self.assertEqual(len(receipt["outputs"]),2)

    def test_external_projection_rejects_tampered_prepared_cache(self):
        with tempfile.TemporaryDirectory() as folder:
            base=Path(folder);(base/"inputs").mkdir();(base/"provenance").mkdir()
            path=base/"inputs/external_pbmc_cells.npz"
            path.write_bytes(b"original")
            receipt=dict(status="complete",training_input=False,output=pbmc.stamp(path))
            (base/"provenance/external_pbmc_preparation.json").write_text(json.dumps(receipt))
            path.write_bytes(b"changed")
            with patch.object(pbmc,"BASE",base),self.assertRaisesRegex(ValueError,"checksum"):
                pbmc.verified_prepared_input()

    def test_array_subtype_requires_explicit_label(self):
        row=dict(title="memory-sounding unknown",annotations=json.dumps({"description":["Whole blood"]}))
        self.assertEqual(prep.identify_salas(row),(None,""))
        row["annotations"]=json.dumps({"description":["CD8mem"]})
        self.assertEqual(prep.identify_salas(row)[0],("CD8 T cell","Memory CD8 T cell"))
    def test_missing_bigwig_sentinel_is_not_unmethylated(self):
        class File:
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def chroms(self):return {"chr1":248956422}
            def intervals(self,*args):return [(10,12,-1.),(20,22,.75)]
        class Bigwig:
            def open(self,*args):return File()
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/"cache").mkdir();source=root/"source";source.write_text("fixture")
            row=dict(id="fixture",source=str(source),sha256="input",kind="loyfer_bigwig",units="CpG beta")
            with patch.object(prep,"BASE",root),patch.object(prep,"sha",return_value="input"),patch.object(prep,"load_bigwig",return_value=Bigwig()):
                output=prep.profile_cache(row,[dict(chrom="chr1",start=0,end=1000)])
            z=np.load(output)
            self.assertEqual(float(z["beta"][0]),.75)
            self.assertEqual(int(z["observations"][0]),1)

if __name__=="__main__":
    unittest.main()
