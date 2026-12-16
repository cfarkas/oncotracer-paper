"""Leakage, missingness, coordinate and reporting checks for the new training strategies."""
import argparse,importlib.util,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch
SCRIPTS=Path(__file__).resolve().parents[1]/'blood_menet/scripts'
sys.path.insert(0,str(SCRIPTS))
def load(name,filename):
    spec=importlib.util.spec_from_file_location(name,SCRIPTS/filename);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
run=load('new_training_test','16_train_coverage_robust.py')
prep=load('new_preparation_test','15_prepare_retraining.py')
report=load('new_report_test','18_summarize_retraining.py')
torch.set_num_threads(1)

class TrainingChecks(unittest.TestCase):
    def fixture(self):
        labels=np.array(['A','B']*8)
        beta=np.repeat(np.where(labels=='A',.1,.9)[:,None],256,axis=1).astype(np.float32)
        return dict(beta=beta,study=np.array(['S'+str(i//4) for i in range(16)]),
                    group=np.array(['D'+str(i//2) for i in range(16)]),fold=np.repeat([0,1,2,1,2,1,2,1],2),
                    role=np.array(['train']*16),features=np.array(['F'+str(i) for i in range(256)]),broad=labels),labels
    def test_markers_do_not_use_validation_values(self):
        ref,labels=self.fixture();fit,test=run.train.groups_for(ref,labels,0)
        with patch.object(run,'SITE_WEIGHT',np.ones(256)):
            a=run.select_features(ref,labels,['A','B'],fit)
            ref['beta'][test]=np.random.default_rng(91).random((len(test),256))
            b=run.select_features(ref,labels,['A','B'],fit)
        for k in ['ix','A','imputation','supported']:np.testing.assert_array_equal(a[k],b[k])
    def test_mask_does_not_reveal_absent_mixture_class(self):
        ref,labels=self.fixture();ref['beta'][labels=='A',0]=np.nan
        features=dict(ix=np.arange(256),imputation=np.full(256,.5,dtype=np.float32))
        def draw_weights(value):
            sim=run.CoverageRobustSimulator(ref,dict(sites=np.full((2,256),4)),labels,['A','B'],np.arange(16),features,4,'cpu',True)
            def weights(rng,n,available,K):return np.tile(value,(n,1)).astype(np.float32)
            with patch.object(run.train,'mixture_weights',weights):return sim.draw(32)
        xa,ya,na=draw_weights([1,0]);xb,yb,nb=draw_weights([0,1])
        torch.testing.assert_close(na,nb);self.assertTrue((na[:,0]==0).all())
        self.assertTrue(torch.isfinite(xa).all() and torch.isfinite(xb).all())
    def test_evaluation_still_uses_individual_heldout_profiles(self):
        ref,labels=self.fixture();features=dict(ix=np.arange(256),imputation=np.full(256,.5,dtype=np.float32))
        args=(ref,dict(sites=np.full((2,256),3)),labels,['A','B'],np.arange(16),features,8,'cpu',False)
        a=run.OriginalSimulator(*args).draw(16);b=run.CoverageRobustSimulator(*args).draw(16)
        for x,y in zip(a,b):torch.testing.assert_close(x,y)
    def test_checkpoint_and_epoch_counts(self):
        ref,labels=self.fixture();patient=dict(sites=np.full((2,256),4))
        with tempfile.TemporaryDirectory() as d,patch.object(run,'BASE',Path(d)),patch.object(run,'status'),patch.object(run,'SITE_WEIGHT',np.ones(256)):
            base=Path(d);(base/'inputs').mkdir()
            for n in ['references.npz','patients.npz','policy.json']:(base/'inputs'/n).write_text('fixture')
            args=argparse.Namespace(device='cpu',max_steps=2,batch_size=8)
            result=run.fit_model(ref,patient,'broad','coverage_flat',0,4,args)
            curve=pd.read_csv(result['folder']/'learning_curve.csv');self.assertEqual(int(curve.epoch.iloc[0]),1)
            self.assertEqual(int(curve.generated_training_mixtures.iloc[0]),16)
            self.assertEqual(int(curve.accepted_training_mixtures.iloc[0]),16)
            run.fit_model(ref,patient,'broad','coverage_flat',0,4,args)
            args.batch_size=16
            with self.assertRaisesRegex(ValueError,'identity changed'):run.fit_model(ref,patient,'broad','coverage_flat',0,4,args)
    def test_coordinate_unique_cpg_and_bin_boundary(self):
        class Lift:
            def convert_coordinate(self,chrom,pos):return [(chrom,pos,'+',1)]
        class Fa:
            def fetch(self,chrom):return 'AACG'+'A'*995+'CG'+'A'*20
        self.assertEqual(prep.map_anchor(Lift(),Fa(),'chr1',3,{}),('chr1',2))
        self.assertEqual(prep.map_anchor(Lift(),Fa(),'chr1',4,{}),('chr1',2))
        self.assertIsNone(prep.map_anchor(Lift(),Fa(),'chr1',1000,{}))
        class Multiple:
            def convert_coordinate(self,*a):return [('chr1',2,'+',1),('chr2',2,'+',1)]
        self.assertIsNone(prep.map_anchor(Multiple(),Fa(),'chr1',3,{}))
    def test_confusions_exclude_mixtures_and_keep_abstentions(self):
        rows=[]
        for i,(truth,pred,valid) in enumerate([([1,0],[.8,.2],True),([0,1],[.9,.1],False),([.5,.5],[.6,.4],True)]):
            for k,label in enumerate(['A','B']):rows.append(dict(task='fine',method='coverage_flat',fold=0,coverage_sample='fixture',replicate=i,
                cell_type=label,true_fraction=truth[k],predicted_fraction=pred[k],evaluable=valid))
        pure=report.pure_predictions(pd.DataFrame(rows));self.assertEqual(len(pure),2)
        self.assertEqual(pure.predicted_class.tolist(),['A','Not assessable'])
        counts=report.confusion_records(pure,'fixture');self.assertEqual(sum(r['count'] for r in counts),2)
        totals=pd.DataFrame(counts).groupby('true_class').row_percent.sum();np.testing.assert_allclose(totals,100)

if __name__=='__main__':unittest.main()
