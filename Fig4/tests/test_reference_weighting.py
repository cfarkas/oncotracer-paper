import importlib.util,sys,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
SCRIPTS=Path(__file__).resolve().parents[1]/'blood_menet/scripts'
sys.path.insert(0,str(SCRIPTS))
spec=importlib.util.spec_from_file_location('new_training',SCRIPTS/'40_retrain_reference_weighting.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

class ScientificContracts(unittest.TestCase):
    def test_absent_loss_penalizes_all_absent_types_equally(self):
        truth=torch.tensor([[1.,0.,0.]])
        a=torch.tensor([[.7,.3,0.]],requires_grad=True)
        b=torch.tensor([[.7,0.,.3]],requires_grad=True)
        parents=torch.eye(3);mult=torch.ones(1,3)
        la=m.objective(a,truth,mult,'absence_penalty',parents)
        lb=m.objective(b,truth,mult,'absence_penalty',parents)
        self.assertAlmostEqual(la.item(),lb.item())
        self.assertGreater(la.item(),m.objective(a,truth,mult,'added_reference',parents).item())
        la.backward();self.assertTrue(torch.isfinite(a.grad).all())

    def test_parent_penalty_respects_lineage_aggregation(self):
        truth=torch.tensor([[1.,0.,0.]])
        within=torch.tensor([[.7,.3,0.]])
        across=torch.tensor([[.7,0.,.3]])
        parent=torch.tensor([[1.,0.],[1.,0.],[0.,1.]])
        mult=torch.ones(1,3)
        self.assertGreater(m.objective(across,truth,mult,'parent_penalty',parent),m.objective(within,truth,mult,'parent_penalty',parent))

    def test_auxiliary_only_enters_broad_fit_not_validation_or_fine(self):
        original=dict(classes=['A'],train=np.array([0]),inner=np.array([1]),outer=np.array([0,1]),test=np.array([2]),ix=np.arange(101))
        ref=dict(role=np.array(['train']*3+['auxiliary_broad_only']),group=np.array(['s0','s1','s2','new']),
                 broad=np.array(['A']*4),fine=np.array(['A','A','A','']))
        with patch.object(m.API,'partition',side_effect=lambda *a,**k:dict(original)),patch.object(m.fits,'reference_statistics',return_value=dict(A=np.full((101,1),.1),supported=np.array([True]))):
            broad=m.partition({},ref,'broad',0);fine=m.partition({},ref,'fine',0)
        self.assertEqual(broad['train'].tolist(),[0,3]);self.assertEqual(broad['inner'].tolist(),[1]);self.assertEqual(broad['test'].tolist(),[2])
        self.assertEqual(fine['train'].tolist(),[0])

if __name__=='__main__':unittest.main()
