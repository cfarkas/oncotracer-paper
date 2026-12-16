import sys
import unittest
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import minimize
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'blood_menet/scripts'))
import hybrid_methylation_models as m

class HybridMethylationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.rng=np.random.default_rng(417)
        self.A=self.rng.uniform(.05,.95,(80,4)).astype(np.float32)

    def test_tape_starts_with_real_reference_and_valid_compositions(self):
        net=m.MethylationTAPE(self.A).eval()
        np.testing.assert_allclose(net.sigmatrix().detach().numpy(),self.A.T,atol=1e-7)
        x=torch.tensor(self.rng.uniform(0,1,(3,80)),dtype=torch.float32)
        n=torch.full_like(x,3)
        recon,p,sig=net(x,n)
        self.assertTrue(torch.all((p>=0)&(p<=1)))
        torch.testing.assert_close(p.sum(1),torch.ones(3))
        self.assertTrue(torch.all((recon>=0)&(recon<=1)))

    def test_missing_beta_values_are_not_observations(self):
        x=torch.rand(2,80);n=torch.ones_like(x);n[:,:20]=0
        changed=x.clone();changed[:,:20]=float('nan')
        torch.testing.assert_close(m.input_channels(x,n),m.input_channels(changed,n))
        torch.testing.assert_close(m.reconstruction_loss(torch.zeros_like(x),x,n),
                                   m.reconstruction_loss(torch.zeros_like(x),changed,n))
        net=m.NeuralWeightedNNLS(self.A,np.full(80,.02),np.ones_like(self.A)).eval()
        w,_=net.weights(changed,n)
        self.assertTrue(torch.isfinite(w).all())
        self.assertTrue((w[:,:20]==0).all())

    def test_qp_matches_independent_scipy_solution_and_kkt(self):
        A=torch.tensor(self.A,dtype=torch.float64)
        x=torch.tensor(LocalContactc6196780dc96db6a([.1,.2,.3,.4])+self.rng.normal(0,.025,80),dtype=torch.float64)[None]
        weights=torch.tensor(self.rng.uniform(.1,4,(1,80)),dtype=torch.float64)
        p=m.simplex_qp(A,x,weights)
        H,b=m.qp_components(A,x,weights);H=H[0].numpy();b=b[0].numpy()
        fit=minimize(lambda y:.5*y@H@y-b@y,np.full(4,.25),jac=lambda y:H@y-b,
                     bounds=[(0,1)]*4,constraints=[{'type':'eq','fun':lambda y:y.sum()-1,'jac':lambda y:np.ones(4)}],
                     method='SLSQP',options={'ftol':1e-13,'maxiter':500})
        self.assertTrue(fit.success)
        np.testing.assert_allclose(p.numpy()[0],fit.x,atol=2e-5)
        self.assertLess(float(m.kkt_residual(A,x,weights,p).max()),2e-6)

    def test_weight_gradient_agrees_with_finite_difference(self):
        A=torch.tensor(self.A,dtype=torch.float64)
        x=torch.tensor(LocalContactc6196780dc96db6a([.1,.2,.3,.4])+self.rng.normal(0,.04,80),dtype=torch.float64)[None]
        logits=torch.zeros((1,80),dtype=torch.float64,requires_grad=True)
        loss=m.simplex_qp(A,x,logits.exp())[0,0]
        loss.backward();analytic=logits.grad[0,7].item()
        epsilon=1e-4
        plus=logits.detach().clone();plus[0,7]+=epsilon
        minus=logits.detach().clone();minus[0,7]-=epsilon
        estimate=(m.simplex_qp(A,x,plus.exp())[0,0]-m.simplex_qp(A,x,minus.exp())[0,0])/(2*epsilon)
        self.assertAlmostEqual(analytic,float(estimate),delta=2e-5)

    def test_zero_network_correction_recovers_static_weights(self):
        net=m.NeuralWeightedNNLS(self.A,np.full(80,.02),np.ones_like(self.A))
        x=torch.rand(2,80);n=torch.full_like(x,5)
        actual,factor=net.weights(x,n)
        expected,_=net.weights(x,n,False)
        torch.testing.assert_close(factor,torch.ones_like(factor))
        torch.testing.assert_close(actual,expected)
        with torch.no_grad():net.region_logits.fill_(100)
        _,factor=net.weights(x,n)
        self.assertLessEqual(float(factor.max()),4.00001)

    def test_zero_step_tape_adaptation_preserves_prediction(self):
        net=m.MethylationTAPE(self.A).eval()
        x=self.rng.uniform(0,1,(3,80)).astype(np.float32);n=np.ones_like(x)*4
        before,_=m.predict(net,x,n,'cpu')
        after,history=m.adapt_tape(net,x,n,'cpu',0,9)
        np.testing.assert_allclose(before,after,atol=1e-7)
        self.assertEqual(history,[])

if __name__=='__main__':unittest.main()
