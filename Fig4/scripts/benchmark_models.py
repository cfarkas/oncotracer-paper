"""Explicit numerical baselines; native Nanomix and published R adapters."""
import importlib.util
import numpy as np
from scipy.optimize import nnls,lsq_linear,minimize
from benchmark_common import ROOT
spec=importlib.util.spec_from_file_location('figure4_nanomix',ROOT/'scripts/model.py');native=importlib.util.module_from_spec(spec);spec.loader.exec_module(native)
METHODS={'Nanomix_LLSE':'count_likelihood','NNLS':'least_squares','BVLS':'least_squares','Ridge_nonnegative':'regularized_regression',
 'EpiDISH_RPC':'robust_regression','EpiDISH_CP':'least_squares','EpiDISH_CBS':'support_vector_regression','FARDEEP':'trimmed_regression','MethylResolver_LTS075':'trimmed_regression'}
PYTHON_METHODS=['Nanomix_LLSE','NNLS','BVLS','Ridge_nonnegative']
R_METHODS=['EpiDISH_RPC','EpiDISH_CP','EpiDISH_CBS','FARDEEP','MethylResolver_LTS075']
def fit(method,A,m,n,warm=None):
 good=np.asarray(n)>0;a=np.asarray(A)[good];m=np.asarray(m)[good];n=np.asarray(n)[good]
 if len(a)<a.shape[1]+2 or np.linalg.matrix_rank(a[:,1:]-a[:,:1])<a.shape[1]-1:raise ValueError('Insufficient observed reference contrasts')
 y=m/n
 if method=='Nanomix_LLSE':
  f=native.fit_counts(a,m,n,warm=warm,multistart=warm is None)
  if f is None or not f['converged']:raise ValueError('Nanomix optimizer did not converge')
  return np.asarray(f['fractions'])
 if method=='NNLS':w=nnls(a,y,maxiter=50*a.shape[1])[0]
 elif method=='BVLS':
  result=lsq_linear(a,y,bounds=(0,1),method='bvls',tol=1e-10,max_iter=500)
  if not result.success:raise ValueError('BVLS failed to converge')
  w=result.x
 elif method=='Ridge_nonnegative':
  # Fixed penalty is an explicitly labelled baseline, not an optimally tuned model.
  penalty=.01*len(a);w=nnls(np.vstack([a,np.sqrt(penalty)*np.eye(a.shape[1])]),np.r_[y,np.zeros(a.shape[1])],maxiter=50*a.shape[1])[0]
 else:raise ValueError('Unknown Python method '+method)
 if not np.isfinite(w).all() or w.sum()<=0:raise ValueError('No finite positive mixture')
 return w/w.sum()
