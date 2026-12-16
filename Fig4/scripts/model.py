"""Nanomix binomial mixture likelihood, with explicit numerical convergence checks.

The normal-reference mixtures are DNA contributions, not malignant-cell fractions.
The objective is convex on the simplex. The analytic gradient and deterministic
starts avoid the upstream parallel-start queue bug; native likelihood/NNLS are
used directly for independent numerical parity checks.
"""
import numpy as np
import collections
from scipy.optimize import minimize
from scipy.special import xlogy, xlog1py
from scipy.stats import binom
from nanomix.models import fit_nnls as native_nnls, log_likelihood_sequencing_with_errors as native_ll

class Data:
    def __init__(self,A,m,n):
        self.A=np.asarray(A,float);self.m=np.asarray(m,float);self.t=np.asarray(n,float);self.K=self.A.shape[1];self.x_hat=self.m/self.t
    def get_x(self,sigma,p01,p11):return self.A@(sigma*p11)+(1-self.A)@(sigma*p01)

def objective_gradient(w,A,m,n,error=0.):
    p=np.clip(error+(1-2*error)*(A@w),1e-12,1-1e-12);scale=n.sum()
    loss=-(xlogy(m,p)+xlog1py(n-m,-p)).sum()/scale
    grad=(1-2*error)*A.T@((n*p-m)/(p*(1-p)))/scale
    return float(loss),grad

def fit_counts(A,m,n,error=0.,warm=None,multistart=True):
    A=np.asarray(A,float);m=np.asarray(m,float);n=np.asarray(n,float)
    if not (0<=error<.5) or np.any(n<0) or np.any(m<0) or np.any(m>n):raise ValueError('Invalid count/error input')
    if not np.isfinite(A).all() or np.any((A<0)|(A>1)):raise ValueError('Invalid reference beta matrix')
    keep=n>0;A=A[keep];m=m[keep];n=n[keep];K=A.shape[1]
    if not len(n):return None
    contrast=A[:,:-1]-A[:,-1:];sing=np.linalg.svd(contrast*np.sqrt(n[:,None]/n.sum()),compute_uv=False)
    rank=int(np.linalg.matrix_rank(contrast));condition=float(sing[0]/sing[-1]) if len(sing)==K-1 and sing[-1]>1e-12 else None
    data=Data(A,m,n);nnls=native_nnls(data)
    if not np.isfinite(nnls).all():raise ValueError('Native NNLS returned nonfinite weights')
    starts=[np.asarray(warm,float)] if warm is not None else [np.full(K,1/K)]
    if multistart:starts.append(nnls)
    results=[]
    for start in starts:
        opt=minimize(objective_gradient,start,args=(A,m,n,error),jac=True,method='SLSQP',bounds=[(0.,1.)]*K,
            constraints=[dict(type='eq',fun=lambda w:np.sum(w)-1,jac=lambda w:np.ones_like(w))],
            options={'maxiter':500,'ftol':1e-11})
        if opt.success and np.isfinite(opt.fun) and abs(opt.x.sum()-1)<1e-7:results.append(opt)
    if not results:
        if not multistart:return fit_counts(A,m,n,error,warm=None,multistart=True)
        raise RuntimeError('Mixture optimization failed convergence')
    best=min(results,key=lambda x:x.fun);w=np.clip(best.x,0,1);w/=w.sum();p=np.clip(error+(1-2*error)*(A@w),1e-12,1-1e-12)
    saturated=(xlogy(m,m/n)+xlog1py(n-m,-m/n)).sum()
    deviance=2*(saturated+(best.fun*n.sum()))
    return dict(fractions=w,nnls=nnls,negative_log_likelihood_per_call=float(best.fun),log_likelihood=float(binom.logpmf(m,n,p).sum()),
        contrast_rank=rank,required_rank=K-1,condition_number=condition,
        weighted_RMSE=float(np.sqrt(np.average((m/n-p)**2,weights=n))),deviance=float(max(0,deviance)),
        converged=True,successful_starts=len(results),iterations=int(best.nit),
        start_objective_range=float(np.ptp([r.fun for r in results])))

def native_parity(A,m,n,w,error=0.):
    keep=np.asarray(n)>0;data=Data(np.asarray(A)[keep],np.asarray(m)[keep],np.asarray(n)[keep])
    native=float(native_ll(data,np.asarray(w),error,1-error));p=error+(1-2*error)*(data.A@w)
    local=float(binom.logpmf(data.m,data.t,np.clip(p,0,1)).sum())
    if not np.isfinite(native) or abs(local-native)>1e-6:raise ValueError('Native Nanomix likelihood parity failed')
    return dict(native_log_likelihood=native,local_log_likelihood=local,absolute_difference=abs(local-native))

def aggregate(z,n_markers,threshold=80,weights=None):
    factor=1 if weights is None else weights[z['read_idx']]
    n=np.bincount(z['marker_idx'],weights=z['n'+str(threshold)]*factor,minlength=n_markers)
    m=np.bincount(z['marker_idx'],weights=z['m'+str(threshold)]*factor,minlength=n_markers)
    return m,n

def serializable(result):
    if result is None:return None
    return {k:v.tolist() if isinstance(v,np.ndarray) else v for k,v in result.items()}

def canonical_reads(z):
    """Order whole molecules by observed signatures, independent of stream order."""
    signatures=collections.defaultdict(list)
    for r,j,n,m in zip(z["read_idx"],z["marker_idx"],z["n80"],z["m80"]):
        if n>0:signatures[int(r)].append((int(j),int(n),int(m)))
    return np.array(sorted(signatures,key=lambda r:tuple(sorted(signatures[r]))),dtype=int)
