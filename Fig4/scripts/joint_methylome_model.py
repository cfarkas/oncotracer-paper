"""Regularized shared-reference EM with exact Nanomix parent constraints.

Prior strengths are regularization parameters, never invented reference counts.
Missing sample/CpG observations contribute no likelihood. Evaluation is performed
separately, with entire patients and chromosomes held out by the runner.
"""
import numpy as np
from scipy.optimize import minimize


def normalize_within(values, parents, groups):
    values=np.asarray(values,dtype=float).copy();parents=np.asarray(parents,float)
    groups=np.asarray(groups,int)
    if values.ndim==1:values=values[None,:];parents=parents[None,:];squeeze=True
    else:squeeze=False
    for g in range(parents.shape[1]):
        ix=np.flatnonzero(groups==g)
        if not len(ix):raise ValueError('Parent without reference children')
        v=np.maximum(values[:,ix],0);total=v.sum(axis=1)
        v=np.divide(v,total[:,None],out=np.full(v.shape,1/len(ix)),where=total[:,None]>0)
        values[:,ix]=parents[:,g,None]*v
    return values[0] if squeeze else values


def log_likelihood(M,N,A,W):
    q=np.clip(np.asarray(W)@np.asarray(A).T,1e-10,1-1e-10)
    return M*np.log(q)+(N-M)*np.log1p(-q)


def fixed_fit(A,m,n,parent,groups,start=None):
    """Convex constrained likelihood, optimized independently for one library."""
    groups=np.asarray(groups,int);parent=np.asarray(parent,float)
    if n.sum()<=0:raise ValueError('No observed calls for composition fitting')
    keep=np.flatnonzero(parent[groups]>1e-12);active=np.unique(groups[keep])
    C=np.stack([(groups[keep]==g).astype(float) for g in active])
    target=parent[active];obs=n>0;a=A[obs][:,keep];mm=m[obs];nn=n[obs]
    start=normalize_within(np.ones(A.shape[1]) if start is None else start,parent,groups)[keep]
    def fg(w):
        q=np.clip(a@w,1e-10,1-1e-10)
        return -float(np.sum(mm*np.log(q)+(nn-mm)*np.log1p(-q))/nn.sum()),a.T@((nn*q-mm)/(q*(1-q)))/nn.sum()
    res=minimize(fg,start,jac=True,method='SLSQP',bounds=[(0,float(parent[groups[i]])) for i in keep],constraints={'type':'eq','fun':lambda w:C@w-target,'jac':lambda w:C},options={'maxiter':1500,'ftol':1e-11})
    if not res.success or not np.isfinite(res.fun):raise ValueError('Constrained fraction fit failed: '+res.message)
    out=np.zeros(A.shape[1]);out[keep]=np.maximum(res.x,0)
    out=normalize_within(out,parent,groups)
    return out


def patient_weights(N,patients,cap=3.):
    patients=np.asarray(patients);unique=np.unique(patients)
    totals={p:float(N[patients==p].sum()) for p in unique}
    med=np.median([v for v in totals.values() if v>0])
    return np.array([min(1.,cap*med/max(totals[p],1.)) for p in patients])


def fit_joint(M,N,A0,parents,groups,strength=25.,patients=None,min_patients=2,max_shift=.15,cap=3.,max_iter=2500,rtol=1e-8,parameter_tol=2e-6,start=None):
    M=np.asarray(M,float);N=np.asarray(N,float);A0=np.asarray(A0,float);parents=np.asarray(parents,float);groups=np.asarray(groups,int)
    if M.ndim!=2 or M.shape!=N.shape or M.shape[1]!=A0.shape[0]:raise ValueError('Incompatible count/reference shapes')
    if np.any(M<0) or np.any(M>N) or not np.isfinite(M).all() or not np.isfinite(N).all():raise ValueError('Invalid actual methylation counts')
    if not np.allclose(parents.sum(axis=1),1,atol=1e-8) or np.any(parents<0):raise ValueError('Invalid Nanomix parents')
    patients=np.array(patients if patients is not None else [str(i) for i in range(len(M))])
    support=np.sum(np.stack([np.any(N[patients==p]>0,axis=0) for p in np.unique(patients)]),axis=0)
    adapt=support>=min_patients
    weights=patient_weights(N,patients,cap);m=M*weights[:,None];n=N*weights[:,None]
    W=normalize_within(np.ones((len(M),len(groups))) if start is None else start,parents,groups)
    A=A0.copy();lower=np.maximum(1e-8,A0-max_shift);upper=np.minimum(1-1e-8,A0+max_shift)
    def objective(a,w):
        aa=np.clip(a,1e-10,1-1e-10)
        # Subtract reference-only value: this is a nonnegative KL penalty.
        aa0=np.clip(A0,1e-10,1-1e-10)
        kl=A0*np.log(aa0/aa)+(1-A0)*np.log((1-aa0)/(1-aa))
        return float(-log_likelihood(m,n,a,w).sum()+strength*kl.sum())
    old=objective(A,W);initial=old;trace=[old];converged=False;step_w=step_a=float('inf')
    for iteration in range(1,max_iter+1):
        q=np.clip(W@A.T,1e-10,1-1e-10)
        rm=m/q;ru=(n-m)/(1-q)
        expected_w=W*(rm@A+ru@(1-A))
        expected_m=A*(rm.T@W);expected_u=(1-A)*(ru.T@W)
        newW=normalize_within(expected_w,parents,groups)
        newA=(expected_m+strength*A0)/(expected_m+expected_u+strength)
        newA=np.clip(newA,lower,upper);newA[~adapt]=A0[~adapt]
        value=objective(newA,newW)
        if value>old+max(1e-6,1e-10*abs(old)):raise ValueError('Penalized EM objective increased')
        step_w=float(np.max(abs(newW-W)));step_a=float(np.max(abs(newA-A)))
        rel=(old-value)/max(1.,abs(old));A,W=newA,newW;old=value
        if iteration%25==0:trace.append(value)
        if rel<rtol and max(step_w,step_a)<parameter_tol:converged=True;break
        # Periodic exact convex updates avoid slow EM movement near boundaries.
        if iteration%50==0:
            optW=np.stack([fixed_fit(A,M[i],N[i],parents[i],groups,W[i]) for i in range(len(M))])
            optvalue=objective(A,optW)
            if optvalue<=old+1e-6:W=optW;old=optvalue
    # Check fractions against the convex optimum at the final adapted reference.
    optW=np.stack([fixed_fit(A,M[i],N[i],parents[i],groups,W[i]) for i in range(len(M))])
    gap=float(np.max(abs(optW-W)));W=optW
    final=objective(A,W)
    if not converged and max(step_a,gap)<2e-5:converged=True
    return dict(A=A,W=W,converged=converged,iterations=iteration,objective=final,initial_objective=initial,objective_trace=np.array(trace+[final]),last_reference_step=step_a,last_fraction_step=step_w,final_fraction_optimum_gap=gap,adapted_markers=int(adapt.sum()),reference_maximum_shift=float(np.max(abs(A-A0))),patient_weights=weights,marker_patient_support=support)


def exact_signflip_p(values):
    values=np.asarray(values,float)
    if not len(values):return 1.
    observed=float(values.mean())
    if observed<=0:return 1.
    if len(values)>20:raise ValueError('Exact test limited to 20 independent patients')
    ids=np.arange(2**len(values),dtype=np.uint32)[:,None]
    signs=2*((ids>>np.arange(len(values)))&1).astype(float)-1
    return float(np.mean((signs@values)/len(values)>=observed-1e-15))
