"""Training-reference summaries and constrained methylation mixture fits.

No clinical diagnoses, test donors or test methylation values enter refitting.
The reliability weight is a fixed inverse within-class biological variance,
regularized by a training-selected variance floor. It is not clinical uncertainty.
"""
import numpy as np
from scipy.optimize import nnls, minimize

CONFIGS = {
    "refit_NNLS": dict(simplex=False, cap=20, variance_floor=None, signature="A"),
    "refit_simplex": dict(simplex=True, cap=20, variance_floor=None, signature="A"),
    "reliability_NNLS": dict(simplex=False, cap=20, variance_floor=.01, signature="A"),
    "reliability_simplex": dict(simplex=True, cap=20, variance_floor=.01, signature="A"),
    "median_simplex": dict(simplex=True, cap=20, variance_floor=None, signature="median"),
}
for constrained in [False, True]:
    label = "simplex" if constrained else "NNLS"
    for cap in [5, 100]:
        CONFIGS[f"{label}_cap{cap}"] = dict(simplex=constrained,cap=cap,variance_floor=None,signature="A")
    for floor in [.0025, .04]:
        CONFIGS[f"reliability_{label}_variance{floor:g}"] = dict(simplex=constrained,cap=20,variance_floor=floor,signature="A")
RECIPES = list(CONFIGS)
FIXED_COMPARATORS = ["refit_NNLS", "refit_simplex", "reliability_NNLS", "reliability_simplex", "median_simplex"]


def reference_statistics(ref, labels, classes, groups, ix):
    selected = np.asarray(ref["beta"][:, ix], dtype=float)
    means, medians, dispersions, counts = [], [], [], []
    for cell in classes:
        ids = groups[labels[groups] == cell]
        sm, sd, sv = [], [], []
        for study in sorted(set(ref["study"][ids])):
            values = selected[ids[ref["study"][ids] == study]]
            count = np.isfinite(values).sum(0)
            mean = np.divide(np.nansum(values, axis=0), count,
                             out=np.full(len(ix), np.nan), where=count > 0)
            # All-missing values remain missing, never zero-filled signatures.
            median = np.full(len(ix), np.nan)
            good = count > 0
            if good.any(): median[good] = np.nanmedian(values[:, good], axis=0)
            centered = np.where(np.isfinite(values), values - mean, 0)
            var = np.divide((centered**2).sum(0), count-1,
                            out=np.full(len(ix), np.nan), where=count > 1)
            sm.append(mean); sd.append(median); sv.append(var)
        if not sm:
            means.append(np.full(len(ix), np.nan));medians.append(np.full(len(ix), np.nan))
            dispersions.append(np.full(len(ix), np.nan));counts.append(np.zeros(len(ix), int))
            continue
        sm, sd, sv = map(np.asarray, (sm, sd, sv))
        count = np.isfinite(sm).sum(0)
        mean = np.divide(np.nansum(sm, axis=0), count,
                         out=np.full(len(ix), np.nan), where=count > 0)
        median = np.full(len(ix), np.nan);good = count > 0
        if good.any():median[good] = np.nanmedian(sd[:,good], axis=0)
        within_count = np.isfinite(sv).sum(0)
        within = np.divide(np.nansum(sv, axis=0), within_count,
                           out=np.full(len(ix), np.nan), where=within_count > 0)
        between = np.divide(np.nansum((sm-mean)**2, axis=0), count-1,
                            out=np.full(len(ix), np.nan), where=count > 1)
        # Borrow a training-derived dispersion floor when replication is absent.
        within_prior = float(np.nanmedian(within)) if np.isfinite(within).any() else .01
        between_prior = float(np.nanmedian(between)) if np.isfinite(between).any() else .01
        dispersion = np.where(np.isfinite(within),within,within_prior) + np.where(np.isfinite(between),between,between_prior)
        means.append(mean);medians.append(median);dispersions.append(dispersion);counts.append(count)
    mean=np.asarray(means).T;median=np.asarray(medians).T;variance=np.asarray(dispersions).T
    supported=np.isfinite(mean).any(0)
    var=np.mean(variance[:,supported],axis=1)
    reliability=1/(.01+var)
    reliability=np.where(np.isfinite(reliability),reliability,1.)
    reliability/=np.median(reliability)
    return dict(A=mean, median=median, reliability=reliability, variance=var,
                supported=supported, studies_per_marker=np.asarray(counts).T)


def simplex_fit(A, x, weights, initial=None):
    den=weights.sum()
    H=A.T@(weights[:,None]*A)/den
    b=A.T@(weights*x)/den
    K=A.shape[1]
    if initial is None:initial=np.full(K,1/K)
    result=minimize(lambda p: .5*p@H@p-b@p,initial,jac=lambda p:H@p-b,
                    method="SLSQP",bounds=[(0.,1.)]*K,
                    constraints=[dict(type="eq",fun=lambda p:p.sum()-1.,jac=lambda p:np.ones(K))],
                    options=dict(ftol=1e-11,maxiter=500))
    if not result.success or result.x.min() < -1e-8 or abs(result.x.sum()-1)>1e-7:
        return None
    p=np.maximum(result.x,0);p/=p.sum()
    grad=H@p-b
    # KKT: active gradients equal, inactive gradients no smaller.
    active=p>1e-6
    lagrange=grad[active].mean()
    residual=max(float(np.max(np.abs(grad[active]-lagrange))),
                 float(np.max(np.maximum(lagrange-grad[~active],0))) if (~active).any() else 0)
    if residual>2e-5:return None
    return p


def fit(stats, x, n, recipe):
    config=CONFIGS[recipe]
    A=stats[config["signature"]]
    supported=np.asarray(stats["supported"],bool)
    valid=(n>0)&np.isfinite(x)&np.isfinite(A[:,supported]).all(1)
    regions=int(valid.sum());sites=int(n[valid].sum())
    if regions<50 or sites<100:return None,regions,sites
    X=A[valid][:,supported];y=x[valid].astype(float)
    w=np.minimum(n[valid],config["cap"]).astype(float)
    if config["variance_floor"] is not None:
        reliability=1/(config["variance_floor"]+stats["variance"])
        reliability/=np.median(reliability)
        w*=reliability[valid]
    try:
        coefficients=nnls(X*np.sqrt(w)[:,None],y*np.sqrt(w),maxiter=10000)[0]
    except RuntimeError:return None,regions,sites
    initial=coefficients/coefficients.sum() if coefficients.sum()>0 else np.full(X.shape[1],1/X.shape[1])
    if config["simplex"]:
        p=simplex_fit(X,y,w,initial)
    else:p=initial if coefficients.sum()>0 else None
    if p is None:return None,regions,sites
    result=np.zeros(len(supported));result[supported]=p
    return result,regions,sites
