"""Fit convex blood ensembles using only the designated calibration partition."""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
PROTOCOL = json.loads((HERE / 'ensemble_protocol.json').read_text())
CANDIDATES = PROTOCOL['candidates']
COMPONENTS = PROTOCOL['components']
from reference_refit import calibration_dir
CACHE = calibration_dir(HERE / 'predictions/ensemble_calibration')

LABELS = {
    'weighted_pair':'Encoder + Bayesian',
    'weighted_brm_nnls':'Bayesian + NNLS',
    'weighted_brm_vae':'Bayesian + VAE',
    'weighted_ed_brm_nnls':'Encoder + Bayesian + NNLS',
    'weighted_ed_brm_vae':'Encoder + Bayesian + VAE',
    'weighted_brm_nnls_vae':'Bayesian + NNLS + VAE',
    'balanced_consensus':'Four-way equal',
    'weighted_consensus':'Four-way fitted',
    'shrunk_consensus':'Four-way midpoint',
}


def blend(predictions, weights):
    """A positive-weight component must provide a complete composition for each sample."""
    if any(not np.isfinite(v) or v < 0 for v in weights.values()) or not np.isclose(sum(weights.values()), 1):
        raise ValueError('Expected finite nonnegative ensemble weights summing to one')
    active = [(float(w), np.asarray(predictions[m],float)) for m,w in weights.items() if w > 0]
    template = active[0][1]
    if template.ndim != 2 or any(p.shape != template.shape for _,p in active):
        raise ValueError('Mismatched component dimensions')
    valid = np.logical_and.reduce([np.isfinite(p).all(1) for _,p in active])
    if any((p[valid] < -1e-8).any() or not np.allclose(p[valid].sum(1),1,atol=2e-5) for _,p in active):
        raise ValueError('Invalid component composition')
    result = np.full_like(template,np.nan)
    result[valid] = sum(w*p[valid] for w,p in active)
    return result


def tv_weights(predictions, truth):
    """Solve the exact L1 simplex problem in its dual with one constraint per model."""
    matrix = np.stack(predictions, axis=-1).reshape(-1,len(predictions)).astype(float)
    target = np.asarray(truth,float).ravel()
    # Center on the first component. Identical predictions add a constant to every feasible objective.
    centered = matrix - matrix[:,:1]
    target = target - matrix[:,0]
    informative = np.any(centered != 0,axis=1)
    M,y = centered[informative],target[informative]
    if not len(y):
        return np.full(len(predictions), 1/len(predictions))
    constraints = np.column_stack((-M.T,np.ones(len(predictions))))
    solution = linprog(np.r_[y,-1.], A_ub=constraints, b_ub=np.zeros(len(predictions)),
                       bounds=[(-1.,1.)]*len(y)+[(None,None)], method='highs')
    if not solution.success:
        raise RuntimeError(solution.message)
    weights = np.maximum(-solution.ineqlin.marginals,0)
    weights[weights < 1.e-10] = 0
    weights /= weights.sum()
    if not np.isclose(np.abs(M @ weights-y).sum(),-solution.fun,atol=2.e-5,rtol=1.e-8):
        raise ValueError('Blood ensemble weights do not reproduce the linear-program optimum')
    return weights


@lru_cache(maxsize=8)
def fitted(part, calibration=None):
    if part not in ('outer_fold1','outer_fold2','outer_fold3','final'):
        raise ValueError('Unknown calibration partition '+part)
    folder = CACHE if calibration is None else calibration
    with np.load(folder/(part+'.npz')) as archive:
        preds = {m:archive['pred_'+m] for m in COMPONENTS}
        truth = archive['y']
    valid = np.logical_and.reduce([np.isfinite(p).all(1) for p in preds.values()])
    if not valid.any():
        raise ValueError('No assessable calibration mixtures')
    fits = {}
    for name,members in CANDIDATES.items():
        if name == 'balanced_consensus':
            values = np.full(len(members),1/len(members))
        elif name == 'shrunk_consensus':
            values = [(fits['balanced_consensus'][m]+fits['weighted_consensus'][m])/2 for m in members]
        else:
            values = tv_weights([preds[m][valid] for m in members],truth[valid])
        fits[name] = dict(zip(members,map(float,values)))
    return fits, int(valid.sum())


def add_blends(pred, part, calibration=None):
    fits, _ = fitted(part) if calibration is None else fitted(part, calibration)
    for name,w in fits.items():
        pred[name] = blend(pred,w)
