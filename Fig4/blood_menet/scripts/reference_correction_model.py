# SPDX-License-Identifier: GPL-3.0-only
"""Study-specific reference prototypes and conservative evidence screening.

This is a methylation mixture model, not published BLEND-M or a neural retraining.
Study prototypes retain reference variability; missing prototype entries borrow
only the training-class mean. Nuisance corrections and marker filters are
comparators. No patient diagnosis or external validation value enters fitting.
"""
import warnings
import numpy as np
from scipy.optimize import minimize
from nnls_refit_model import reference_statistics

CANDIDATES = ['study_mean_simplex', 'offset', 'affine', 'study_dictionary',
              'hypo_markers', 'gap_weights']


def build_reference(ref, labels, classes, ids, ix):
    s = reference_statistics(ref, labels, classes, ids, ix)
    X = np.asarray(ref['beta'][:, ix], float)
    prototypes, cell_index, studies, borrowed, profile_counts = [], [], [], [], []
    for k, cell in enumerate(classes):
        for study in sorted(set(ref['study'][ids[labels[ids] == cell]])):
            selected = ids[(labels[ids] == cell) & (ref['study'][ids] == study)]
            b = X[selected]; n = np.isfinite(b).sum(0)
            mean = np.divide(np.nansum(b, 0), n, out=s['A'][:, k].copy(), where=n > 0)
            prototypes.append(mean); cell_index.append(k); studies.append(study)
            borrowed.append(n == 0); profile_counts.append(len(selected))
    # Conservative, minimum-versus-maximum hypomethylation gap, restricted to
    # observed training profiles. It is not a reimplementation of EpiDISH GSS.
    gap = np.zeros(len(ix))
    for cell in classes:
        a = X[ids[labels[ids] == cell]]; b = X[ids[labels[ids] != cell]]
        if not len(a) or not len(b):
            continue
        observed = np.isfinite(a).all(0) & np.isfinite(b).all(0)
        g = np.min(b, 0) - np.max(a, 0)
        gap = np.maximum(gap, np.where(observed, g, 0))
    s.update(D=np.array(prototypes).T, prototype_class=np.array(cell_index),
             prototype_study=np.array(studies), prototype_borrowed=np.array(borrowed).T,
             prototype_profiles=np.array(profile_counts), gap=gap,
             ix=np.array(ix), classes=np.array(classes), fitting_ids=np.array(ids))
    return s


def fit(s, x, n, method='study_dictionary'):
    if method not in CANDIDATES:
        raise ValueError('Unknown reference correction: ' + method)
    supported = s['supported'].astype(bool)
    A = s['D'] if method == 'study_dictionary' else s['A'][:, supported]
    mask = (n > 0) & np.isfinite(x) & np.isfinite(A).all(1)
    if method == 'hypo_markers':
        mask &= s['gap'] > .02
    diagnostic = dict(regions=int(mask.sum()), CpGs=int(n[mask].sum()),
                      numerical_failure=False, kkt_residual=np.nan)
    missing = np.full(len(supported), np.nan)
    if diagnostic['regions'] < 50 or diagnostic['CpGs'] < 100:
        diagnostic['reason'] = 'insufficient_observed_evidence'
        return missing, diagnostic
    y = np.asarray(x[mask], float); A = A[mask]
    w = np.minimum(n[mask], 20) / (s['variance'][mask] + .0025)
    if method == 'gap_weights':
        w *= .1 + np.clip(s['gap'][mask], 0, .5)**2 * 36
    w /= w.sum(); K = A.shape[1]; offset = method in ('offset', 'affine')
    if offset:
        A = np.column_stack([A, np.ones(len(y))])
    H = A.T @ (w[:, None] * A); b = A.T @ (w * y)
    if offset:
        H[-1, -1] += .1
    initial = np.full(K, 1 / K)
    if offset:
        initial = np.r_[initial, 0.]
    constraint = np.r_[np.ones(K), 0.] if offset else np.ones(K)
    if method == 'affine':
        cons = [dict(type='ineq', fun=lambda p: constraint @ p - .8, jac=lambda p: constraint),
                dict(type='ineq', fun=lambda p: 1.2 - constraint @ p, jac=lambda p: -constraint)]
    else:
        cons = [dict(type='eq', fun=lambda p: constraint @ p - 1., jac=lambda p: constraint)]
    result = minimize(lambda p: .5 * p @ H @ p - b @ p, initial,
                      jac=lambda p: H @ p - b, method='SLSQP',
                      bounds=[(0., 1.2)] * K + ([(-.1, .1)] if offset else []),
                      constraints=cons, options=dict(ftol=1e-11, maxiter=1000))
    coefficients = result.x[:K]
    if not result.success or coefficients.min() < -1e-8:
        diagnostic.update(reason='numerical_failure', numerical_failure=True)
        return missing, diagnostic
    total = coefficients.sum()
    if ((method == 'affine' and not .8-1e-7 <= total <= 1.2+1e-7)
            or (method != 'affine' and abs(total - 1.) > 1e-7)):
        diagnostic.update(reason='numerical_failure', numerical_failure=True)
        return missing, diagnostic
    grad = H @ result.x - b
    active = coefficients > 1e-6
    if method != 'affine':
        lagrange = grad[:K][active].mean()
        residual = max(float(np.max(np.abs(grad[:K][active] - lagrange))),
                       float(np.max(np.maximum(lagrange - grad[:K][~active], 0))) if (~active).any() else 0.)
        if offset:
            q, g = result.x[-1], grad[-1]
            offset_residual = abs(g) if abs(q) < .1-1e-6 else (max(g, 0) if q > 0 else max(-g, 0))
            residual = max(residual, offset_residual)
        diagnostic['kkt_residual'] = residual
        if residual > 2e-5:
            diagnostic.update(reason='numerical_failure', numerical_failure=True)
            return missing, diagnostic
    else:
        # SLSQP stationarity for scale-constrained nonnegative coefficients.
        lagrange = grad[:K][active].mean()
        residual = max(float(np.max(np.abs(grad[:K][active] - lagrange))),
                       float(np.max(np.maximum(lagrange - grad[:K][~active], 0))) if (~active).any() else 0.)
        if .8+1e-6 < total < 1.2-1e-6:
            residual = max(residual, abs(lagrange))
        elif total <= .8+1e-6:
            residual = max(residual, max(-lagrange, 0))
        else:
            residual = max(residual, max(lagrange, 0))
        q, g = result.x[-1], grad[-1]
        residual = max(residual, abs(g) if abs(q) < .1-1e-6 else (max(g, 0) if q > 0 else max(-g, 0)))
        diagnostic['kkt_residual'] = residual
        if residual > 2e-5:
            diagnostic.update(reason='numerical_failure', numerical_failure=True)
            return missing, diagnostic
    p = coefficients.clip(0) / total
    output = np.zeros(len(supported))
    if method == 'study_dictionary':
        np.add.at(output, s['prototype_class'], p)
    else:
        output[supported] = p
    diagnostic.update(reason='', weighted_RMSE=float(np.sqrt(np.dot(w, (A @ result.x-y)**2))),
                      fitted_scale=float(total), fitted_offset=float(result.x[-1]) if offset else 0.)
    return output, diagnostic


def predict(s, data, method):
    results = [fit(s, x, n, method) for x, n in zip(data['x'], data['n'])]
    return np.stack([v[0] for v in results]), [v[1] for v in results]


def negative_threshold(values):
    """Exploratory 95th percentile of negative controls, never a clinical LoD."""
    values = np.asarray(values); values = values[np.isfinite(values)]
    return max(.05, float(np.quantile(values, .95, method='higher'))) if len(values) >= 30 else 1.


def hierarchical_display(broad, fine, broad_classes, fine_classes, parents, support, thresholds):
    """Conserve each broad allocation; unqualified subtype mass stays unresolved.

    NaN is missing evidence, never zero. Broad and raw fine estimates are retained
    elsewhere. This display is a screening layer, not a corrected biological truth.
    """
    rows = []
    for i, parent in enumerate(broad_classes):
        ids = [k for k, c in enumerate(fine_classes) if parents[c] == parent]
        denominator = np.sum(fine[ids]) if ids else 0.
        used = 0.
        if np.isfinite(broad[i]) and np.isfinite(denominator) and denominator > 0:
            for k in ids:
                cell = fine_classes[k]
                value = broad[i] * fine[k] / denominator
                if support.get(cell, False) and fine[k] > thresholds.get(cell, 1.):
                    rows.append(dict(parent=parent, cell_type=cell, fraction=float(value), status='development_screen_pass'))
                    used += value
        rows.append(dict(parent=parent, cell_type=parent + ': unresolved subtype',
                         fraction=float(max(0., broad[i] - used)) if np.isfinite(broad[i]) else np.nan,
                         status='unresolved'))
    return rows
