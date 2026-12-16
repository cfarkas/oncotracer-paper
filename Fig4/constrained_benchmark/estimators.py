"""Constrained comparisons, all fitted to the same depth-weighted least-squares data."""

import numpy as np
from numba import njit
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import nnls, lsq_linear
from pytntnn import tntnn

GRID = {
    "NNLS": ["NNLS"],
    "BVLS": ["BVLS"],
    "QP": ["QP"],
    "OLS_clipped": ["OLS_clipped"],
    "OLS_projected": ["OLS_projected"],
    "NMF": ["NMF_half", "NMF_full"],
    "CP": ["CP_half", "CP_full"],
}
PENALTIES = {}
for name in ("Lasso", "Ridge", "Elastic"):
    values = []
    for scale in (0.0001, 0.001, 0.01, 0.03, 0.1):
        for l1share in (1.0,) if name == "Lasso" else (0.0,) if name == "Ridge" else (0.25, 0.5, 0.75):
            key = f"{name}_{scale:g}_{l1share:g}"
            values.append(key)
            PENALTIES[key] = (scale * l1share, scale * (1 - l1share))
    GRID[name] = values
SOLVERS = ("FNNLS", "TNT", "PG", "Sequential")


def close(vec):
    total = vec.sum()
    return vec / total if np.isfinite(vec).all() and total > 1e-12 else np.full_like(vec, np.nan)


def projection(vec):
    descending = np.sort(vec)[::-1]
    cutoff = (np.cumsum(descending) - 1) / np.arange(1, len(vec) + 1)
    rho = np.nonzero(descending > cutoff)[0][-1]
    return np.maximum(vec - cutoff[rho], 0)


def simplex(q, b):
    n = len(b)
    x = np.eye(n)[np.argmax(b - 0.5 * q.diagonal())]
    active = x > 0
    for _ in range(6 * n + 10):
        ids = np.flatnonzero(active)
        gram = q[np.ix_(ids, ids)]
        sol = np.linalg.solve(gram, np.column_stack([b[ids], np.ones(len(ids))]))
        multiplier = (sol[:, 0].sum() - 1) / sol[:, 1].sum()
        z = np.zeros(n)
        z[ids] = sol[:, 0] - multiplier * sol[:, 1]
        negative = active & (z < -1e-11)
        if negative.any():
            ratio = x[negative] / (x[negative] - z[negative])
            x += np.min(ratio) * (z - x)
            remove = active & (x < 1e-11)
            x[remove] = 0
            active[remove] = False
            continue
        x = np.maximum(z, 0)
        residual = b - q @ x - multiplier
        if active.all() or np.max(residual[~active]) <= 1e-10:
            return close(x)
        active[np.argmax(np.where(active, -np.inf, residual))] = True
    raise ArithmeticError("simplex active-set did not converge")


def fast_nnls(q, b):
    x = np.zeros_like(b)
    active = x > 0
    for _ in range(8 * len(b) + 20):
        grad = b - q @ x
        if active.all() or np.max(grad[~active]) <= 1e-11:
            return x
        active[np.argmax(np.where(active, -np.inf, grad))] = True
        while active.any():
            ids = np.flatnonzero(active)
            z = np.zeros_like(x)
            z[ids] = np.linalg.solve(q[np.ix_(ids, ids)], b[ids])
            if (z[ids] > 0).all():
                x = z
                break
            bad = active & (z <= 0)
            ratio = np.divide(x[bad], x[bad] - z[bad], out=np.zeros(bad.sum()), where=x[bad] != z[bad])
            x += ratio.min() * (z - x)
            gone = active & (x <= 1e-12)
            x[gone] = 0
            active[gone] = False
    raise ArithmeticError("FNNLS active-set did not converge")


@njit
def projected(q, b, lip):
    x = np.zeros(len(b))
    v = x.copy()
    t = 1.0
    for step in range(40000):
        nx = np.maximum(0.0, v - (q @ v - b) / lip)
        if step % 10 == 0 and np.max(np.abs(nx - np.maximum(0.0, nx - (q @ nx - b)))) < 1e-10:
            return nx
        nt = (1 + np.sqrt(1 + 4 * t * t)) / 2
        v = nx + ((t - 1) / nt) * (nx - x)
        if np.dot(v - nx, nx - x) < 0:
            v = nx.copy()
            nt = 1.0
        x = nx
        t = nt
    return x


@njit
def sequential(q, b):
    x = np.zeros(len(b))
    g = -b.copy()
    for it in range(40000):
        for j in range(len(b)):
            z = max(x[j] - g[j] / q[j, j], 0.0)
            delta = z - x[j]
            if delta != 0:
                x[j] = z
                g += delta * q[j]
        if it % 8 == 0 and np.max(np.abs(x - np.maximum(0.0, x - g))) < 1e-10:
            return x
    return x


def normal_matrix(design, weights, beta):
    a = np.ascontiguousarray(design, dtype=float)
    w = np.atleast_2d(weights).astype(float)
    sums = w.sum(1)
    w = np.divide(w, sums[:, None], out=np.zeros_like(w), where=sums[:, None] > 0)
    if len(w) == 1:
        q = (a.T * w[0]) @ a
        return q[None, :, :], (beta * w[0]) @ a
    i, j = np.triu_indices(a.shape[1])
    upper = w @ (a[:, i] * a[:, j])
    q = np.empty((len(w), a.shape[1], a.shape[1]))
    q[:, i, j] = upper
    q[:, j, i] = upper
    return q, (beta * w) @ a


def both(q, b):
    r = cholesky(q, lower=False, check_finite=False)
    return r, solve_triangular(r.T, b, lower=True, check_finite=False)


def solve_all(a, w, beta, keys, valid, numerical=False):
    qmat, rhs = normal_matrix(a, w, beta)
    n, k = rhs.shape
    names = list(keys) + (["OLS_raw"] if "OLS_clipped" in keys else [])
    if numerical:
        names += list(SOLVERS)
    output = {key: np.full((n, k), np.nan) for key in names}
    for i, b in enumerate(rhs):
        if not valid[i]:
            continue
        q = qmat[0 if len(qmat) == 1 else i]
        scale = np.trace(q) / k
        try:
            r, z = both(q, b)
        except np.linalg.LinAlgError:
            continue
        unbounded = solve_triangular(r, z, lower=False, check_finite=False)
        if "OLS_clipped" in keys:
            output["OLS_raw"][i] = unbounded
            output["OLS_clipped"][i] = close(np.maximum(unbounded, 0))
        for method in keys:
            if method == "OLS_clipped":
                continue
            if method == "OLS_projected":
                x = projection(unbounded)
            elif method == "BVLS":
                x = close(lsq_linear(r, z, bounds=(0, 1), method="bvls", tol=1e-11).x)
            elif method == "QP":
                x = simplex(q, b)
            elif method in PENALTIES:
                l1, l2 = PENALTIES[method]
                rp, zp = both(q + l2 * scale * np.eye(k), b - l1 * scale)
                x = close(nnls(rp, zp, maxiter=5000)[0])
            else:
                x = close(nnls(r, z, maxiter=5000)[0])
            output[method][i] = x
        if numerical:
            output["FNNLS"][i] = close(fast_nnls(q, b))
            output["PG"][i] = close(projected(q, b, np.linalg.eigvalsh(q)[-1]))
            output["Sequential"][i] = close(sequential(q, b))
            output["TNT"][i] = close(tntnn(r, z, rel_tol=1e-12).x)
    return output


def evaluate(designs, weights, beta, valid, choice=None, numerical=False):
    all_keys = (
        [key for sub in GRID.values() for key in sub] if choice is None else list(dict.fromkeys(choice))
    )
    keys = [key for key in all_keys if not key.startswith(("CP_", "NMF_"))]
    result = solve_all(designs["original"], weights, beta, keys, valid, numerical)
    for key in all_keys:
        if key.startswith(("CP_", "NMF_")):
            result.update(solve_all(designs[key], weights, beta, [key], valid))
    return result
