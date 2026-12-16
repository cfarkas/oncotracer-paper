"""Shared, leakage-safe benchmark components for blood/marrow deconvolution strategies.

Everything here is CPU-only.  All strategies see identical simulated observations that are
generated from held-out reference profiles and the coverage masks of the 12 clinical libraries.
Reference means, variances and marker panels are always calculated from fitting profiles only.
"""
from __future__ import annotations

import csv
import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
from scipy.optimize import nnls
from scipy.special import betaln
from scipy.stats import beta as beta_distribution

FIG4 = Path(__file__).resolve().parents[2]
PAPER = FIG4.parent
CODEX_SCRIPTS = FIG4 / 'blood_menet/scripts'
REFERENCES = FIG4 / 'blood_menet/autoencoder_nnls_runs/ready_20261127/inputs/references.npz'
PATIENTS = FIG4 / 'blood_menet/retrained_20261123/inputs/patients.npz'
INCUMBENT = FIG4 / 'blood_menet/retrained_20261123'
FINE_PARENT = {
    'Basophil': 'Granulocyte', 'Eosinophil': 'Granulocyte', 'Neutrophil': 'Granulocyte',
    'Erythroid progenitor': 'Erythroid progenitor', 'Megakaryocyte': 'Megakaryocyte',
    'HSC/MPP': 'Progenitor', 'Lymphoid progenitor': 'Progenitor', 'Myeloid progenitor': 'Progenitor',
    'Memory B cell': 'B cell', 'Naive B cell': 'B cell',
    'Memory CD4 T cell': 'CD4 T cell', 'Naive CD4 T cell': 'CD4 T cell', 'Regulatory T cell': 'CD4 T cell',
    'Memory CD8 T cell': 'CD8 T cell', 'Naive CD8 T cell': 'CD8 T cell',
    'Monocyte': 'Monocyte', 'NK cell': 'NK cell'}
MAX_SIMULATED_READS = 30
FALSE_POSITIVE_LEVEL = 0.05


# ----------------------------------------------------------------------------- input/output

def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def stamp(path):
    path = Path(path).resolve()
    return dict(path=str(path), bytes=path.stat().st_size, sha256=sha256(path))


def verify(item):
    if stamp(item['path'])['sha256'] != item['sha256']:
        raise ValueError('Changed input: ' + item['path'])


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False, default=_json_default) + '\n')
    tmp.replace(path)


def _json_default(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value))


def load_json(path):
    return json.loads(Path(path).read_text())


def write_tsv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]), delimiter='\t', extrasaction='raise')
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def read_tsv(path):
    with Path(path).open() as stream:
        return list(csv.DictReader(stream, delimiter='\t'))


def codex_module(filename, name):
    """Load an existing Codex script by path, read-only, for exact incumbent recipes."""
    if str(CODEX_SCRIPTS) not in os.sys.path:
        os.sys.path.insert(0, str(CODEX_SCRIPTS))
    spec = importlib.util.spec_from_file_location(name, CODEX_SCRIPTS / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ----------------------------------------------------------------------------- data

def load_references(path=REFERENCES):
    with np.load(path, allow_pickle=False) as z:
        ref = {k: z[k] for k in z.files if k != 'observations'}
    ref['fold'] = ref['fold'].astype(int)
    return ref


def load_patients(path=PATIENTS):
    with np.load(path, allow_pickle=False) as z:
        patient = {k: z[k] for k in z.files}
    patient['samples'] = np.array([str(s) for s in patient['samples']])
    return patient


def eligible(ref):
    return np.isin(ref['role'], ['train', 'auxiliary_fine_reference']) & (ref['fine'] != '')


def class_list(ref):
    return sorted(set(ref['fine'][eligible(ref)]))


def outer_partition(ref, fold):
    """Codex's three outer study/donor folds; auxiliary references always fit, never test."""
    usable = eligible(ref)
    if fold < 0:
        return np.flatnonzero(usable), np.array([], int)
    fit = np.flatnonzero(usable & (ref['fold'] != fold))
    test = np.flatnonzero((ref['role'] == 'train') & (ref['fine'] != '') & (ref['fold'] == fold))
    if set(ref['group'][fit]) & set(ref['group'][test]):
        raise ValueError('Donor/study overlap between fitting and test profiles')
    return fit, test


def external_tests(ref):
    """Reference profiles never used for fitting: one independent study and unseen donors."""
    return {
        'GSE35069_independent_study': np.flatnonzero((ref['role'] == 'external_sorted_test') & (ref['fine'] != '')),
        'GSE184269_unseen_donors': np.flatnonzero((ref['role'] == 'unseen_donor_check') & (ref['fine'] != '')),
    }


def crossfit_replicates(ref, fit, seed, minimum=6):
    """Inner held-out groups inside one fitting set.

    Each replicate holds out one whole single-group study (rotating) plus one third of the
    donor groups of every multi-donor study.  Replicates are used for tuning and as training
    data for learned strategies; they never touch outer test or external profiles.
    """
    rng = np.random.default_rng(seed)
    studies = sorted(set(ref['study'][fit]))
    groups_by_study = {s: sorted(set(ref['group'][fit][ref['study'][fit] == s])) for s in studies}
    single = [s for s in studies if len(groups_by_study[s]) == 1]
    multi = [s for s in studies if len(groups_by_study[s]) > 1]
    order = list(rng.permutation(single))
    replicates = []
    for b in range(max(minimum, len(single))):
        held_groups = set()
        if order:
            held_groups.update(groups_by_study[order[b % len(order)]])
        for s in multi:
            names = groups_by_study[s]
            take = max(1, int(round(len(names) / 3)))
            held_groups.update(rng.choice(names, take, replace=False).tolist())
        mask = np.isin(ref['group'][fit], sorted(held_groups))
        keep, held = fit[~mask], fit[mask]
        shared = set(ref['fine'][held]) & set(ref['fine'][keep])
        if len(shared) >= 2:
            replicates.append((keep, held))
    if not replicates:
        raise ValueError('No usable cross-fitting replicate')
    return replicates


# ----------------------------------------------------------------------------- reference statistics

class ReferenceStats:
    """Class means (study-balanced), reference variances and presence on all regions."""

    def __init__(self, ref, classes, groups, prior_df=2.0):
        beta = ref['beta']
        labels = ref['fine']
        R, K = beta.shape[1], len(classes)
        self.classes = list(classes)
        A = np.full((R, K), np.nan, np.float32)
        V = np.full((R, K), np.nan, np.float32)
        D = np.zeros((R, K), np.float32)
        P = np.zeros((R, K), np.float32)
        self.n_studies = np.zeros(K, int)
        self.n_profiles = np.zeros(K, int)
        for k, c in enumerate(classes):
            ids = groups[labels[groups] == c]
            if not len(ids):
                continue
            studies = sorted(set(ref['study'][ids]))
            self.n_studies[k], self.n_profiles[k] = len(studies), len(ids)
            means, presence, within_ss, within_df = [], [], np.zeros(R, np.float64), np.zeros(R, np.float64)
            for s in studies:
                block = beta[ids[ref['study'][ids] == s]].astype(np.float64)
                finite = np.isfinite(block)
                count = finite.sum(0)
                total = np.where(finite, block, 0).sum(0)
                mean = np.divide(total, count, out=np.full(R, np.nan), where=count > 0)
                means.append(mean)
                presence.append(finite.mean(0))
                if len(block) > 1:
                    dev = np.where(finite, block - mean, 0)
                    within_ss += (dev ** 2).sum(0)
                    within_df += np.maximum(count - 1, 0)
            M = np.stack(means)
            finite = np.isfinite(M)
            count = finite.sum(0)
            A[:, k] = np.divide(np.where(finite, M, 0).sum(0), count, out=np.full(R, np.nan), where=count > 0)
            P[:, k] = np.mean(presence, 0)
            if len(studies) > 1:
                dev = np.where(finite, M - A[:, k], 0)
                df = np.maximum(count - 1, 0).astype(np.float64)
                V[:, k] = np.divide((dev ** 2).sum(0), df, out=np.full(R, np.nan), where=df > 0)
                D[:, k] = df
            else:
                V[:, k] = np.divide(within_ss, within_df, out=np.full(R, np.nan), where=within_df > 0)
                D[:, k] = within_df
        # Region-level prior variance pooled across classes, then per-class shrinkage.
        weight = np.where(np.isfinite(V), D, 0)
        pooled = np.divide(np.where(np.isfinite(V), V * D, 0).sum(1), weight.sum(1),
                           out=np.full(R, np.nan), where=weight.sum(1) > 0)
        fallback = np.nanmedian(pooled)
        pooled = np.where(np.isfinite(pooled), pooled, fallback)
        V = np.where(np.isfinite(V), (prior_df * pooled[:, None] + D * V) / (prior_df + D), pooled[:, None])
        self.A, self.V, self.presence, self.df = A, np.maximum(V, 1e-4).astype(np.float32), P, D
        self.supported = np.isfinite(A).any(0)
        self.complete = np.isfinite(A[:, self.supported]).all(1)


# ----------------------------------------------------------------------------- marker panels

def codex_panel(ref, patient, classes, groups, maximum=12000):
    """The incumbent Codex marker recipe (pairwise effect >=0.15, presence >=0.10, coverage weight)."""
    markers = codex_module('16_train_coverage_robust.py', 'codex_marker_recipe')
    markers.MAXIMUM = maximum
    markers.SITE_WEIGHT = (patient['sites'] > 0).mean(0).astype(np.float32)
    features = markers.select_features(ref, ref['fine'], classes, groups, hierarchical=True, maximum=maximum)
    return np.asarray(features['ix'], np.int64)


def reproducible_panel(stats, patient, quota, min_effect=0.15, min_presence=0.10):
    """Biological marker comparator: pairwise differences standardized by between-study variance.

    For every class pair (and with priority inside each parent lineage) the regions with the
    largest reproducible standardized difference are retained; quota sets the per-pair count.
    """
    A, V, P = stats.A, stats.V, stats.presence
    coverage = (patient['sites'] > 0).mean(0).astype(np.float32)
    support = np.flatnonzero(stats.supported)
    complete = stats.complete
    ranking = np.zeros(A.shape[0], np.float32)
    chosen = np.zeros(A.shape[0], bool)
    for a, i in enumerate(support):
        for j in support[a + 1:]:
            effect = np.abs(A[:, i] - A[:, j])
            z = effect / np.sqrt(V[:, i] + V[:, j] + 0.05 ** 2)
            ok = complete & (effect >= min_effect) & (P[:, i] >= min_presence) & (P[:, j] >= min_presence)
            score = np.where(ok, z * np.sqrt(P[:, i] * P[:, j]) * np.sqrt(0.01 + coverage), -np.inf)
            candidates = np.flatnonzero(ok)
            if not len(candidates):
                continue
            picks = candidates[np.argsort(-score[candidates], kind='stable')[:quota]]
            boost = 1.25 if FINE_PARENT[stats.classes[i]] == FINE_PARENT[stats.classes[j]] else 1.0
            ranking[picks] = np.maximum(ranking[picks], boost * score[picks])
            chosen[picks] = True
    ix = np.flatnonzero(chosen)
    if len(ix) < 100:
        raise ValueError('Too few reproducible markers')
    return ix


# ----------------------------------------------------------------------------- simulation

def mixture_weights(rng, n, available, K, class_weight=None):
    """Codex mixture design: 25% pure, 25% all available, otherwise 1-6 gamma(0.7) components.

    class_weight (optional, length K) implements targeted augmentation: classes with larger weight
    are more likely to be selected as mixture components (weighted sampling without replacement).
    """
    w = np.zeros((n, K), np.float64)
    if len(available) == 0:
        return w
    scores = rng.random((n, len(available)))
    if class_weight is not None:
        weight = np.maximum(np.asarray(class_weight, np.float64)[available], 1e-6)
        scores = -np.log(scores) / weight  # exponential keys: smaller key = selected first
    ranks = np.argsort(np.argsort(scores, axis=1), axis=1)
    count = rng.integers(1, min(6, len(available)) + 1, n)
    count[np.arange(n) % 4 == 0] = 1
    count[np.arange(n) % 4 == 3] = len(available)
    values = rng.gamma(0.7, 1.0, (n, len(available))) * (ranks < count[:, None])
    values /= values.sum(1, keepdims=True)
    w[:, available] = values
    return w


def class_pools(ref, profiles, classes):
    pools = {}
    for k, c in enumerate(classes):
        ids = profiles[ref['fine'][profiles] == c]
        if len(ids):
            studies = ref['study'][ids]
            probability = np.array([1.0 / (len(set(studies)) * np.sum(studies == s)) for s in studies])
            pools[k] = (ids, probability / probability.sum())
    return pools


def simulate(ref, patient, classes, profiles, universe, per_mask, seed, regime, rho=0.0,
             allowed_classes=None, class_weight=None, platform_shift=0.0):
    """Simulate sparse observations at the universe regions.

    regime 'legacy': every CpG independently Binomial(sites, mixture beta), as in the Codex benchmark.
    regime 'read':   each read originates from one cell type drawn from the mixture; its CpGs share
                     a read-level methylation probability Beta(mean=cell-type beta, intra-read correlation rho).
    Reference missingness is applied for all available classes, independent of nonzero weights.
    platform_shift > 0 (training augmentation only) applies a random monotone logit transform plus
    region-wise noise to the mixed methylation, imitating cross-platform reference differences.
    """
    rng = np.random.default_rng(seed)
    K = len(classes)
    pools = class_pools(ref, profiles, classes)
    available = np.array(sorted(k for k in pools if allowed_classes is None or classes[k] in allowed_classes), int)
    if len(available) == 0:
        raise ValueError('No simulated classes are available')
    masks = len(patient['samples'])
    N = masks * per_mask
    weights = mixture_weights(rng, N, available, K, class_weight)
    Bu = ref['beta'][:, universe]
    sites_all = patient['sites'][:, universe]
    calls_all = patient['calls'][:, universe]
    out = dict(y=weights.astype(np.float32), mask=np.repeat(np.arange(masks), per_mask).astype(np.int16),
               sites=np.zeros((N, len(universe)), np.int16), calls=np.zeros((N, len(universe)), np.int16),
               meth=np.zeros((N, len(universe)), np.int16), profiles=np.full((N, K), -1, np.int32),
               universe=np.asarray(universe), regime=regime, rho=float(rho))
    kappa = (1.0 / rho - 1.0) if rho > 0 else None
    for n in range(N):
        i = out['mask'][n]
        observed = sites_all[i] > 0
        chosen = {}
        for k in available:
            ids, p = pools[k]
            chosen[k] = rng.choice(ids, p=p)
            observed &= np.isfinite(Bu[chosen[k]])
            out['profiles'][n, k] = chosen[k]
        where = np.flatnonzero(observed)
        s = np.minimum(sites_all[i, where], 200).astype(np.int64)
        present = [k for k in available if weights[n, k] > 0]
        betas = np.clip(np.stack([Bu[chosen[k], where] for k in present]).astype(np.float64), 0.0, 1.0)
        if platform_shift > 0:
            slope = np.exp(rng.normal(0, 0.25 * platform_shift))
            logit = np.log(np.clip(betas, 0.01, 0.99) / (1 - np.clip(betas, 0.01, 0.99)))
            noise = rng.normal(0, 0.4 * platform_shift, len(where))
            betas = 1 / (1 + np.exp(-(slope * logit + rng.normal(0, 0.2 * platform_shift) + noise[None, :])))
        w = weights[n, present]
        if regime == 'legacy':
            m = rng.binomial(s, np.clip(w @ betas, 0, 1))
            calls = s
        elif regime == 'read':
            reads = np.clip(np.rint(calls_all[i, where] / np.maximum(sites_all[i, where], 1)), 1, MAX_SIMULATED_READS).astype(np.int64)
            region = np.repeat(np.arange(len(where)), reads)
            origin = rng.choice(len(present), size=len(region), p=w)
            mu = np.clip(betas[origin, region], 0.002, 0.998)
            p = rng.beta(mu * kappa, (1 - mu) * kappa) if kappa is not None else mu
            m = np.bincount(region, weights=rng.binomial(s[region], p), minlength=len(where)).astype(np.int64)
            calls = reads * s
        else:
            raise ValueError(regime)
        out['sites'][n, where] = s
        out['calls'][n, where] = np.minimum(calls, 32000)
        out['meth'][n, where] = m
    return out


def clinical_observations(patient, universe):
    """Measured clinical counts in the same layout as simulated data."""
    s = np.minimum(patient['sites'][:, universe], 200)
    c = patient['calls'][:, universe]
    m = patient['methylated_calls'][:, universe]
    reads = np.clip(np.rint(c / np.maximum(patient['sites'][:, universe], 1)), 1, None)
    scale = np.where(reads > MAX_SIMULATED_READS, MAX_SIMULATED_READS / reads, 1.0)
    return dict(sites=s.astype(np.int16), calls=np.minimum(np.rint(c * scale), 32000).astype(np.int16),
                meth=np.rint(m * scale).astype(np.int16), mask=np.arange(len(s)).astype(np.int16),
                universe=np.asarray(universe), y=np.full((len(s), 0), np.nan, np.float32))


# ----------------------------------------------------------------------------- estimators

def codex_nnls(A, x, n):
    """Exact incumbent NNLS: weights sqrt(min(sites,20)), >=50 regions and >=100 sites, normalized."""
    valid = (n > 0) & np.isfinite(A).all(1)
    if valid.sum() < 50 or n[valid].sum() < 100:
        return None
    weight = np.sqrt(np.minimum(n[valid], 20))
    try:
        coefficients = nnls(A[valid] * weight[:, None], x[valid] * weight, maxiter=10000)[0]
    except RuntimeError:
        return None
    return coefficients / coefficients.sum() if coefficients.sum() > 0 else None


def calibrated_nnls(A, x, n):
    """NNLS with a free per-sample methylation offset b: x ~ b + A @ alpha, alpha >= 0.

    b absorbs a global shift between the sample platform and the references.  It is profiled out
    exactly by weighted centering of x and the columns of A; only alpha is normalized.
    """
    valid = (n > 0) & np.isfinite(A).all(1)
    if valid.sum() < 50 or n[valid].sum() < 100:
        return None
    weight = np.sqrt(np.minimum(n[valid], 20))
    w2 = weight ** 2 / (weight ** 2).sum()
    Av, xv = A[valid], x[valid]
    Ac, xc = Av - w2 @ Av, xv - w2 @ xv
    try:
        coefficients = nnls(Ac * weight[:, None], xc * weight, maxiter=10000)[0]
    except RuntimeError:
        return None
    return coefficients / coefficients.sum() if coefficients.sum() > 0 else None


def enough(sites):
    return ((sites > 0).sum() >= 50) and (sites.sum() >= 100)


def em_mixture(L, weight, iterations=3000, tolerance=1e-8):
    """Maximum-likelihood mixture proportions for per-read class likelihoods (SQUAREM-accelerated EM)."""
    K = L.shape[1]

    def step(a):
        denominator = L @ a
        g = a * ((weight / np.maximum(denominator, 1e-300)) @ L)
        return g / g.sum()

    def loglik(a):
        return float(weight @ np.log(np.maximum(L @ a, 1e-300)))

    a = np.full(K, 1.0 / K)
    current = loglik(a)
    for _ in range(iterations // 3):
        a1 = step(a)
        a2 = step(a1)
        r = a1 - a
        v = a2 - a1 - r
        norm_v = np.sqrt((v * v).sum())
        if norm_v < 1e-14:
            a = a2
            break
        alpha = -np.sqrt((r * r).sum()) / norm_v
        proposal = np.clip(a - 2 * alpha * r + alpha * alpha * v, 0, None)
        if proposal.sum() <= 0:
            proposal = a2
        proposal = step(proposal / proposal.sum())
        value = loglik(proposal)
        if not np.isfinite(value) or value < current - 1e-10:
            proposal, value = a2, loglik(a2)
        change = np.abs(proposal - a).max()
        a, current = proposal, value
        if change < tolerance:
            break
    denominator = L @ a
    responsibility_mass = a * ((weight / np.maximum(denominator, 1e-300)) @ L)
    return a, current, responsibility_mass


class ReadMixture:
    """Bayesian read-level beta-binomial mixture.

    Each read (or composite read for multi-read regions) originates from one reference state.
    Its methylated-CpG count is beta-binomial around the state's reference mean; the overdispersion
    combines intra-read correlation (rho, chosen per sample by profile likelihood) and reference
    uncertainty (lambda times the shrunken between-study variance).  Fractions are maximum-likelihood
    under a flat Dirichlet prior; a tempered Dirichlet approximation gives credible intervals.
    """

    def __init__(self, A, V, lam=1.0, rho_grid=(0.02, 0.1, 0.25, 0.45, 0.65, 0.85), threshold=0.0,
                 temper=1.0, composite_cap=3.0, outlier=0.0):
        self.A = np.clip(np.asarray(A, np.float64), 0.005, 0.995)
        self.V = np.asarray(V, np.float64)
        self.lam, self.rho_grid, self.threshold = lam, tuple(rho_grid), threshold
        self.temper, self.composite_cap, self.outlier = temper, composite_cap, outlier
        q = self.A * (1 - self.A)
        self.extra = np.minimum(lam * self.V / q, 0.95)

    def fit(self, sites, calls, meth, positions):
        """positions index rows of A/V; sites/calls/meth are the observed counts at those rows."""
        keep = (sites > 0) & (calls > 0)
        if keep.sum() < 50 or sites[keep].sum() < 100:
            return None
        positions, s, c, m = positions[keep], sites[keep].astype(np.float64), calls[keep].astype(np.float64), meth[keep].astype(np.float64)
        reads = np.maximum(1.0, np.rint(c / s))
        weight = np.minimum(reads, self.composite_cap)
        mbar, cbar = m / reads, c / reads
        mu, extra = self.A[positions], self.extra[positions]
        best = None
        for rho in self.rho_grid:
            reff = rho + (1 - rho) * extra
            kappa = 1.0 / reff - 1.0
            a, b = mu * kappa, (1 - mu) * kappa
            logL = betaln(mbar[:, None] + a, (cbar - mbar)[:, None] + b) - betaln(a, b)
            if self.outlier > 0:
                # Robust likelihood: a region is uninformative (uniform read methylation) with probability eps,
                # which caps the influence of regions where the reference is wrong for this sample.
                background = betaln(mbar + 1.0, cbar - mbar + 1.0) - betaln(1.0, 1.0)
                logL = np.logaddexp(np.log1p(-self.outlier) + logL, np.log(self.outlier) + background[:, None])
            top = logL.max(1)
            L = np.exp(logL - top[:, None])
            alpha, ll, mass = em_mixture(L, weight)
            ll += float(weight @ top)
            if best is None or ll > best[2]:
                best = (rho, alpha, ll, mass)
        rho, alpha, ll, mass = best
        if self.threshold > 0:
            alpha = np.where(alpha >= self.threshold, alpha, 0)
            alpha = alpha / alpha.sum() if alpha.sum() > 0 else best[1]
        concentration = 1.0 + self.temper * mass
        return dict(alpha=alpha, rho=rho, loglik=ll, concentration=concentration, regions=int(keep.sum()))

    @staticmethod
    def interval(concentration, level=0.9):
        total = concentration.sum()
        lower = beta_distribution.ppf((1 - level) / 2, concentration, total - concentration)
        upper = beta_distribution.ppf(1 - (1 - level) / 2, concentration, total - concentration)
        return lower, upper


# ----------------------------------------------------------------------------- metrics

def parent_matrix(classes):
    parents = sorted(set(FINE_PARENT[c] for c in classes))
    M = np.zeros((len(classes), len(parents)))
    for k, c in enumerate(classes):
        M[k, parents.index(FINE_PARENT[c])] = 1
    return parents, M


def score_predictions(method, regime, partition, data, pred, classes, supported, lower=None, upper=None,
                      extra=None):
    """Per-mixture and per-cell rows; unassessable or unrepresented attempts cost 100 percentage points."""
    _, M = parent_matrix(classes)
    y = data['y']
    rows, cells = [], []
    represented = ~np.any((y > 1e-8) & ~supported[None, :], axis=1)
    for n in range(len(y)):
        finite = np.isfinite(pred[n]).all()
        valid = bool(finite and represented[n])
        tv = float(np.abs(pred[n] - y[n]).sum() / 2) if valid else 1.0
        broad = float(np.abs((pred[n] - y[n]) @ M).sum() / 2) if valid else 1.0
        row = dict(method=method, regime=regime, partition=partition, case=n, coverage_sample=int(data['mask'][n]),
                   represented=bool(represented[n]), assessable=valid, fine_TV=tv, broad_TV=broad,
                   components=int((y[n] > 0).sum()))
        if extra is not None:
            row.update({k: v[n] for k, v in extra.items()})
        rows.append(row)
        for k, c in enumerate(classes):
            cell = dict(method=method, regime=regime, partition=partition, case=n, cell_type=c,
                        true_fraction=float(y[n, k]), predicted_fraction=float(pred[n, k]) if finite else np.nan,
                        assessable=valid)
            if lower is not None:
                cell['lower90'] = float(lower[n, k]) if finite else np.nan
                cell['upper90'] = float(upper[n, k]) if finite else np.nan
            cells.append(cell)
    return rows, cells


# ----------------------------------------------------------------------------- batch fitting

class Panel:
    """Regions of one marker panel, located inside a simulation universe, with reference statistics."""

    def __init__(self, name, ix, stats, universe):
        position = {int(v): i for i, v in enumerate(universe)}
        self.name = name
        self.ix = np.asarray(ix, np.int64)
        self.columns = np.array([position[int(v)] for v in self.ix], np.int64)
        self.supported = stats.supported.copy()
        self.A = stats.A[self.ix][:, self.supported].astype(np.float64)
        self.V = stats.V[self.ix][:, self.supported].astype(np.float64)
        self.finite = np.isfinite(self.A).all(1)


_WORK = {}


def _fit_one(n):
    data, panel, method, options = _WORK['data'], _WORK['panel'], _WORK['method'], _WORK['options']
    K = len(panel.supported)
    s = data['sites'][n, panel.columns].astype(np.float64)
    c = data['calls'][n, panel.columns].astype(np.float64)
    m = data['meth'][n, panel.columns].astype(np.float64)
    out = dict(pred=np.full(K, np.nan), concentration=np.full(K, np.nan), rho=np.nan, regions=0)
    if method in ('nnls', 'nnls_calibrated'):
        s = np.where(panel.finite, s, 0)
        x = np.divide(m, c, out=np.zeros_like(m), where=c > 0)
        value = (codex_nnls if method == 'nnls' else calibrated_nnls)(panel.A, x, s)
        out['regions'] = int((s > 0).sum())
        if value is not None:
            out['pred'][:] = 0
            out['pred'][panel.supported] = value
    elif method == 'brm':
        model = _WORK['model']
        ok = panel.finite & (s > 0) & (c > 0)
        fit = model.fit(s[ok], c[ok], m[ok], np.flatnonzero(ok))
        out['regions'] = int(ok.sum())
        if fit is not None:
            out['pred'][:] = 0
            out['pred'][panel.supported] = fit['alpha']
            out['concentration'][:] = 0
            out['concentration'][panel.supported] = fit['concentration']
            out['rho'] = fit['rho']
    return out


def batch_fit(data, panel, method, workers=16, model=None, options=None):
    """Fit every mixture in data with NNLS or the read-level mixture, in forked worker processes."""
    import multiprocessing as mp
    _WORK.update(data=data, panel=panel, method=method, model=model, options=options or {})
    N = len(data['sites'])
    if workers <= 1 or N < 8:
        results = [_fit_one(n) for n in range(N)]
    else:
        with mp.get_context('fork').Pool(workers) as pool:
            results = pool.map(_fit_one, range(N), chunksize=max(1, N // (workers * 8)))
    _WORK.clear()
    return dict(pred=np.stack([r['pred'] for r in results]),
                concentration=np.stack([r['concentration'] for r in results]),
                rho=np.array([r['rho'] for r in results]), regions=np.array([r['regions'] for r in results]))
