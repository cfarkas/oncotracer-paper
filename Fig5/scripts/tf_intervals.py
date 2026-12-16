"""Reference intervals and score checks shared by the CpG and variant analyses."""

import numpy as np
import pysam
from scipy import sparse
from tf_common import FASTA, LENGTHS
from tf_scan import D, CHUNK, matrices, SCALE

META_PWM, MAT = matrices()
N = len(MAT)
WIDTH = META_PWM.width.to_numpy("i4")
THRESH = np.rint(META_PWM.threshold.to_numpy() * SCALE).astype(int)
BASE = np.full(256, 4, dtype="u1")
BASE[[65, 67, 71, 84]] = np.arange(4)
SCORES = np.zeros((N, 4, WIDTH.max()), "i4")
for i, m in enumerate(MAT):
    SCORES[i, :, : m.shape[1]] = m


def genome(c):
    with pysam.FastaFile(FASTA) as f:
        seq = np.frombuffer(f.fetch(f"chr{c}").upper().encode(), "u1")
    hits = np.concatenate([np.load(D / f"{c}_{lo}.npy") for lo in range(0, int(LENGTHS[c - 1]), CHUNK)])
    hits = hits[np.argsort(hits["motif"], kind="stable")]
    test = hits[::211]
    j = test["motif"]
    assert (hits["score"] >= THRESH[hits["motif"]]).all()
    score = np.zeros(len(test), int)
    for k in range(WIDTH.max()):
        ok = WIDTH[j] > k
        strand = test["strand"][ok]
        pos = test["start"][ok] + np.where(strand == 1, k, WIDTH[j[ok]] - k - 1)
        base = BASE[seq[pos]]
        score[ok] += SCORES[j[ok], np.where(strand == 1, base, 3 - base), k]
    np.testing.assert_array_equal(score, test["score"])
    return seq, hits


def pairs(points, start, stop):
    """Return all (interval, point) pairs. Coordinates are half open."""
    a = points.searchsorted(start).astype("i4")
    b = points.searchsorted(stop).astype("i4")
    valid = np.flatnonzero(b > a).astype("i4")
    size = (b - a)[valid]
    offset = np.cumsum(size, dtype="i4") - size
    col = np.repeat(a[valid] - offset, size) + np.arange(int(size.sum()), dtype="i4")
    return np.repeat(valid, size), col


def incidence(cg, ids, start, end):
    # Both bases have to fit. Collapse overlapping windows for the same matrix.
    row, col = pairs(cg, start, end - 1)
    mat = sparse.csr_matrix((np.ones(len(row), "i4"), (ids[row], col)), shape=(N, len(cg)))
    mat.data.fill(1)
    return mat
