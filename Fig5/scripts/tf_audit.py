"""Independent interval-membership check against per-call records and both read anchors."""

from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
import pandas as pd
from tf_common import CACHE, FIG, META, RAW, LENGTHS, positions, load

ISL = pd.read_table(RAW / "cpgIslandExt.txt.gz", header=None, usecols=[1, 2, 3])


def verify(c):
    # Use a direct genomic lookup, independent of sorted endpoint counts.
    mask = np.zeros(LENGTHS[c - 1], bool)
    for _, s, e in ISL[ISL[1] == f"chr{c}"].itertuples(index=False, name=None):
        mask[s:e] = True
    hist = np.zeros(8192, np.int64)
    for sid in META["sample"]:
        raw = positions(sid)
        start, end = np.searchsorted(raw["chr"], np.array([c, c + 1], "u1"))
        calls = raw[start:end]
        p = calls["pos"]
        inside = mask[p] & mask[p + 1]
        flat = np.ravel_multi_index((inside.astype(int), calls["m"] // 4, calls["h"] // 4), (2, 64, 64))
        hist += np.bincount(flat, minlength=8192)
    rows = []
    for anchor in ("TSS", "CTCF"):
        a = np.load(CACHE / "molecules" / f"{anchor}_{c}.npz")
        head = a["heads"]
        np.testing.assert_array_equal(mask[head[:, 2]], head[:, 3])
        rows.append(len(head))
    return hist, rows


if __name__ == "__main__":
    with ProcessPoolExecutor(7) as pool:
        hist, rows = zip(*pool.map(verify, range(1, 23)))
    counts = np.sum(hist, axis=0)
    observed = load("tf_probabilities").sort_values(["island", "m_bin", "h_bin"])
    np.testing.assert_array_equal(counts, observed.observations)
    summary = dict(
        probability_bins=len(counts), outside=int(counts[:4096].sum()), inside=int(counts[4096:].sum())
    )
    for key, total in zip(("TSS", "CTCF"), np.sum(rows, axis=0)):
        summary[key] = int(total)
        assert total == load("tf_molecules_" + key).pairs.sum()
    (FIG / "provenance/island_audit.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary)
