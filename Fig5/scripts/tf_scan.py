"""Scan GRCh38 with JASPAR 2022 CORE vertebrate profiles on both strands.

Compute a discrete null distribution for each position-specific scoring matrix.
This is a sequence hit threshold. It does not use the patient measurements.
"""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import os
from pathlib import Path
import json
import re
import time

import numpy as np
import pandas as pd
import pysam
import MOODS.scan
from tf_common import MOTIFS, CACHE, FASTA, LENGTHS, save, sha

# Symmetric background, 41% genomic GC. Scores in hundredths of a bit.
BG = np.array([0.295, 0.205, 0.205, 0.295])
P_LIMIT = 1e-5
SCALE = 100
D = Path(os.environ.get("TF_MOTIF_CACHE", CACHE / "motifs"))
D.mkdir(exist_ok=True)
CHUNK = 6000000
HIT = np.dtype([("motif", "u2"), ("start", "i4"), ("strand", "i1"), ("score", "i4")])


def model(counts):
    probability = (counts + 0.8 * BG[:, None]) / (counts.sum(0) + 0.8)
    score = np.rint(SCALE * np.log2(probability / BG[:, None])).astype(int)
    minimum = 0
    dist = np.ones(1)
    for column in score.T:
        result = np.zeros(dist.size + int(np.ptp(column)))
        minimum += column.min()
        for step, p in zip(column - column.min(), BG):
            result[step : step + len(dist)] += p * dist
        dist = result
    tail = np.cumsum(dist[::-1])[::-1]
    hits = np.flatnonzero(tail <= P_LIMIT)
    threshold = hits[0] if len(hits) else len(dist)
    return score, int(minimum + threshold), float(tail[threshold]) if len(hits) else 0.0


@lru_cache(maxsize=1)
def matrices():
    rows = []
    scores = []
    for i, block in enumerate(MOTIFS.read_text().strip().split(">")[1:]):
        header, *lines = block.strip().splitlines()
        name, tf = header.split(maxsplit=1)
        counts = np.array([[float(x) for x in line.split("[")[1].split("]")[0].split()] for line in lines])
        assert len(counts) == 4
        score, t, prob = model(counts)
        rows.append(dict(index=i, matrix=name, tf=tf, width=score.shape[1], threshold=t / SCALE, tail=prob))
        scores.append(score)
    return pd.DataFrame(rows), scores


@lru_cache(maxsize=1)
def scanner():
    meta, mat = matrices()
    # Remove unattainable cutoffs (short or degenerate matrices).
    chosen = meta.index[meta["tail"] > 0].to_numpy()
    pwm = [s.tolist() for i in chosen for s in (mat[i], mat[i][::-1, ::-1])]
    thresholds = np.repeat(meta.loc[chosen, "threshold"].to_numpy() * SCALE - 0.5, 2)
    obj = MOODS.scan.Scanner(7)
    obj.set_motifs(pwm, BG.tolist(), thresholds.tolist())
    return obj, chosen


def scan(job):
    chrom, lo, hi = job
    dest = D / f"{chrom}_{lo}.npy"
    if dest.exists():
        return
    obj, chosen = scanner()
    meta, mat = matrices()
    widths = meta.width.to_numpy()
    with pysam.FastaFile(FASTA) as f:
        seq = f.fetch(f"chr{chrom}", lo, min(int(LENGTHS[chrom - 1]), hi + int(widths.max()))).upper()
    calls = obj.scan(seq)
    parts = []
    for k, items in enumerate(calls):
        if not items:
            continue
        i = chosen[k // 2]
        a = np.fromiter(
            ((i, lo + v.pos, 1 if k % 2 == 0 else -1, v.score) for v in items if lo + v.pos < hi), dtype=HIT
        )
        if len(a):
            parts.append(a)
    hits = np.concatenate(parts) if parts else np.empty(0, dtype=HIT)
    if re.search("[^ACGT]", seq) and len(hits):
        valid = np.frombuffer(seq.encode(), dtype="u1")
        ambiguous = ~np.isin(valid, [65, 67, 71, 84])
        cnt = np.r_[0, ambiguous.cumsum(dtype="i4")]
        p = hits["start"] - lo
        hits = hits[cnt[p + widths[hits["motif"]]] == cnt[p]]
    # Keep one site per matrix and genomic start. A tie favors the plus strand.
    if len(hits):
        a = hits[np.lexsort((-hits["strand"], -hits["score"], hits["start"], hits["motif"]))]
        hits = a[np.r_[True, (np.diff(a["start"]) != 0) | (np.diff(a["motif"]) != 0)]]
    with dest.with_suffix(".tmp").open("wb") as f:
        np.save(f, hits)
    dest.with_suffix(".tmp").replace(dest)
    return len(hits)


def main():
    start = time.time()
    meta, mat = matrices()
    print(len(mat), "matrices", sum(meta["tail"] > 0), "with an attainable cutoff", flush=True)
    save(meta, "tf_matrices")
    identity = dict(
        script=sha(__file__),
        collection=sha(MOTIFS),
        index=sha(FASTA + ".fai"),
        genome=sha(FASTA),
        p=P_LIMIT,
    )
    stamp = D / "index.json"
    if stamp.exists() and json.loads(stamp.read_text()) != identity:
        raise RuntimeError("Changed scan inputs. Regenerate the motif cache in a clean directory.")
    stamp.write_text(json.dumps(identity, indent=2) + "\n")
    jobs = [
        (i, start, min(start + CHUNK, int(n)))
        for i, n in enumerate(LENGTHS, 1)
        for start in range(0, int(n), CHUNK)
    ]
    with ProcessPoolExecutor(int(os.getenv("TF_CPUS", 24))) as pool:
        for j, n in enumerate(pool.map(scan, jobs)):
            if (j + 1) % 30 == 0:
                print(j + 1, len(jobs), round(time.time() - start), flush=True)
    print("Finished", len(jobs), round(time.time() - start), flush=True)


if __name__ == "__main__":
    main()
