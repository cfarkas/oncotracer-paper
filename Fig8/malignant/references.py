"""Align the six B-precursor ALL diagnostic methylomes to the Figure 4 grid."""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
from pyliftover import LiftOver

FIG = Path(__file__).resolve().parents[1]
FOUR = FIG.parent / 'Fig4'
CACHE = FIG / 'work/malignant'
SOURCE = FOUR / 'raw_data/blood_methylomes_1TB/GSE76270'
# P4 is T-ALL. The first three P donors and three Canadian cases have BCP-ALL.
CASES = ('P1', 'P2', 'P3', 'C1', 'C2', 'C3')
STRIDE = 300_000_000


def map_bins(key):
    """Require unique, contiguous, same-chromosome hg19 mappings of the hg38 windows."""
    chain = LiftOver(str(FOUR / 'inputs/references/hg38ToHg19.over.chain.gz'))
    mapped = []
    for i, k in enumerate(key.tolist()):
        chrom, j = divmod(k, 300000)
        name, p = 'chr' + str(chrom), j * 1000
        left, right = chain.convert_coordinate(name, p), chain.convert_coordinate(name, p + 999)
        if len(left) != 1 or len(right) != 1:
            continue
        (c, a, s, score), (c1, b, t, other) = left[0], right[0]
        if c == c1 == name and s == t == '+' and b - a == 999 and score == other:
            mapped.append((chrom * STRIDE + a, i))
    start, ix = np.array(sorted(mapped), dtype='int64').T
    overlap = np.diff(start) < 1000
    keep = ~(np.r_[overlap, False] | np.r_[False, overlap])
    return start[keep], ix[keep]


def extract(case):
    level, = SOURCE.glob(f'GSM*_{case}_cpg_site_methylation_level.bedgraph.gz')
    coverage = level.with_name(level.name.replace('methylation_level', 'coverage'))
    path = CACHE / (case + '.npz')
    total = np.zeros(len(keys), dtype=float)
    count = np.zeros(len(keys), dtype=np.int64)
    def read(name):
        return pd.read_table(name, header=None, chunksize=600_000, dtype={0:str})
    for a, b in zip(read(level), read(coverage), strict=True):
        if not a.iloc[:, :3].equals(b.iloc[:, :3]):
            raise ValueError('Coordinates differ in ' + case)
        mask = a[0].isin(chromosomes) & b[3].between(3, 50) & a[3].between(0, 100)
        p = a.loc[mask, 0].map(chromosomes).to_numpy() + a.loc[mask, 1].to_numpy()
        j = starts.searchsorted(p, side='right') - 1
        valid = (j >= 0) & (p < starts[j] + 1000)
        k = indices[j[valid]]
        # Each CpG contributes once, irrespective of depth in the bisulfite reference.
        np.add.at(total, k, a.loc[mask, 3].to_numpy()[valid] / 100)
        np.add.at(count, k, 1)
    beta = np.divide(total, count, out=np.full_like(total, np.nan), where=count >= 3)
    assert np.isfinite(beta).sum() > 100_000, case
    np.savez(path, key=keys, beta=beta.astype('f4'), n=count, accession=level.name.split('_')[0])
    print(case, np.isfinite(beta).sum(), 'usable windows', flush=True)


if __name__ == '__main__':
    CACHE.mkdir(exist_ok=True, parents=True)
    keys = np.load(FIG / 'work/composition/atlas.npz')['sitekey'].astype('i8')
    chromosomes = {'chr' + str(i): i * STRIDE for i in range(1, 23)}
    starts, indices = map_bins(keys)
    print(len(starts), 'unambiguous lifts', flush=True)
    with ProcessPoolExecutor(max_workers=6, mp_context=get_context('fork')) as workers:
        list(workers.map(extract, CASES))

