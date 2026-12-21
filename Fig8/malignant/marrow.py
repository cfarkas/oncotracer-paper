"""Independent array challenge, including normal marrow progenitors."""
import gzip
import numpy as np
import pandas as pd

from references import FOUR, FIG, CACHE

def extract():
    metadata = FOUR/'blood_menet/metadata/GSE58477_family.soft.gz'
    with gzip.open(metadata, 'rt') as f:
        titles = [s.strip().split(' = ', 1)[-1] for s in f if s.startswith('!Sample_title')]
    lookup = {s.split()[-1].replace('O','0'): 'Blast' if 'leukemic blast' in s else 'CD34'
              for s in titles}
    cache = FOUR/'blood_menet/refined_20261121/cache/probe_coordinates.npz'
    coords = np.load(cache)
    ix = np.load(FIG/'work/composition/atlas.npz')['ix']
    bins = pd.Index(ix).get_indexer(coords['feature'])
    by_probe = pd.Series(bins, index=coords['probe'])
    assert by_probe.index.is_unique
    raw = FOUR/'raw_data/blood_methylomes_1TB/GSE58477/GSE58477_signal_intensities.txt.gz'
    frames = []
    for table in pd.read_table(raw, index_col=0, chunksize=25_000):
        ids = [k.split()[0] for k in table.columns[::3]]
        assert len(set(ids)) == 72 == len(lookup)
        assert set(ids) == set(lookup), set(ids)-set(lookup)
        assert all(name == i + ' ' + suffix for i in ids
                   for name,suffix in zip(table.loc[:, [k for k in table if k.startswith(i)]].columns,
                                           ('methylated','unmethylated','detect.p'), strict=True))
        index = by_probe.reindex(table.index).fillna(-1).to_numpy(int)
        signal = table.to_numpy(dtype='f4').reshape(len(table), -1, 3)
        m, u, p = signal.transpose(2,0,1)
        b = np.where((p < .01) & (m>=0) & (u>=0), m/(m+u+100), np.nan)
        frames.append(pd.DataFrame(b[index>=0],index=index[index>=0]))
    values = pd.concat(frames).groupby(level=0).mean().reindex(range(len(ix)))
    labels = np.array([lookup[i] for i in ids])
    assert (labels=='Blast').sum()==62
    np.savez(CACHE/'GSE58477.npz', key=ix, beta=values.to_numpy().T, labels=labels)
    print('Independent marrow challenge', values.shape, np.isfinite(values).all(axis=1).sum())

if __name__=='__main__':
    extract()

