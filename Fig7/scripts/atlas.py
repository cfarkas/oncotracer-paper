"""Build the human ChIP reference and reserve the cell deconvolution markers."""

from pathlib import Path
import os
import h5py
import numpy as np
import pandas as pd
from scipy import sparse

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent
SC = ROOT / "Fig4/single_cell"
WORK = HERE / "work"
OUT = HERE / "source_data"
REFERENCE = Path(os.environ.get("SCRIPRO_HG38", "LocalDisk84a6b3205c64d291/SCRIPro/hg38_scripro.h5"))
GENOME = Path(
    os.environ.get(
        "LISA_HG38",
        "LocalDisk66e19dbc80814b23/anaconda3/envs/scripro/lib/python3.8/site-packages/lisa/genomes/hg38.genome",
    )
)
# LISA Genome.from_file orders chromosome names lexicographically, including X and Y.
chrom = pd.read_table(GENOME, header=None, names=["chr", "size"]).sort_values("chr").set_index("chr")
nwin = (chrom["size"] + 999) // 1000
OFFSET = (nwin.cumsum() - nwin).to_dict()
N = int(nwin.sum())
LENGTH = int(nwin.drop(["chrX", "chrY"]).sum())
assert N == 3088281 and OFFSET["chrX"] == LENGTH


def save(df, name):
    df.to_csv(OUT / (name + ".tsv"), sep="\t", index=False, float_format="%.10g")


def windows(d):
    return (d.chrom.map(OFFSET) + d.start // 1000).to_numpy(dtype="i4")


def markers():
    # Drop a whole kilobase even if only one CpG in it estimates a fraction.
    mask = np.zeros(N, bool)
    ix = np.load(
        ROOT / "Fig4/blood_strategies/adult_bulk_vae/run_20261201/observations/final/panel.npz"
    )["ix"]
    assert len(ix) == 9496
    reg = pd.read_table(ROOT / "Fig4/blood_menet/refined_20261121/inputs/candidate_regions.tsv").iloc[
        ix
    ]
    assert (reg.start // 1000 == (reg.end - 1) // 1000).all()
    mask[windows(reg)] = True
    for path in [
        ROOT / "Fig4/inputs/brain_tian.tsv",
        SC / "inputs/atlases/sc_zhou_cns38.tsv",
        SC / "inputs/atlases/sc_zhou_pbmc12.tsv",
    ]:
        mask[windows(pd.read_table(path))] = True
    mask[LENGTH:] = True
    return mask


def index():
    tracks = WORK / "chip_tracks.tsv"
    if not tracks.exists():
        with h5py.File(REFERENCE, "r") as f:
            group = f["factor_binding/ChIP-seq"]
            d = pd.DataFrame([dict(id=k, **dict(group[k].attrs)) for k in group])
            d.to_csv(tracks, sep="\t", index=False)
    d = pd.read_table(tracks, dtype=str, keep_default_na=False)
    # The HDF5 hierarchy also stores motif predictions under ChIP-seq. Exclude them.
    d = d[(d.tissue != "motif") & ~d.id.str.endswith("_motif")]
    assert len(d) == 2314 and d.id.str.isnumeric().all()
    candidates = set(pd.read_table(ROOT / "Fig5/source_data/tf_native.tsv").tf.str.upper())
    return d[d.factor.isin(candidates)]


def build():
    tracks = index()
    mask = markers()
    metadata = []
    rows = []
    with h5py.File(REFERENCE, "r") as f:
        assert f["rp_maps/basic_10K"].attrs["shape"][1] == N
        group = f["factor_binding/ChIP-seq"]
        for factor, d in tracks.groupby("factor"):
            if len(d) < 2:
                continue
            counts = np.zeros(N, dtype="u2")
            for channel in d.id:
                ds = group[channel]
                assert ds.attrs["factor"] == factor and ds.attrs["tissue"] != "motif"
                a = ds[:]
                assert a.min() >= 0 and a.max() < N
                counts[np.unique(a)] += 1
            # Shared windows can come from differently sourced experiments.
            ids = np.flatnonzero((counts >= 2) & ~mask)
            if len(ids) < 250:
                continue
            rows.append(sparse.csr_matrix((np.ones(len(ids), "i4"), ids, [0, len(ids)]), shape=(1, N)))
            metadata.append(dict(factor=factor, tracks=len(d), windows=len(ids), ids=",".join(d.id)))
    panel = sparse.vstack(rows, format="csr")
    # Use two flanks 5 kb from each bin. Collapse duplicates. Exclude bins positive for
    # the same factor, chromosome edges and all windows reserved for deconvolution.
    output = []
    cumulative = np.cumsum(nwin.to_numpy())
    for row in panel:
        ids = row.indices
        adj = np.unique(np.r_[ids - 5, ids + 5])
        adj = adj[(adj >= 0) & (adj < LENGTH)]
        adj = adj[
            ~mask[adj]
            & ~np.isin(adj, ids)
            & (np.abs(adj[:, None] - cumulative).min(axis=1) > 5)
            & (adj >= 5)
        ]
        output.append(sparse.csr_matrix((np.ones(len(adj), "i4"), adj, [0, len(adj)]), shape=(1, N)))
    flanks = sparse.vstack(output, format="csr")
    assert panel.multiply(flanks).nnz == 0
    combined = sparse.vstack([panel, flanks], format="csr")
    assert not mask[combined.indices].any()
    sparse.save_npz(WORK / "reference.npz", combined)
    frame = pd.DataFrame(metadata).assign(flanks=flanks.getnnz(axis=1))
    save(frame, "scri_pro_regions")
    print(
        "Factors",
        len(frame),
        "distinct windows",
        len(np.unique(panel.indices)),
        "masked autosomal bins",
        mask[:LENGTH].sum(),
    )


def zhou():
    ref = sparse.load_npz(WORK / "reference.npz")
    factors = pd.read_table(OUT / "scri_pro_regions.tsv").factor
    selected = (
        pd.read_table(SC / "source_data/zhou_reference_usage.tsv")
        .query('usage=="fitted_reference_subtype"')
        .copy()
    )
    assert selected.fitted_domain.value_counts().to_dict() == {"blood": 12, "CNS": 38}
    bed = pd.read_table(SC / "inputs/array_markers.bed", header=None, names=["chrom", "start", "end"])
    values = np.array(
        [np.load(SC / f"cache/zhou_candidates/zhou_{k}.npz")["beta"] for k in selected.subtype]
    )
    assert values.shape == (50, len(bed))
    # Verify that order and orientation match the marker sets used for Figure 4.
    for key in ["sc_zhou_pbmc12", "sc_zhou_cns38"]:
        df = pd.read_table(SC / f"inputs/atlases/{key}.tsv")
        j = pd.Index(bed.chrom + ":" + bed.start.astype(str)).get_indexer(df.marker_id)
        assert j.min() >= 0
        for c in df.columns[4:]:
            v = values[selected.subtype.eq(c).values][0, j]
            np.testing.assert_allclose(v[np.isfinite(v)], df[c].to_numpy()[np.isfinite(v)], atol=0.0001)
    rows = []
    for domain, info in selected.groupby("fitted_domain"):
        # All states in the comparison use exactly the same observed CpGs.
        x = values[selected.fitted_domain.eq(domain).values]
        keep = np.isfinite(x).all(axis=0)
        z = x[:, keep].astype(float)
        design = ref[:, windows(bed)[keep]]
        counts = design.getnnz(axis=1)
        avg = design @ z.T / np.maximum(1, counts)[:, None]
        a, b = np.split(avg, 2)
        na, nb = np.split(counts, 2)
        profile = 100 * (a - b)
        deviation = profile - profile.mean(axis=1, keepdims=True)
        for j, unit in enumerate(info.itertuples()):
            rows.append(
                pd.DataFrame(
                    dict(
                        domain=domain,
                        subtype=unit.subtype,
                        cell=unit.label,
                        reference_nuclei=unit.profile_cells,
                        factor=factors,
                        sites=na,
                        background=nb,
                        beta_pct=100 * a[:, j],
                        flank_pct=100 * b[:, j],
                        difference_pp=profile[:, j],
                        deviation_pp=deviation[:, j],
                        eligible=(na >= 100) & (nb >= 100),
                    )
                )
            )
        print(
            domain,
            "shared sites",
            keep.sum(),
            "adequately covered factors",
            ((na >= 100) & (nb >= 100)).sum(),
        )
    save(pd.concat(rows), "reference_cell_factors")


if __name__ == "__main__":
    build()
    zhou()
