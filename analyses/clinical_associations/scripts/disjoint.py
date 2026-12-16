"""Sensitivity test for shared inputs. Remove every EB50 marker interval from the Ebf2 score."""

from concurrent.futures import ProcessPoolExecutor
from scipy import sparse
from common import PAPER, WORK, EXT, local, result, write, np, pd
from shared import grid, data
from tf_common import states, positions

base = PAPER / "Fig4"
ix = np.load(base / "blood_strategies/adult_bulk_vae/run_20261201/observations/final/panel.npz")["ix"]
regions = pd.read_table(base / "blood_menet/refined_20261121/inputs/candidate_regions.tsv").iloc[ix]
motifs = local("tf_reference")
i = motifs.loc[motifs.matrix == "MA1604.1", "index"].item()
ours = result("molecules")
pub = result("external_clinical")


def counts(c):
    x = grid()
    start, end = x[:, 0].searchsorted([c, c + 1])
    pos = x[start:end, 1]
    bed = regions[regions.chrom == f"chr{c}"].sort_values("start")
    # A CpG occupies two bases.
    exclude = bed.start.to_numpy().searchsorted(pos + 1, "right") > bed.end.to_numpy().searchsorted(
        pos, "right"
    )
    mat = sparse.load_npz(WORK / f"motifs{c}.npz")
    bins = mat[[i, i + len(motifs)]]
    rows = []
    for s in [*ours["sample"], *pub["sample"]]:
        if s.startswith("GSM"):
            n, m, h = data(s)[start:end].astype("i4").T
            z = np.column_stack([n, m + h])
        else:
            calls = positions(s)
            lo, hi = calls["chr"].searchsorted(np.array([c, c + 1], "u1"))
            a = calls[lo:hi]
            at = pos.searchsorted(a["pos"])
            code = states(a)
            z = np.column_stack([np.bincount(at[code >= t], minlength=len(pos)) for t in (1, 2)])
        rows.append([bins @ z, bins @ np.where(exclude[:, None], 0, z)])
    return np.array(rows, dtype="i8")


if __name__ == "__main__":
    with ProcessPoolExecutor(5) as pool:
        z = sum(pool.map(counts, range(1, 23)))
    output = []
    for name, a, subset in [("local", ours, z[: len(ours)]), ("external", pub, z[len(ours) :])]:
        beta = 100 * subset[:, :, :, 1] / subset[:, :, :, 0]
        delta = beta[:, :, 0] - beta[:, :, 1]
        full = pd.read_pickle(WORK / (name + "_motif.pkl"))["MA1604.1|Ebf2|modified|center_minus_flank"]
        np.testing.assert_allclose(delta[:, 0], full.loc[a["sample"]], atol=1e-7)
        b = a[["sample", "b_eb50"]].assign(
            source=name,
            all_sites=delta[:, 0],
            disjoint=delta[:, 1],
            removed=subset[:, 0, :, 0].sum(1) - subset[:, 1, :, 0].sum(1),
        )
        print(name, b[["b_eb50", "all_sites", "disjoint"]].corr().iloc[0].round(4).to_dict())
        output.append(b)
    write(pd.concat(output), "ebf2_disjoint")
