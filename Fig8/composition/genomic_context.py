"""Measure modification separately from genomic distribution in two blood cohorts."""

from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
ROOT = HERE.parents[1]
REGISTRY = ROOT / "Fig8/raw_data/GRCh38-cCREs.V4.bed"
URL = "https://downloads.wenglab.org/Registry-V4/GRCh38-cCREs.bed"
CCRE_SHA = "a292aea64edea7efbef275140b78116efdef1bea5b729dc9e5513421dc868dda"
REFSEQ_SHA = "7a475ea2f4410a99ffd234dd3fef534306de5f78f6257692544ad83bd2529e97"

# Resolve overlap once for the figure. Report the unrestricted overlaps separately.
CONTEXT = ["Promoter", "Enhancer", "5′ UTR", "Coding exon", "Intron", "3′ UTR", "Other"]
FEATURES = [
    "Promoter",
    "Proximal enhancer",
    "Distal enhancer",
    "5′ UTR",
    "Coding exon",
    "3′ UTR",
    "Gene body",
]
CHROM = {f"chr{i}": i for i in range(1, 23)}


def annotations():
    from tf_promoters import REF

    if not REGISTRY.exists():
        REGISTRY.parent.mkdir(exist_ok=True)
        with urlopen(URL, timeout=120) as response:
            data = response.read()
        if sha256(data).hexdigest() != CCRE_SHA:
            raise ValueError(
                "The SCREEN release changed. Supply the V4 file recorded in the study."
            )
        REGISTRY.write_bytes(data)
    assert sha256(REGISTRY.read_bytes()).hexdigest() == CCRE_SHA
    assert sha256(REF.read_bytes()).hexdigest() == REFSEQ_SHA
    enh = pd.read_table(
        REGISTRY,
        header=None,
        usecols=[0, 1, 2, 5],
        names=["chrom", "start", "end", "kind"],
    )
    assert len(enh) == 2348854
    enh = enh[enh.kind.isin(["pELS", "dELS"]) & enh.chrom.isin(CHROM)]
    genes = pd.read_table(
        REF,
        header=None,
        usecols=[1, 2, 3, 4, 5, 6, 7, 9, 10],
        names=[
            "accession",
            "chrom",
            "strand",
            "start",
            "end",
            "cds_lo",
            "cds_hi",
            "left",
            "right",
        ],
    )
    genes = genes[
        genes.chrom.isin(CHROM)
        & genes.accession.str.startswith("NM_")
        & (genes.cds_lo < genes.cds_hi)
    ]
    assert len(genes) == 57047
    return genes.groupby("chrom"), enh.groupby("chrom")


def intervals(genes, enh):
    """Transcript coordinates are half-open. UTRs include exonic sequence only."""
    spans = {name: [] for name in FEATURES}
    for row in genes.itertuples():
        plus = row.strand == "+"
        spans["Gene body"].append((row.start, row.end))
        promoter = (row.start - 1000, row.start) if plus else (row.end, row.end + 1000)
        spans["Promoter"].append(promoter)
        left = map(int, row.left.rstrip(",").split(","))
        right = map(int, row.right.rstrip(",").split(","))
        for start, end in zip(left, right, strict=True):
            if start < row.cds_lo:
                spans["5′ UTR" if plus else "3′ UTR"].append(
                    (start, min(row.cds_lo, end))
                )
            if end > row.cds_hi:
                spans["3′ UTR" if plus else "5′ UTR"].append(
                    (max(start, row.cds_hi), end)
                )
            if start < row.cds_hi and end > row.cds_lo:
                spans["Coding exon"].append(
                    (max(row.cds_lo, start), min(row.cds_hi, end))
                )
    for typ, name in [("pELS", "Proximal enhancer"), ("dELS", "Distal enhancer")]:
        spans[name] = enh.loc[enh.kind == typ, ["start", "end"]].to_numpy()
    return spans


def annotate(pos, spans):
    # Test containment of the forward C using the CpG grid as a coordinate index.
    def inside(name):
        intervals = np.array(spans[name], dtype=np.int64).reshape(-1, 2)
        a, b = pos.searchsorted(intervals).T
        diff = np.bincount(a, minlength=len(pos) + 1) - np.bincount(
            b, minlength=len(pos) + 1
        )
        return np.cumsum(diff[:-1]) > 0

    raw = {name: inside(name) for name in FEATURES}
    raw["Enhancer"] = raw["Proximal enhancer"] | raw["Distal enhancer"]
    raw["Intron"] = raw["Gene body"] & ~(
        raw["5′ UTR"] | raw["3′ UTR"] | raw["Coding exon"]
    )
    # Prioritize regulatory annotations and UTRs over coding and intronic sequence.
    priority = ["Promoter", "Enhancer", "5′ UTR", "3′ UTR", "Coding exon", "Intron"]
    idx = np.select(
        [raw[k] for k in priority],
        [CONTEXT.index(k) for k in priority],
        default=CONTEXT.index("Other"),
    )
    raw["Other"] = idx == CONTEXT.index("Other")
    return idx, raw


def count(block, pos, flags):
    from tf_common import states

    code = states(block)
    keep = code > 0
    ix = np.searchsorted(pos, block["pos"][keep])
    np.testing.assert_array_equal(pos[ix], block["pos"][keep])
    # Each CpG contributes once even if several molecules cover the site.
    depth = np.bincount(ix, minlength=len(pos))
    methyl = np.bincount(ix[code[keep] == 2], minlength=len(pos))
    hydroxy = np.bincount(ix[code[keep] == 3], minlength=len(pos))
    return tally(depth, methyl, hydroxy, flags)


def tally(depth, methyl, hydroxy, flags):
    """Sum per-site percentages before grouping chromosomes and cohorts."""
    assert np.all(methyl + hydroxy <= depth)
    covered = depth > 0
    den = np.maximum(depth, 1)
    weights = [
        np.ones(len(depth), int),
        covered,
        depth,
        methyl,
        hydroxy,
        methyl / den,
        hydroxy / den,
    ]
    idx, overlap = flags
    exclusive = np.stack(
        [np.bincount(idx, weights=w, minlength=len(CONTEXT)) for w in weights], axis=1
    )
    inclusive = np.stack(
        [[w[mask].sum() for w in weights] for mask in overlap.values()]
    )
    return np.vstack([exclusive, inclusive])


def display_samples():
    """Use the same specimen codes as Figures 4 and 5, keeping internal keys for joins."""
    samples = pd.read_table(OUT / "marker_samples.tsv").sort_values("column")
    codes = pd.read_table(OUT / "genomic_context.tsv")[
        ["unit", "sample", "diagnosis"]
    ].drop_duplicates()
    people = samples.merge(codes, on=["unit", "diagnosis"], how="left", validate="1:1")
    assert (
        len(people) == 16
        and people["sample"].notna().all()
        and people["sample"].is_unique
    )
    return people


def study():
    from concurrent.futures import ThreadPoolExecutor
    from prepare import CACHE, PUBLIC, STUDIES, libraries, positions, save
    from tf_common import LENGTHS

    samples = pd.read_table(OUT / "coverage.tsv").set_index("unit")
    meta, _ = libraries()
    # Verify sample order against the archived Figure 8B data before matching any calls.
    np.testing.assert_array_equal(meta.index, np.load(CACHE / "counts.npz")["samples"])
    np.testing.assert_array_equal(samples[list(meta)].values, meta.values)
    samples["sample"] = meta.index
    local, public = STUDIES
    grid = np.load(PUBLIC / "coordinate_grid.npy", mmap_mode="r")
    genes, enh = annotations()
    raw = {
        u: positions(r["sample"]) for u, r in samples[samples.study == local].iterrows()
    }
    mapped = {
        u: np.memmap(PUBLIC / (r["sample"] + ".counts"), mode="r", dtype="<u2").reshape(
            len(grid), 3
        )
        for u, r in samples[samples.study == public].iterrows()
    }
    assert len(raw) == 16 and len(mapped) == 36
    cuts = np.arange(1, 24)
    edge = grid[:, 0].searchsorted(cuts)
    limits = {u: x["chr"].searchsorted(cuts) for u, x in raw.items()}
    totals = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for chrom, c in CHROM.items():
            start, end = edge[c - 1 : c + 1]
            pos = grid[start:end, 1].copy()
            assert np.all(np.diff(pos) > 0) and 0 <= pos[0] < pos[-1] < LENGTHS[c - 1]
            flags = annotate(
                pos, intervals(genes.get_group(chrom), enh.get_group(chrom))
            )

            def measure(uid):
                if uid in mapped:
                    # GSE280090 counts were mapped from GRCh37 to this CpG grid for Figure 7.
                    return tally(*mapped[uid][start:end].astype("i4").T, flags)
                lo, hi = limits[uid][c - 1 : c + 1]
                calls = raw[uid][lo:hi]
                assert (calls["chr"] == c).all()
                return count(calls, pos, flags)

            for uid, values in zip(
                samples.index, pool.map(measure, samples.index), strict=True
            ):
                totals[uid] = totals.get(uid, 0) + values
            print("Completed", chrom, flush=True)
    groups = [("Partition", x) for x in CONTEXT] + [("Overlap", x) for x in flags[1]]
    fig5 = pd.read_table(ROOT / "Fig5/source_data/tf_coverage.tsv").set_index("sample")
    fig7 = pd.read_table(PUBLIC.parent / "results/mapping.tsv").set_index("sample")
    rows = []
    for uid, data in totals.items():
        code = samples.loc[uid, "sample"]
        sums = data[: len(CONTEXT)].sum(axis=0)
        if uid in raw:
            ref = fig5.loc[
                code,
                [
                    "genome_possible",
                    "genome_covered",
                    "genome_n",
                    "genome_m",
                    "genome_h",
                ],
            ]
            np.testing.assert_array_equal(sums[:5], ref.to_numpy(int))
        else:
            ref = fig7.loc[code, ["mapped_sites", "mapped_calls"]]
            np.testing.assert_array_equal(sums[1:3], ref.to_numpy(int))
            np.testing.assert_array_equal(sums[2:5], mapped[uid].sum(0))
        for (scope, category), values in zip(groups, data, strict=True):
            possible, n, depth, m, h = map(int, values[:5])
            m_pct, h_pct = values[5:] * 100 / n
            rows.append(
                dict(
                    unit=uid,
                    sample=code,
                    diagnosis=samples.loc[uid, "diagnosis"],
                    scope=scope,
                    feature=category,
                    reference_cpg=possible,
                    measured_cpg=n,
                    calls=depth,
                    calls_5mc=m,
                    calls_5hmc=h,
                    coverage_pct=100 * n / possible,
                    share_measured_pct=100 * n / sums[1],
                    reference_share_pct=100 * possible / sums[0],
                    mean_5mc_pct=m_pct,
                    mean_5hmc_pct=h_pct,
                    modified_pct=m_pct + h_pct,
                )
            )
    counts = pd.DataFrame(rows)
    save("genomic_context", counts[counts.unit.isin(raw)])
    save("public_context", counts[counts.unit.isin(mapped)])
    print(len(rows), "sample annotations match the Figure 5 and 7 totals.")


if __name__ == "__main__":
    study()
