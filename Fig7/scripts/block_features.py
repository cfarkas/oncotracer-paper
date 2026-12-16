"""Describe candidates and quantify same-molecule five-CpG patterns without calling them blocks."""

from scipy import sparse
from scipy.stats import binomtest, false_discovery_control
import pandas as pd
import numpy as np
from haplotypes import COORD, CHROM, META, BLOCK, WORK, CACHE, OUT, EXTERNAL, save, profiles
from atlas import windows


def intervals(key, offset):
    d = pd.read_table(BLOCK / (key + ".txt.gz"), header=None, usecols=list(range(offset, offset + 3)))
    d.columns = ["chrom", "a", "b"]
    return d


def annotate():
    seg = intervals("genomicSuperDups", 1)
    isl = intervals("cpgIslandExt", 1)
    tss = pd.read_table(BLOCK / "refseq_tss.tsv")
    b = pd.read_table(OUT / "candidate_blocks.tsv")

    def hit(track, r):
        return ((track.chrom == f"chr{r.chrom}") & (track.a < r.end) & (track.b > r.start)).any()

    unit = dict(profiles("local"))
    ext = dict(profiles("public"))
    details = []
    for r in b.itertuples():
        g = tss[tss.chrom == r.chrom]
        nearest = g.loc[(g.pos - (r.start + r.end) / 2).abs().idxmin()]
        cnter = int((r.start + r.end) / 2)
        i = r.index
        for study, src in [("This Study", unit), ("ONT 2026.11", ext)]:
            for s, arr in src.items():
                code = int(arr[i]) - 1
                status = "" if code < 0 else f"{code&31:05b}"[::-1]
                hm = "" if code < 0 else f"{code>>5:05b}"[::-1]
                details.append(dict(block=r.block, study=study, unit=s, haplotype=status, hydroxy=hm))
        j = r.Index
        b.loc[j, "nearest_TSS"] = nearest.gene
        b.loc[j, "distance_bp"] = int(abs(cnter - nearest.pos))
        b.loc[j, "promoter_1kb"] = abs(cnter - nearest.pos) <= 1000
        b.loc[j, "island"] = hit(isl, r)
        b.loc[j, "segmental_duplication"] = hit(seg, r)
    b.distance_bp = b.distance_bp.astype(int)
    save(b, "annotated_blocks")
    save(pd.DataFrame(details), "block_read_patterns")
    print(b[["block", "nearest_TSS", "distance_bp", "segmental_duplication"]].to_string(index=False))
    z = np.load(WORK / "screen.npz")
    hits = pd.read_table(OUT / "linked_windows.tsv")
    assert len(z["tested"]) == len(z["coverage"])
    save(
        pd.DataFrame(
            dict(
                screen=["covered", "variable", "linked", "merged", "nonduplicated"],
                n=[
                    len(z["tested"]),
                    len(z["vary"]),
                    len(hits),
                    len(b),
                    int(b.segmental_duplication.eq(False).sum()),
                ],
            )
        ),
        "block_screen",
    )


def lookup():
    # For a complete five-CpG pattern, MHL weights fully modified subsequences
    # of length k by k. The denominator is 1+2+3+4+5.
    patterns = (np.arange(32)[:, None] >> np.arange(5)) & 1
    mhl = np.zeros(32)
    for k in range(1, 6):
        mhl += k * np.lib.stride_tricks.sliding_window_view(patterns, k, axis=1).all(2).mean(1) / 15
    assert np.allclose(mhl[[0, 31]], [0, 1])
    return np.c_[
        np.ones(32),
        patterns.mean(1),
        mhl,
        np.ptp(patterns, axis=1),
    ]


def landscape(external=EXTERNAL, public_cache=CACHE, publish=save):
    # Fixed disjoint genomic sets prevent a molecule with ten adjacent calls from
    # generating six overlapping observations. No linkage assumption enters this panel.
    reg = sparse.load_npz(WORK / "reference.npz")
    factors = pd.read_table(OUT / "scri_pro_regions.tsv").factor
    slots = []
    for c in range(1, 23):
        first, last = CHROM.searchsorted([c, c + 1])
        j = np.arange(first, last - 4, 5)
        j = j[(COORD[j + 4] + 2 - COORD[j]) <= 500]
        slots.append(j)
    idx = np.concatenate(slots)
    tab = pd.DataFrame(dict(chrom=np.char.add("chr", CHROM[idx].astype(str)), start=COORD[idx]))
    end = tab.copy()
    end["start"] = COORD[idx + 4] + 1
    same = windows(tab) == windows(end)
    design = reg[:, windows(tab)[same]]
    metrics = lookup()
    genome = []
    regional = []
    hist = []
    cohort = dict(zip(META["sample"], META.group))
    for sample in [*cohort, *external]:
        p = (
            np.load((public_cache if sample in external else CACHE) / (sample + ".npy"), mmap_mode="r")[
                idx
            ].astype("i4")
            - 1
        )
        ok = p >= 0
        tag = p & 31
        feature = metrics[tag]
        feature[~ok] = 0
        h = np.bincount(tag[ok], minlength=32)
        study = "This Study" if sample in cohort else "ONT 2026.11"
        info = dict(study=study, sample=sample, cohort=cohort.get(sample, "External"))
        hist.extend(dict(**info, haplotype=f"{j:05b}"[::-1], count=n) for j, n in enumerate(h))
        genome.append(
            dict(
                **info,
                covered=ok.sum(),
                unmodified=h[0],
                fully_modified=h[-1],
                mixed=h[1:-1].sum(),
                discordant_pct=100 * h[1:-1].sum() / ok.sum(),
                mean_pct=100 * feature[:, 1].sum() / ok.sum(),
                mhl=feature[:, 2].sum() / ok.sum(),
                hydroxy_pct=100 * ((p[ok] >> 5) > 0).mean(),
            )
        )
        a, b = np.split(design @ feature[same], 2)
        df = pd.DataFrame(
            dict(**info, factor=factors, observed=a[:, 0].astype(int), background=b[:, 0].astype(int))
        )
        for key, i in [("modified", 1), ("mhl", 2), ("discordant", 3)]:
            df[key + "_pct"] = 100 * a[:, i] / np.where(a[:, 0] > 0, a[:, 0], np.nan)
            df[key + "_flank"] = 100 * b[:, i] / np.where(b[:, 0] > 0, b[:, 0], np.nan)
            df[key + "_diff"] = df[key + "_pct"] - df[key + "_flank"]
        df["eligible"] = (df.observed >= 30) & (df.background >= 30)
        regional.append(df)
    regions = pd.concat(regional)
    publish(pd.DataFrame(genome), "same_read_summary")
    publish(pd.DataFrame(hist), "pattern_counts")
    publish(regions, "factor_haplotypes")
    print(
        "Windows",
        len(idx),
        "within a bin",
        same.sum(),
        "eligible factors",
        regions.groupby("sample").eligible.sum().describe(),
    )
    d = regions.query('eligible and study=="This Study"').copy()
    d["donor"] = d["sample"].map(META.set_index("sample").donor)
    # Average the two CNS libraries before inference. Each donor receives one vote.
    a = d.groupby(["factor", "donor"]).discordant_diff.mean().reset_index()
    ext = regions.query('eligible and study=="ONT 2026.11"')
    rows = []
    for factor, g in a.groupby("factor"):
        t = g.discordant_diff
        y = ext.loc[ext.factor == factor, "discordant_diff"]
        if len(t) < 15:
            continue
        nonzero = t[t != 0]
        p = binomtest((nonzero > 0).sum(), len(nonzero)).pvalue
        rows.append(
            dict(
                factor=factor,
                n=len(t),
                median_pp=t.median(),
                lower=t.quantile(0.25),
                upper=t.quantile(0.75),
                positive=(t > 0).sum(),
                negative=(t < 0).sum(),
                p=p,
                public_n=len(y),
                public_median_pp=y.median(),
            )
        )
    q = pd.DataFrame(rows)
    q["q"] = false_discovery_control(q.p)
    publish(q, "factor_discordance_tests")
    print("Factor associations", len(q), sum(q.q < 0.05))


if __name__ == "__main__":
    annotate()
    landscape()
