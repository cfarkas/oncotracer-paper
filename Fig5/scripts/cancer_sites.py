"""Donor-level contrasts at predicted motif centers and coverage-selected read examples."""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pysam
from scipy.stats import false_discovery_control

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "Fig5/scripts"), str(ROOT / "analyses/regulatory_context/scripts")]
from diagnoses import screen
from tf_common import load, positions, states, ROUTE, FASTA
from tf_intervals import genome, WIDTH, META_PWM

OUT = ROOT / "Fig5/source_data"
META = load("tf_coverage").set_index("sample")
GROUPS = ["Control", "ALL", "AML", "CNS"]
TESTS = [("ALL", "Control"), ("AML", "Control"), ("CNS", "Control"), ("ALL", "CNS")]


def save(df, k):
    OUT.mkdir(exist_ok=True)
    df.to_csv(OUT / (k + ".tsv"), sep="\t", index=False, float_format="%.11g")


def contrasts():
    data = load("tf_native")
    data["donor"] = data["sample"].map(META.donor)
    df = data.groupby(["group", "donor", "matrix", "tf"])[["center_n", "center_m", "center_h"]].sum()
    result = []
    for mark, v in [("5mC", "center_m"), ("5hmC", "center_h")]:
        frac = 100 * df[v] / df.center_n.where(df.center_n >= 20)
        matrix = frac.unstack(["matrix", "tf"])
        for one, two in TESTS:
            result.append(screen(matrix, one, two).assign(mark=mark))
    tests = pd.concat(result, ignore_index=True)
    assert len(tests) == 754 * 8
    tests["q"] = false_discovery_control(tests.p)
    save(tests, "cancer_contrasts")
    print(tests.groupby(["mark", "first", "second"]).q.agg(["min", lambda a: (a < 0.05).sum()]), flush=True)
    s = tests[tests.mark == "5mC"]
    selected = []
    for one, two in TESTS:
        rows = s[(s["first"] == one) & (s.second == two)].sort_values(["p", "matrix"])
        print(one, two, rows[["matrix", "tf", "p", "q", "delta_pp"]].head(4).to_string(index=False), flush=True)
        selected.extend(rows.matrix.iloc[:3].tolist())
    return list(dict.fromkeys(selected))


def candidates(keys):
    # Rank representative sites without looking at methylation. For each motif,
    # maximize the least-covered group, then total donor coverage and CpG density.
    keep = META_PWM.index[META_PWM.matrix.isin(keys)].to_numpy()
    choices = []
    for c in range(1, 23):
        seq, hits = genome(c)
        sel = hits[np.isin(hits["motif"], keep)]
        center = sel["start"].astype(int) + WIDTH[sel["motif"]] // 2
        cp = np.flatnonzero((seq[:-1] == 67) & (seq[1:] == 71))
        # Require a CpG in the actual motif and at least 8 in the same 200-bp center.
        count = cp.searchsorted(center + 99) - cp.searchsorted(center - 100)
        valid = (cp.searchsorted(sel["start"] + WIDTH[sel["motif"]] - 1) > cp.searchsorted(sel["start"])) & (
            count >= 8
        )
        center, count, sel = center[valid], count[valid], sel[valid]
        coverage = {d: np.zeros(len(sel), bool) for d in META.donor.unique()}
        for sid, r in META.iterrows():
            raw = positions(sid)
            chrom = raw["chr"]
            # Cached calls are in BAM order. Sort across overlapping reads.
            piece = raw[chrom.searchsorted(c) : chrom.searchsorted(c + 1)]
            assert len(piece) == 0 or (piece["chr"] == c).all()
            pos = np.sort(piece["pos"][states(piece) > 0])
            coverage[r.donor] |= pos.searchsorted(center + 99) - pos.searchsorted(center - 100) >= 4
        hits = pd.DataFrame(
            {
                g: np.sum([coverage[d] for d in META.loc[META.group == g, "donor"].unique()], axis=0)
                for g in GROUPS
            }
        )
        hits["min_donors"] = hits.min(axis=1)
        hits["total"] = hits[GROUPS].sum(axis=1)
        hits["cpg_count"] = count
        hits["center"] = center
        hits["chrom"] = c
        hits["matrix"] = META_PWM.matrix.to_numpy()[sel["motif"]]
        hits["width"] = WIDTH[sel["motif"]]
        choices.append(hits)
    x = pd.concat(choices, ignore_index=True)
    order = ["min_donors", "total", "cpg_count", "chrom", "center"]
    x = x.sort_values(order, ascending=[False, False, False, True, True]).groupby("matrix").head(4)
    save(x, "candidate_sites")
    print(x.groupby("matrix").head(1).to_string(index=False), flush=True)


def reads():
    from types import SimpleNamespace
    from tf_zeb import alignment

    # Top 5mC motif for ALL vs controls (matrix ID breaks ties) and CNS vs controls.
    x = pd.read_table(OUT / "candidate_sites.tsv")
    contrasts = pd.read_table(OUT / "cancer_contrasts.tsv")
    top = (
        contrasts[(contrasts.mark == "5mC") & (contrasts.second == "Control")]
        .sort_values(["p", "matrix"])
        .groupby("first")
        .head(1)
    )
    blocks = []
    tracks = []
    with pysam.FastaFile(FASTA) as genome:
        for t in top[top["first"].isin(["ALL", "CNS"])].itertuples():
            site = x[x.matrix == t.matrix].iloc[0]
            chrom = f"chr{site.chrom}"
            p = SimpleNamespace(
                summit=int(site.center), motif=int(site.center - site.width // 2), width=int(site.width)
            )
            ref = genome.fetch(chrom, p.summit - 400, p.summit + 401).upper()
            best = {}
            for sid, d in META.iterrows():
                with pysam.AlignmentFile(ROUTE[sid], "rb") as bam:
                    for r in bam.fetch(chrom, p.summit, p.summit + 1):
                        a = alignment(r, p, ref)
                        if not a:
                            continue
                        n = sum(-100 <= o < 99 for o, state in a["points"])
                        if n < 4:
                            continue
                        if d.donor not in best or n > best[d.donor]["center_calls"]:
                            best[d.donor] = dict(sample=sid, group=d.group, center_calls=n, **a)
            for donor, a in best.items():
                pos = a.pop("points")
                segments = a.pop("blocks")
                info = dict(
                    matrix=t.matrix, tf=t.tf, chrom=site.chrom, center=p.summit, width=p.width, donor=donor, **a
                )
                tracks.extend(dict(**info, offset_bp=o, state=state) for o, state in pos)
                blocks.extend(dict(**info, lo=l, hi=h) for l, h in segments)
    save(pd.DataFrame(tracks), "cancer_calls")
    save(pd.DataFrame(blocks), "cancer_alignments")
    print(pd.DataFrame(tracks).groupby(["tf", "group"]).donor.nunique())


if __name__ == "__main__":
    if "--reads-only" not in sys.argv:
        candidates(contrasts())
    reads()
