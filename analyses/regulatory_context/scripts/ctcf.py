"""CTCF occupancy after loss of methylation, annotated independently of the tumor series."""

from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, false_discovery_control, wilcoxon
from coordinates import alignment
from shared import grid, data
from tf_common import positions, states, META
from tf_intervals import genome, META_PWM, WIDTH

HOME = Path(__file__).resolve().parents[1]
PUB = HOME.parent / "clinical_associations/results"
TSS = pd.read_table(HOME.parents[1] / "Fig5/raw_data/regulatory/refseq_tss.tsv")
INTERVALS = alignment()
ID = META_PWM.index[META_PWM.matrix == "MA0139.1"].item()


def table(x, name):
    x.to_csv(HOME / "results" / (name + ".tsv"), index=False, sep="\t", float_format="%.11g")


def motif(c):
    _, hits = genome(c)
    x = pd.DataFrame(hits[hits["motif"] == ID]).sort_values("start")
    # Thin overlapping sites by the reference sequence score alone.
    x = x.loc[x.groupby((x.start.diff() < 200).eq(False).cumsum()).score.idxmax()]
    pos = x.start.to_numpy().astype(int) + WIDTH[ID] // 2
    tss = TSS.loc[TSS.chrom == c].sort_values("pos").reset_index(drop=True)
    starts = tss.pos.to_numpy()
    j = np.clip(starts.searchsorted(pos), 1, len(tss) - 1)
    j -= abs(pos - starts[j - 1]) <= abs(pos - starts[j])
    block = np.array(sorted(INTERVALS["chr" + str(c)]))
    i = block[:, 0].searchsorted(pos - 75, side="right") - 1
    valid = (i >= 0) & (pos + 75 <= block[i, 1]) & (pos - 75 >= block[i, 0])
    out = pd.DataFrame(
        dict(
            chrom=c,
            pos=pos,
            old=pos + block[i, 2],
            gene=tss.gene.to_numpy()[j],
            tss=starts[j],
            distance=abs(pos - starts[j]),
        )
    )
    return out[valid]


def bed(id):
    (file,) = (HOME / "inputs").glob(f"GSM1224{id:03d}_*")
    x = pd.read_table(file, header=None)
    x = x[x[0].isin(["chr" + str(i) for i in range(1, 23)])].copy()
    x["chrom"] = x[0].str.slice(3).astype(int)
    return x.sort_values(["chrom", 1])


def overlaps(ref, key, start, end):
    x = bed(key)
    # Count overlaps even when adjacent peak intervals overlap one another.
    for c, s in ref.groupby("chrom"):
        b = x[x.chrom == c]
        k = b[1].values.searchsorted(s[end].values) - np.sort(b[2]).searchsorted(
            s[start].values, side="right"
        )
        yield pd.Series(k > 0, index=s.index)


def paired_bs(ref):
    # One average per locus, restricted to CpGs assayed in both conditions.
    def measured(id):
        x = bed(id)
        return x.loc[x[6] >= 8].groupby(["chrom", 1])[4].mean()

    q = (
        pd.concat([measured(670), measured(671)], axis=1, keys=["mock", "aza"])
        .dropna()
        .reset_index()
    )
    for c, s in ref.groupby("chrom"):
        b = q[q.chrom == c]
        lo, hi = (b[1].values.searchsorted(s.old.values + d) for d in [-75, 74])
        ref.loc[s.index, "paired_CpGs"] = hi - lo
        for col in ["mock", "aza"]:
            total = np.r_[0.0, np.cumsum(b[col])]
            ref.loc[s.index, col] = (
                100 * (total[hi] - total[lo]) / np.where(hi > lo, hi - lo, np.nan)
            )


def reference():
    with ProcessPoolExecutor(5) as pool:
        frame = pd.concat(pool.map(motif, range(1, 23)), ignore_index=True)
    # Exclude overlapping projected windows.
    frame = frame.sort_values(["chrom", "old"]).reset_index(drop=True)
    delta = frame.groupby("chrom").old.diff()
    frame = frame[~(delta.lt(150) | delta.shift(-1).lt(150))].copy()
    frame["a"], frame["b"] = frame.old, frame.old + 1
    records = []
    for line, pre, post in [
        ("K562", [656, 657, 658], [659, 660]),
        ("HCT116", [649, 650, 651], [654, 655]),
    ]:

        def support(ids):
            return sum(pd.concat(overlaps(frame, k, "a", "b")).astype(int) for k in ids)

        x = frame.assign(pre=support(pre), post=support(post), line=line)
        x = x[(x.post == 2) & (x.pre != 1)].copy()
        x["binding"] = np.where(x.pre == 0, "Gained", "Retained")
        x["context"] = np.where(x.distance <= 2500, "Promoter", "Distal")
        if line == "K562":
            paired_bs(x)
        else:
            # Only promoter TSSs that also map through intact chain blocks.
            for c, s in x[x.context.eq("Promoter")].groupby("chrom"):
                blocks = np.array(sorted(INTERVALS["chr" + str(c)]))
                k = blocks[:, 0].searchsorted(s.tss - 1000, side="right") - 1
                ok = (k >= 0) & (blocks[k, 1] >= s.tss + 1001)
                x.loc[s.index[ok], "t19"] = s.tss[ok] + blocks[k[ok], 2]
            subset = x.dropna(subset=["t19"]).copy()
            subset["u"], subset["v"] = subset.t19 - 1000, subset.t19 + 1001
            for key, lab in [(664, "ac_wt"), (665, "ac_dko")]:
                x[lab] = pd.concat(overlaps(subset, key, "u", "v")).astype(int)
        records.append(x.drop(columns=["a", "b"]))
    ref = pd.concat(records, ignore_index=True)
    table(ref, "ctcf_peaks")
    return ref


def summarize(ref):
    # Use one independent TSS, excluding promoters with discordant peak classifications.
    y = ref.dropna(subset=["ac_wt"]).copy()
    y = y[y.groupby(["chrom", "tss"]).binding.transform("nunique").eq(1)]
    y = y.drop_duplicates(["chrom", "tss"])
    t = y[y.ac_wt.eq(0)]
    tab = pd.crosstab(t.binding, t.ac_dko).reindex(
        index=["Gained", "Retained"], columns=[1, 0], fill_value=0
    )
    odds, p = fisher_exact(tab)
    print("H3K27ac at initially unmarked TSSs", tab, odds, p)
    z = tab.reset_index()
    z.columns = ["binding", "acquired", "absent"]
    table(z.assign(odds_ratio=odds, p=p), "ctcf_acetylation")
    result = []
    x = ref[ref.line == "K562"].copy()
    print(
        x.groupby(["context", "binding"]).agg(
            sites=("pos", "size"),
            paired=("mock", "count"),
            mock=("mock", "median"),
            aza=("aza", "median"),
        )
    )
    for (context, group), g in x.dropna(subset=["mock", "aza"]).groupby(["context", "binding"]):
        result.append(
            dict(
                context=context,
                binding=group,
                sites=len(g),
                pre=g.mock.median(),
                post=g.aza.median(),
                change=(g.aza - g.mock).median(),
                p=wilcoxon(g.aza - g.mock).pvalue,
            )
        )
    out = pd.DataFrame(result)
    table(out.assign(q=false_discovery_control(out.p)), "ctcf_bisulfite")


def quantify(ref, suffix=""):
    # Apply fixed K562 peak classes to every donor without reading their outcomes.
    x = ref[ref.line == "K562"]
    pubs = pd.read_table(PUB / "external_clinical.tsv")
    coord = grid()
    offset = coord[:, 0].searchsorted(np.arange(1, 24))
    markers = {}
    for (context, binding), g in x.groupby(["context", "binding"]):
        markers[context, binding] = [(c, s.pos.to_numpy()) for c, s in g.groupby("chrom")]
    rows = []
    for study, meta in [("This Study", META.query("group!='CNS'")), ("GSE280090", pubs)]:
        for sid in meta["sample"]:
            if study == "This Study":
                a = positions(sid)
                y = states(a)
                offsets = a["chr"].searchsorted(np.arange(1, 24))
            else:
                arr = data(sid)
            bychrom = {}
            for c in range(1, 23):
                if study == "This Study":
                    sel = slice(*offsets[c - 1 : c + 1])
                    at = a["pos"][sel]
                    val = y[sel]
                    order = at.argsort()
                    counts = np.stack([val > 0, val > 1], axis=1)[order]
                    at = at[order]
                else:
                    sel = slice(*offset[c - 1 : c + 1])
                    at = coord[sel, 1]
                    n, m, h = arr[sel].astype("i4").T
                    counts = np.stack([n, m + h], axis=1)
                bychrom[c] = at, np.vstack([[0, 0], np.cumsum(counts, axis=0, dtype=np.int32)])
            for (context, binding), groups in markers.items():
                counts = []
                for c, p in groups:
                    at, cum = bychrom[c]
                    counts.append(cum[at.searchsorted(p + 74)] - cum[at.searchsorted(p - 75)])
                n, v = np.vstack(counts).T
                rows.append(
                    dict(
                        study=study,
                        sample=sid,
                        context=context,
                        binding=binding,
                        covered=int((n > 0).sum()),
                        calls=n.sum(),
                        modified=v.sum(),
                        pct=100 * v.sum() / n.sum() if n.sum() >= 20 else np.nan,
                    )
                )
    frame = pd.DataFrame(rows)
    table(frame, "ctcf_donors" + suffix)
    tests = []
    for (study, ctx), g in frame.groupby(["study", "context"]):
        y = g.pivot(index="sample", columns="binding", values="pct").dropna()
        d = y.Gained - y.Retained
        tests.append(
            dict(
                study=study,
                context=ctx,
                donors=len(y),
                gained=y.Gained.median(),
                retained=y.Retained.median(),
                higher=(d > 0).sum(),
                effect=d.median(),
                p=wilcoxon(d).pvalue,
            )
        )
    t = pd.DataFrame(tests)
    t["q"] = false_discovery_control(t.p)
    print(t.to_string(index=False))
    table(t, "ctcf_tests" + suffix)


if __name__ == "__main__":
    ref = reference()
    summarize(ref)
    quantify(ref)
