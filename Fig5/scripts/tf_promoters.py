"""Native methylation on single molecules across transcription starts and CTCF sites.

A molecule must have confident calls on both sides of the anchor within 1 kb.
Runs describe sampled CpGs, not accessibility or nucleosome positions.
"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
from tf_common import CACHE, RAW, META, save, positions, states
from tf_features import DOSE, FOLDER, ISLAND
from tf_intervals import genome, WIDTH, META_PWM

REF = Path("LocalDisk66e19dbc80814b23/annovar/humandb/hg38_refGene.txt")
TSS = RAW / "refseq_tss.tsv"
OUT = CACHE / "molecules"
OUT.mkdir(exist_ok=True)


def transcript_starts():
    # Deduplicate transcript isoforms at the same autosomal start.
    if not TSS.exists():
        a = pd.read_table(REF, header=None, usecols=[1, 2, 3, 4, 5, 12])
        a.columns = ["id", "chr", "strand", "start", "end", "gene"]
        a = a[a.id.str.startswith("NM_") & a.chr.isin([f"chr{i}" for i in range(1, 23)])]
        a["pos"] = np.where(a.strand == "+", a.start, a.end - 1)
        a["chrom"] = a.chr.str[3:].astype(int)
        a = a.sort_values(["chrom", "pos", "gene", "id"]).drop_duplicates(["chrom", "pos"])
        a[["chrom", "pos", "strand", "gene"]].to_csv(TSS, sep="\t", index=False)
    return pd.read_table(TSS)


def collect(c):
    g = GENES[GENES.chrom == c]
    seq, hits = genome(c)
    del seq
    matrix = META_PWM.index[META_PWM.matrix == "MA0139.1"].item()
    ctcf = hits[hits["motif"] == matrix]
    anchors = {
        "TSS": (g.pos.to_numpy("i4"), np.where(g.strand == "+", 1, -1)),
        "CTCF": (ctcf["start"] + WIDTH[matrix] // 2, ctcf["strand"]),
    }
    isl = ISLAND.loc[ISLAND[1] == f"chr{c}"].sort_values(2)
    for key, (center, strand) in anchors.items():
        island = isl[2].values.searchsorted(center, "right") > isl[3].values.searchsorted(center, "right")
        rows = []
        for i, sid in META["sample"].items():
            raw = positions(sid)
            lo, hi = raw["chr"].searchsorted(np.array([c, c + 1], "u1"))
            a = raw[lo:hi]
            code = states(a)
            p = a["pos"].astype("i4")
            # Assign each CpG at most once per anchor family. Use lower center for a tie.
            k = center.searchsorted(p)
            b = np.minimum(k, len(center) - 1)
            j = np.maximum(k - 1, 0)
            target = np.where(abs(p - center[j]) <= abs(p - center[b]), j, b)
            offset = (p - center[target]) * strand[target]
            ok = (code > 0) & (offset >= -1000) & (offset < 1000)
            rows.append(
                np.column_stack(
                    [
                        np.full(ok.sum(), i),
                        a["read"][ok],
                        center[target[ok]],
                        island[target[ok]],
                        offset[ok],
                        code[ok],
                    ]
                ).astype("i4")
            )
        df = pd.DataFrame(
            np.concatenate(rows), columns=["sample", "read", "anchor", "cgi", "offset", "code"]
        )
        df = df.sort_values(["sample", "read", "anchor", "offset"]).reset_index(drop=True)
        index = np.flatnonzero(~df.duplicated(["sample", "read", "anchor"]))
        sizes = np.diff(np.r_[index, len(df)])
        d = df.offset.to_numpy()
        state = df.code.to_numpy()
        within = (d >= -500) & (d < 500)

        def count(v):
            return np.add.reduceat(v, index, dtype="i4")

        n = count(within)
        both = (count(within & (d < 0)) > 0) & (count(within & (d >= 0)) > 0)
        ok = (n >= 5) & both
        head = df.iloc[index[ok]][["sample", "read", "anchor", "cgi"]].copy()
        head["n"] = n[ok]
        head["m"] = count(within & (state == 2))[ok]
        head["h"] = count(within & (state == 3))[ok]
        head["size"] = sizes[ok]
        detail = df.loc[np.repeat(ok, sizes), ["offset", "code"]].to_numpy()
        np.savez(OUT / f"{key}_{c}.npz", heads=head.to_numpy(), detail=detail)
    print(c, len(g), len(ctcf), flush=True)


def distribution(key):
    header = []
    detail = []
    for c in range(1, 23):
        with np.load(OUT / f"{key}_{c}.npz") as z:
            h = z["heads"]
            header.append(np.column_stack((h, np.full(len(h), c, "i4"))))
            detail.append(z["detail"])
    a = pd.DataFrame(np.concatenate(header), columns="sample read pos cgi n m h size chrom".split())
    offset, state = np.concatenate(detail).T
    v = a["sample"].to_numpy()
    a["rate"] = (a.m + a.h) / a.n
    a["class"] = np.select([a.rate <= 0.2, a.rate >= 0.8], [0, 2], 1)
    a["sid"] = META["sample"].values[v]
    a["mode"] = key
    a["blood"] = META.group.values[v] != "CNS"
    # Run boundaries require three observable CpGs, with gaps no longer than 100 bp.
    index = np.repeat(np.arange(len(a), dtype="i4"), a["size"].to_numpy())
    breaks = (np.diff(index) != 0) | (np.diff(offset) > 100) | (np.diff(state > 1) != 0)
    start = np.r_[0, np.flatnonzero(breaks) + 1]
    end = np.r_[start[1:] - 1, len(index) - 1]
    valid = (end - start >= 2) & a.blood.values[index[start]]
    x, y = start[valid], end[valid]
    runs = pd.DataFrame(
        dict(
            sample=v[index[x]],
            state=state[x] > 1,
            span=offset[y] - offset[x] + 1,
            mid=(offset[y] + offset[x]) / 2,
        )
    )
    rx = []
    for modified, g in runs.groupby("state"):
        # Normalize each donor within panel to avoid weighting by sequencing depth.
        bins = [np.arange(-1000, 1001, 20), np.arange(0, 501, 10)]
        by_donor = np.stack([np.histogram2d(a.mid, a.span, bins=bins)[0] for _, a in g.groupby("sample")])
        assert len(by_donor) == 16
        hist = by_donor.sum(0)
        rate = (1000 * by_donor / by_donor.sum((1, 2), keepdims=True)).mean(0)
        i, j = np.indices(hist.shape)
        rx.append(
            pd.DataFrame(
                dict(
                    mode=key,
                    modified=modified,
                    mid_bp=i.ravel() * 20 - 990,
                    length_bp=j.ravel() * 10 + 5,
                    runs=hist.ravel().astype(int),
                    per_1000=rate.ravel(),
                )
            )
        )
    save(pd.concat(rx), "tf_runs_" + key)
    # Coverage and modification by signed distance. Disjoint reads in a single library
    # may contribute to the same bin but a given CpG contributes at most once per read.
    idx = v[index]
    region = a.cgi.values[index]
    code = (idx * 2 + region) * 100 + (offset + 1000) // 20
    i, j, b = np.indices((len(META), 2, 100))
    pf = pd.DataFrame(
        dict(
            mode=key,
            sample=META["sample"].values[i.ravel()],
            island=j.ravel(),
            offset_bp=b.ravel() * 20 - 990,
        )
    )
    for k, q in [("n", state > 0), ("m", state == 2), ("h", state == 3)]:
        pf[k] = np.bincount(code[q], minlength=len(pf))
    save(pf, "tf_position_" + key)
    # Record a balanced number of actual molecules per donor, without sorting by diagnosis.
    blood = a[a.blood]
    depth = min(100, int(blood.groupby("sid").size().min()))
    picked = (
        blood.groupby("sid").sample(n=depth, random_state=716).sort_values(["rate", "n", "chrom", "pos"])
    )

    def tracks(ix, tag):
        order = np.full(len(a), -1, "i4")
        order[ix] = np.arange(len(ix))
        ok = order[index] >= 0
        aidx = index[ok]
        disp = pd.DataFrame(
            dict(
                mode=key,
                track=tag,
                row=order[aidx],
                offset_bp=offset[ok],
                state=state[ok],
                modified=a.rate.values[aidx],
            )
        )
        return disp

    save(tracks(picked.index, "balanced"), "tf_raster_" + key)
    if key == "TSS":
        # Choose by number of represented donors then CpG support, independently of state.
        cand = (
            blood.groupby(["chrom", "pos"])
            .agg(donors=("sid", "nunique"), reads=("sid", "size"), calls=("n", "sum"))
            .reset_index()
        )
        site = cand.sort_values(
            ["donors", "calls", "chrom", "pos"], ascending=[False, False, True, True]
        ).iloc[0]
        gene = GENES.query("chrom==@site.chrom and pos==@site.pos").iloc[0]
        sel = blood[(blood.chrom == site.chrom) & (blood.pos == site.pos)].sort_values(["rate", "n"])
        save(
            tracks(sel.index, "promoter").assign(
                gene=gene.gene,
                donors=site.donors,
                chrom=site.chrom,
                tss_1based=site.pos + 1,
                strand=gene.strand,
            ),
            "tf_promoter_example",
        )
        print("TSS example", gene.gene, site.to_dict(), flush=True)
    summary = []
    for (sid, cgi), g in a.groupby(["sid", "cgi"]):
        summary.append(
            dict(
                sample=sid,
                mode=key,
                island=cgi,
                anchors=g[["chrom", "pos"]].drop_duplicates().shape[0],
                molecules=g["read"].nunique(),
                pairs=len(g),
                calls=g.n.sum(),
                low=(g["class"] == 0).sum(),
                intermediate=(g["class"] == 1).sum(),
                high=(g["class"] == 2).sum(),
                mean_pct=g.rate.mean() * 100,
                median_pct=g.rate.median() * 100,
            )
        )
    save(pd.DataFrame(summary), "tf_molecules_" + key)
    # Distributions, not a disease-ranked set of loci, enter the diagnostic comparison.
    features = []
    for sid, part in blood.groupby("sid"):
        take = np.load(FOLDER / f"{sid}.npy", mmap_mode="r")[part["read"].values]
        for rec in DOSE[DOSE["sample"] == sid].itertuples():
            sub = part.iloc[take[:, rec.replicate] <= round(rec.depth * 100)]
            r = dict(draw=rec.Index, sample=sid, depth=rec.depth, replicate=rec.replicate)
            for flag, label in [(0, "outside"), (1, "island")]:
                z = sub.loc[sub.cgi == flag]
                prefix = f"{key}_{label}_"
                r[prefix + "count"] = len(z)
                r[prefix + "low"] = (z["class"] == 0).mean()
                r[prefix + "high"] = (z["class"] == 2).mean()
                r[prefix + "hm"] = (z.h / z.n).mean()
            features.append(r)
    save(pd.DataFrame(features).sort_values("draw"), "tf_draws_" + key)
    print(key, len(a), len(blood), len(runs), depth, flush=True)


if __name__ == "__main__":
    GENES = transcript_starts()
    with ProcessPoolExecutor(9) as pool:
        list(pool.map(collect, range(1, 23)))
    for key in ["TSS", "CTCF"]:
        distribution(key)
