"""Project ENCODE ZEB1/2 peak summits onto the native cohort and select two loci by coverage."""

from concurrent.futures import ProcessPoolExecutor
import re

import numpy as np
import pandas as pd
import pysam
from scipy.stats import false_discovery_control

from tf_common import FASTA, META, RAW, ROUTE, CACHE, LENGTHS, positions, states, save
from tf_context import contexts
from tf_scan import D, CHUNK
from tf_features import ISLAND
from tf_intervals import META_PWM

PEAKS = {"ZEB1": ("GM12878", "ENCFF363BVO"), "ZEB2": ("K562", "ENCFF225SIS")}
GENES = pd.read_table(RAW / "refseq_tss.tsv")
SITE = META_PWM.query("matrix == 'MA0103.3'").iloc[0]
GENOME = [f"chr{c}" for c in range(1, 23)]


def peaks(factor):
    cell, accession = PEAKS[factor]
    a = pd.read_table(RAW / f"{accession}.bed.gz", header=None)
    # Skip summit offsets outside the half-open interval in the released BED.
    a = a[(a[9] >= 0) & (a[9] < a[2] - a[1])]
    a = a[a[0].isin(GENOME)]
    return pd.DataFrame(
        dict(
            chrom=a[0].str[3:].astype(int),
            summit=a[1] + a[9],
            start=a[1],
            end=a[2],
            cell=cell,
            accession=accession,
            factor=factor,
        )
    ).drop_duplicates(["chrom", "summit"])


SITES = pd.concat([peaks(k) for k in PEAKS]).sort_values(["chrom", "summit"]).reset_index(drop=True)


def nearest(x, points):
    j = np.clip(points.searchsorted(x), 0, len(points) - 1)
    i = np.maximum(0, j - 1)
    return np.where(abs(x - points[i]) <= abs(points[j] - x), i, j)


def chromosome(c):
    result, sensitivity = [], []
    sites = SITES[SITES.chrom == c]
    calls = {}
    for sid in META["sample"]:
        v = positions(sid)
        i, j = v["chr"].searchsorted([c, c + 1])
        a = v[i:j]
        code = states(a)
        calls[sid] = (a["pos"].astype(int), code, a["read"])
    for factor, g in sites.groupby("factor"):
        centers = g.summit.to_numpy()
        # A stricter comparison excludes whole neighbourhoods containing a CpG
        # island or a RefSeq transcription start. Use the same peaks on both sides.
        islands = ISLAND[ISLAND[1] == f"chr{c}"]
        starts, ends = np.sort(islands[2].values), np.sort(islands[3].values)
        tss = np.sort(GENES.loc[GENES.chrom == c, "pos"].values)
        distal = (starts.searchsorted(centers + 1500) == ends.searchsorted(centers - 1500, "right")) & (
            tss.searchsorted(centers + 1500) == tss.searchsorted(centers - 1500)
        )
        bins = np.arange(-1450, 1500, 100)
        for sid, (x, code, _) in calls.items():
            index = nearest(x, centers)
            shift = x - centers[index]
            take = (code > 0) & (shift >= -1500) & (shift < 1500)
            which = code[take]
            k = (shift[take] + 1500) // 100
            by_region = []
            for use in [(k == 14) | (k == 15), (k == 0) | (k == 29)]:
                group = index[take][use]
                n = np.bincount(group, minlength=len(g))
                m = np.bincount(group, weights=which[use] > 1, minlength=len(g))
                by_region.append((n, m))
            (n, m), (nf, mf) = by_region
            for stratum, mask in [("Same peak", np.ones(len(g), bool)), ("Distal", distal)]:
                ok = mask & (n > 0) & (nf > 0)
                sensitivity.append(
                    dict(
                        factor=factor,
                        sample=sid,
                        stratum=stratum,
                        sites=mask.sum(),
                        paired=ok.sum(),
                        center=(m[ok] / n[ok]).sum(),
                        flank=(mf[ok] / nf[ok]).sum(),
                    )
                )
            result.append(
                pd.DataFrame(
                    dict(
                        factor=factor,
                        sample=sid,
                        bp=bins,
                        calls=np.bincount(k, minlength=30),
                        m=np.bincount(k[which == 2], minlength=30),
                        h=np.bincount(k[which == 3], minlength=30),
                    )
                )
            )
    # Select sites independently of mark identity. Require a nearby transcription
    # start, a sequence match and a window outside segmental duplications and centromeres.
    genes = GENES[GENES.chrom == c].sort_values("pos").reset_index(drop=True)
    tss = genes.iloc[nearest(sites.summit.to_numpy(), genes.pos.values)].copy()
    tss.index = sites.index
    z = sites.join(tss[["gene", "strand", "pos"]])
    z = z[(abs(z.pos - z.summit) <= 350) & (contexts(c, z.summit.values) == "Unflagged")]
    examples = []
    hits = []
    for lo in range(0, int(LENGTHS[c - 1]), CHUNK):
        a = np.load(D / f"{c}_{lo}.npy", mmap_mode="r")
        hits.append(a[a["motif"] == SITE["index"]]["start"])
    zeb1 = np.concatenate(hits)
    indexed = {}
    for sid, (x, code, read) in calls.items():
        ix = np.flatnonzero(code > 0)
        ix = ix[np.argsort(x[ix])]
        indexed[sid] = x[ix], read[ix]
    with pysam.FastaFile(FASTA) as genome:
        for p in z.itertuples():
            chrom = f"chr{c}"
            if p.factor == "ZEB1":
                matches = [(int(h), int(SITE.width)) for h in zeb1[abs(zeb1 + 5 - p.summit) <= 100]]
            else:
                # The E-box is shared among factors and cannot identify ZEB2 on its own.
                region = genome.fetch(chrom, p.summit - 103, p.summit + 104).upper()
                matches = [(m.start() + p.summit - 103, 6) for m in re.finditer("CACCTG|CAGGTG", region)]
            if not matches:
                continue
            start, width = min(matches, key=lambda v: abs(v[0] + v[1] // 2 - p.summit))
            if start < p.start or start + width > p.end:
                continue
            support = {}
            for sid, donor in META[["sample", "donor"]].values:
                x, r = indexed[sid]
                i, j = x.searchsorted([p.summit - 400, p.summit + 400])
                for k in np.unique(r[i:j]):
                    loc = x[i:j][r[i:j] == k]
                    if (
                        len(loc) >= 5
                        and loc.min() < min(start, p.summit)
                        and loc.max() > max(start + width, p.summit)
                    ):
                        support[donor] = max(support.get(donor, 0), len(loc))
            examples.append(
                dict(
                    site=p.Index,
                    motif=start,
                    width=width,
                    gene=p.gene,
                    tss=p.pos,
                    strand=p.strand,
                    donors=len(support),
                    support=sum(support.values()),
                )
            )
    return pd.concat(result), examples, sensitivity


def summarize(frame):
    library = frame.groupby(["factor", "sample", "bp"], as_index=False)[["m", "h", "calls"]].sum()
    info = META[["sample", "donor", "group", "material"]]
    library = library.merge(info, on="sample")
    save(library, "tf_zeb_bins")
    b = library[library.group != "CNS"].copy()
    b = b[b.bp.abs().isin([50, 1450])].copy()
    b["region"] = np.where(b.bp.abs() == 50, "center", "flank")
    g = b.groupby(["factor", "sample", "region"])[["calls", "m", "h"]].sum()
    print("Minimum support", g.calls.min())
    assert (g.calls >= 20).all()
    g["5mC"] = 100 * g.m / g.calls
    g["5hmC"] = 100 * g.h / g.calls
    g["pooled"] = g["5mC"] + g["5hmC"]
    rows = []
    for factor, mark in [(k, m) for k in PEAKS for m in ("5mC", "5hmC", "pooled")]:
        d = g.loc[factor, mark].unstack()
        v = (d.center - d.flank).to_numpy()
        signs = 2 * ((np.arange(2 ** len(v))[:, None] >> np.arange(len(v))) & 1) - 1
        p = (abs(signs @ v) >= abs(v.sum()) - 1e-10).mean()
        rows.append(
            dict(
                factor=factor,
                cell=PEAKS[factor][0],
                accession=PEAKS[factor][1],
                peaks=(SITES.factor == factor).sum(),
                mark=mark,
                donors=len(d),
                decreased=(v < 0).sum(),
                center=d.center.mean(),
                flank=d.flank.mean(),
                delta_pp=v.mean(),
                p=p,
            )
        )
    tests = pd.DataFrame(rows)
    tests["q"] = false_discovery_control(tests.p)
    save(tests, "tf_zeb_tests")
    print(tests.to_string(index=False))


def alignment(r, p, reference):
    """Reconstruct a read over the peak, preserving gaps in its CIGAR alignment."""
    if r.flag & 0xF04 or r.mapping_quality < 20 or not r.modified_bases:
        return
    pos = r.get_reference_positions(full_length=True)
    rev = int(r.is_reverse)
    mods = r.modified_bases
    qualities = r.query_qualities
    m, h = [dict(mods.get(("C", rev, state), [])) for state in ("m", "h")]
    points = []
    for i in sorted(m.keys() & h.keys()):
        if pos[i] is None or min(m[i], h[i]) < 0 or qualities is None or not 20 <= qualities[i] < 255:
            continue
        d = pos[i] - rev - p.summit
        if not -400 <= d < 400 or reference[d + 400 : d + 402] != "CG" or r.query_sequence[i] != "CG"[rev]:
            continue
        code = 2 if m[i] >= 205 else 3 if h[i] >= 205 else 1 if m[i] + h[i] <= 50 else 0
        if code:
            points.append((d, code))
    offsets = [x for x, _ in points]
    if (
        len(points) < 5
        or min(offsets) >= min(0, p.motif - p.summit)
        or max(offsets) <= max(0, p.motif + p.width - p.summit)
    ):
        return
    blocks = []
    for i, j in r.get_blocks():
        x, y = max(i - p.summit, -400), min(j - p.summit, 400)
        if y <= x:
            continue
        if blocks and blocks[-1][1] == x:
            blocks[-1] = (blocks[-1][0], y)
        else:
            blocks.append((x, y))
    return dict(points=points, blocks=blocks, mapq=r.mapping_quality, read_strand="-" if rev else "+")


def alignments(candidates):
    # Choose by donor count then CpG support, never by modification status.
    selected = (
        candidates.sort_values(
            ["donors", "support", "chrom", "summit"], ascending=[False, False, True, True]
        )
        .drop_duplicates("factor")
        .copy()
    )
    tracks, alignments = [], []
    with pysam.FastaFile(FASTA) as genome:
        for p in selected.itertuples():
            chrom = f"chr{p.chrom}"
            reference = genome.fetch(chrom, p.summit - 400, p.summit + 401).upper()
            selected.loc[p.Index, "sequence"] = genome.fetch(chrom, p.motif, p.motif + p.width).upper()
            best = {}
            for sid, donor, group, material in META[["sample", "donor", "group", "material"]].values:
                with pysam.AlignmentFile(ROUTE[sid], "rb") as bam:
                    for r in bam.fetch(chrom, p.summit, p.summit + 1):
                        a = alignment(r, p, reference)
                        if a and (donor not in best or len(a["points"]) > len(best[donor]["points"])):
                            best[donor] = dict(sample=sid, group=group, material=material, **a)
            assert len(best) == p.donors and sum(len(a["points"]) for a in best.values()) == p.support
            for donor, a in best.items():
                sites = a.pop("points")
                blocks = a.pop("blocks")
                info = dict(factor=p.factor, donor=donor, **a)
                for d, code in sites:
                    tracks.append(dict(**info, offset_bp=d, state=code))
                for x, y in blocks:
                    alignments.append(dict(**info, lo=x, hi=y))
    save(selected.reset_index(names="site"), "tf_zeb_loci")
    save(pd.DataFrame(tracks), "tf_zeb_tracks")
    save(pd.DataFrame(alignments), "tf_zeb_alignments")
    print(selected.to_string(index=False))
    print(pd.DataFrame(tracks).groupby(["factor", "sample", "group", "state"]).size().unstack(fill_value=0))


def main():
    with ProcessPoolExecutor(8) as pool:
        parts, examples, sensitivity = zip(*pool.map(chromosome, range(1, 23)))
    summarize(pd.concat(parts))
    paired = pd.DataFrame(sum(sensitivity, [])).groupby(["sample", "factor", "stratum"]).sum().reset_index()
    for key in ["center", "flank"]:
        paired[key] = 100 * paired[key] / paired.paired.replace(0, np.nan)
    paired["delta_pp"] = paired.center - paired.flank
    save(paired, "tf_zeb_sensitivity")
    print(
        paired[paired["sample"].isin(META.query("group!='CNS'")["sample"])]
        .groupby(["stratum", "factor"])[["paired", "delta_pp"]]
        .agg(["min", "median", "max"])
    )
    selected = pd.DataFrame(sum(examples, [])).set_index("site").join(SITES)
    selected.to_csv(CACHE / "zeb_candidates.tsv", sep="\t")
    alignments(selected)


if __name__ == "__main__":
    main()
