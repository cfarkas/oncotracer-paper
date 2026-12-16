"""Compare reads carrying different alleles at one SNV. No long-range phasing."""

from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from itertools import combinations
import numpy as np
import pandas as pd
import pysam
from scipy.stats import false_discovery_control
from tf_context import contexts
from tf_common import META, ROUTE, CACHE, FASTA, save


@lru_cache(maxsize=60)
def partitions(n, a):
    mat = np.zeros((len(list(combinations(range(n), a))), n), bool)
    for i, idx in enumerate(combinations(range(n), a)):
        mat[i, list(idx)] = True
    return mat / a - (~mat) / (n - a)


def read_locus(v, bam, genome, masked, span=1000):
    p = v.pos
    chrom = f"chr{v.chrom}"
    seq = genome.fetch(chrom, p - span, p + span + 2).upper()
    tracks = []
    seen = set()
    for r in bam.fetch(chrom, p, p + 1):
        if r.flag & 0xF04 or r.mapping_quality < 20 or r.query_qualities is None:
            continue
        pos = r.get_reference_positions(full_length=True)
        try:
            k = pos.index(p)
        except ValueError:
            continue
        base = r.query_sequence[k]
        if base not in [v.ref, v.alt] or not 20 <= r.query_qualities[k] < 255:
            continue
        # Collapse exact primary alignment duplicates.
        key = (r.reference_start, r.reference_end, r.is_reverse)
        if key in seen:
            continue
        seen.add(key)
        strand = int(r.is_reverse)
        mods = r.modified_bases
        if not mods:
            continue
        m = dict(mods.get(("C", strand, "m"), []))
        h = dict(mods.get(("C", strand, "h"), []))
        calls = {}
        for i in m.keys() & h.keys():
            if pos[i] is None or min(m[i], h[i]) < 0 or not 20 <= r.query_qualities[i] < 255:
                continue
            bp = pos[i] - strand
            d = bp - p
            if abs(d) > span or bp in masked or bp + 1 in masked:
                continue
            if r.query_sequence[i] != "CG"[strand] or seq[d + span : d + span + 2] != "CG":
                continue
            code = 2 if m[i] >= 205 else 3 if h[i] >= 205 else 1 if m[i] + h[i] <= 50 else 0
            if code:
                calls[d] = code
        tracks.append(
            (
                int(base == v.alt),
                max(-span, r.reference_start - p),
                min(span, r.reference_end - p - 1),
                calls,
            )
        )
    return sorted(tracks, key=lambda r: r[:3])


def compare(tracks):
    # Match sites before calculating a methylation fraction on each molecule.
    # Prune sparse reads until all retained CpGs have support from both alleles.
    while True:
        if any(sum(t[0] == a for t in tracks) < 3 for a in (0, 1)):
            return
        sites = [set(d for t in tracks if t[0] == a for d in t[3] if -500 <= d < 500) for a in (0, 1)]
        shared = sites[0] & sites[1]
        keep = [t for t in tracks if len(shared & t[3].keys()) >= 3]
        if len(keep) == len(tracks):
            break
        tracks = keep
    if len(keep) > 16:
        return
    values = np.array([np.mean([k > 1 for d, k in t[3].items() if d in shared]) for t in keep])
    n = sum(t[0] == 0 for t in keep)
    ref = values[:n].mean()
    alt = values[n:].mean()
    p = (abs(partitions(len(keep), n) @ values) >= abs(ref - alt) - 1e-12).mean()
    return (
        dict(
            shared=len(shared),
            n_ref=n,
            n_alt=len(keep) - n,
            ref_modified=ref,
            alt_modified=alt,
            delta_pp=100 * (alt - ref),
            p=p,
        ),
        keep,
    )


def analyze(job):
    (sid, c), sub = job
    mask = set(V.loc[(V["sample"] == sid) & (V.chrom == c), "pos"])
    result = []
    tracks = []
    with pysam.AlignmentFile(ROUTE[sid], "rb") as bam, pysam.FastaFile(FASTA) as genome:
        for v in sub.itertuples():
            test = compare(read_locus(v, bam, genome, mask))
            if not test:
                continue
            values, molecules = test
            result.append(dict(case=v.case, **values))
            if v.example:
                for i, (a, lo, hi, points) in enumerate(molecules):
                    for offset, k in points.items():
                        tracks.append(
                            dict(
                                case=v.case,
                                allele="ALT" if a else "REF",
                                read=i + 1,
                                start=lo,
                                end=hi,
                                offset_bp=offset,
                                state=k,
                            )
                        )
    return result, tracks


def main():
    global V
    V = pd.read_table(CACHE / "direct.tsv")
    hits = (
        pd.read_table(CACHE / "core_variants.tsv")
        .query("het==1 and ref_n>=3 and alt_n>=3 and dp<=15")
        .copy()
    )
    hits["example"] = (hits.tf == "CTCF") & hits.below & ~hits.loss & ~hits.gain
    eligible = hits.sort_values(
        ["example", "change", "matrix"], ascending=[False, True, True]
    ).drop_duplicates(["sample", "chrom", "pos"])
    eligible = eligible.sort_values(["sample", "chrom", "pos"]).assign(case=np.arange(len(eligible)))
    groups = list(eligible.groupby(["sample", "chrom"]))
    with ProcessPoolExecutor(13) as pool:
        stats, points = zip(*pool.map(analyze, groups))
    tested = eligible.merge(pd.DataFrame(sum(stats, [])), on="case")
    tested["q"] = false_discovery_control(tested.p)
    for c, g in tested.groupby("chrom"):
        tested.loc[g.index, "context"] = contexts(c, g.pos.values)
    tested.to_csv(CACHE / "allelic_loci.tsv", sep="\t", index=False)
    # Prioritize shared coverage among threshold-crossing CTCF examples, never the effect size.
    ex = (
        tested.loc[tested.example & tested.context.eq("Unflagged")]
        .sort_values(["shared", "local_calls", "case"], ascending=[False, False, True])
        .iloc[0]
    )
    display = pd.DataFrame(sum(points, []))
    save(display.loc[display.case == ex.case].drop(columns="case"), "tf_read_track")
    for k in ("eligible", "tested"):
        d = eligible if k == "eligible" else tested
        print(k, len(d), d["sample"].nunique(), (d["sample"] == "LocalLocal2a9e7f04d339fba9").sum())
    print("minimum q", tested.q.min(), (tested.q < 0.05).sum(), flush=True)
    tested["shown"] = tested.case == ex.case
    tested["motif_offset"] = tested.start - tested.pos
    fields = "context tf matrix change below gain loss shared n_ref n_alt ref_modified alt_modified delta_pp p q shown motif_offset width".split()
    save(tested[fields], "tf_alleles")
    save(
        pd.DataFrame(dict(sample=META["sample"].values))
        .merge(
            eligible.groupby("sample").size().rename("eligible"),
            left_on="sample",
            right_index=True,
            how="left",
        )
        .merge(
            tested.groupby("sample").size().rename("tested"), left_on="sample", right_index=True, how="left"
        )
        .fillna(0),
        "tf_allele_support",
    )
    print(tested.loc[tested.shown, fields].T)


if __name__ == "__main__":
    main()
