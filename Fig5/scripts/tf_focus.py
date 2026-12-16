"""Sample-resolved allele measurements. Coded output excludes variant coordinates and genotypes."""

from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import pysam
from scipy.stats import false_discovery_control
from tf_common import CACHE, ROUTE, FASTA, META, load, save, LENGTHS
from tf_intervals import META_PWM, WIDTH
from tf_scan import D, CHUNK
from tf_context import contexts
from tf_alleles import compare, read_locus

# CNS specimens were chosen by autosomal depth before comparing allele effects.
tissue = META[(META.group == "CNS") & (META.material == "CNS tissue")]
FOCUS = ["LocalStudy6f449086d666035d", *tissue.nlargest(2, "mean_depth_x")["sample"]]
PANEL = load("tf_panel").set_index("matrix")
IDS = META_PWM.set_index("matrix").loc[PANEL.index, "index"].to_numpy()


def chromosome(c):
    # Tie breaking never uses a read, a methylation call or a diagnostic label.
    small = []
    for lo in range(0, int(LENGTHS[c - 1]), CHUNK):
        h = np.load(D / f"{c}_{lo}.npy")
        small.append(h[np.isin(h["motif"], IDS)])
    hits = np.concatenate(small)
    centers = hits["start"] + WIDTH[hits["motif"]] // 2
    order = np.lexsort((hits["motif"], centers))
    centers, hits = centers[order], hits[order]
    variants = CALLS[CALLS.chrom == c].copy()
    p = variants.pos.to_numpy()
    right = np.clip(centers.searchsorted(p), 0, len(centers) - 1)
    left = np.maximum(right - 1, 0)
    near = np.where(abs(p - centers[left]) <= abs(p - centers[right]), left, right)
    near = centers.searchsorted(centers[near])
    variants["anchor"] = centers[near]
    variants["target"] = META_PWM.matrix.to_numpy()[hits["motif"][near]]
    variants["target_start"] = hits["start"][near]
    variants["target_width"] = WIDTH[hits["motif"][near]]
    variants["direct_flag"] = contexts(c, p)
    variants["target_flag"] = contexts(c, centers[near])
    results = []
    for sid, g in variants.groupby("sample"):
        mask = set(SNVS.loc[(SNVS["sample"] == sid) & (SNVS.chrom == c), "pos"])
        with pysam.AlignmentFile(ROUTE[sid], "rb") as bam, pysam.FastaFile(FASTA) as genome:
            for v in g.itertuples():
                markers = []
                if v.core:
                    q = CORE.loc[(sid, c, v.pos)]
                    markers.append(("Core", q.matrix, 0, int(q.start - v.pos), q.width, v.direct_flag))
                elif v.near_only:
                    markers.append(("Nearby", "", 0, None, None, v.direct_flag))
                offset = v.anchor - v.pos
                if abs(offset) <= 500:
                    markers.append(
                        ("Panel", v.target, offset, v.target_start - v.pos, v.target_width, v.target_flag)
                    )
                if not markers:
                    continue
                native = read_locus(v, bam, genome, mask, span=1500)
                for scope, matrix, center, start, width, flag in markers:
                    # The panel analysis is centered on the motif, not the tagging SNV.
                    reads = [
                        (a, lo - center, hi - center, {d - center: k for d, k in points.items()})
                        for a, lo, hi, points in native
                        if lo <= center <= hi
                    ]
                    out = compare(reads)
                    record = dict(
                        sample=sid,
                        unit=v.Index,
                        scope=scope,
                        matrix=matrix,
                        context=flag,
                        anchor_to_variant_bp=-center,
                        overlap=(start <= 0 < start + width) if start is not None else False,
                        tested=bool(out),
                        motif_start_bp=start - center if start is not None else None,
                        width=width,
                    )
                    if out:
                        metrics, tracks = out
                        record.update(metrics)
                        shared = set.intersection(
                            *[
                                set(d for r in tracks if r[0] == a for d in r[3] if -500 <= d < 500)
                                for a in (0, 1)
                            ]
                        )
                        record["shared_center"] = sum(-100 <= d < 100 for d in shared)
                        record["all_reads_shared"] = len(
                            set.intersection(*(set(r[3]) for r in tracks)) & shared
                        )
                        record["tracks"] = tracks
                    results.append(record)
    return results


def main():
    global CALLS, SNVS, CORE
    SNVS = pd.read_table(CACHE / "variant_context.tsv")
    CALLS = SNVS.loc[SNVS["sample"].isin(FOCUS)].query("het==1 and ref_n>=3 and alt_n>=3 and dp<=15").copy()
    # Reproduce the original matrix chosen for overlaps even when a locus failed the CpG threshold.
    hits = pd.read_table(CACHE / "core_variants.tsv")
    hits = hits[hits["sample"].isin(FOCUS)].copy()
    hits["example"] = (hits.tf == "CTCF") & hits.below & ~hits.loss & ~hits.gain
    keys = ["sample", "chrom", "pos"]
    CORE = (
        hits.sort_values(["example", "change", "matrix"], ascending=[False, True, True])
        .drop_duplicates(keys)
        .set_index(keys)
    )
    with ProcessPoolExecutor(8) as pool:
        df = pd.DataFrame(sum(pool.map(chromosome, range(1, 23)), []))
    base = pd.read_table(CACHE / "allelic_loci.tsv")
    base["context"] = ""
    for c, v in base.groupby("chrom"):
        base.loc[v.index, "context"] = contexts(c, v.pos.values)
    counts = base.groupby(["sample", "context"]).size().unstack(fill_value=0)
    save(counts.reset_index(), "tf_allele_context")
    original = base[base["sample"].isin(FOCUS)].set_index(keys)
    index = df[(df.scope == "Core") & df.tested].index
    assert len(index) == len(original)
    for i in index:
        x = df.loc[i]
        v = CALLS.loc[x.unit]
        old = original.loc[x["sample"], v.chrom, v.pos]
        for key in ("ref_modified", "alt_modified", "delta_pp", "p", "n_ref", "n_alt", "shared"):
            np.testing.assert_allclose(x[key], old[key])
        df.at[i, "q"] = old.q
    # Two additional exploratory screens. The same SNV can tag a panel window and be a core hit.
    for scope in ("Nearby", "Panel"):
        ok = (df.scope == scope) & df.tested
        if ok.any():
            df.loc[ok, "q"] = false_discovery_control(df.loc[ok, "p"])
    df["unflagged"] = (df.context == "Unflagged") & df.tested
    df["factor"] = df.matrix.map(META_PWM.set_index("matrix").tf.str.upper())
    df["panel"] = df.matrix.map(PANEL.panel)
    out = (
        df.groupby(["sample", "scope"])
        .agg(
            eligible=("unit", "size"),
            tested=("tested", "sum"),
            unflagged=("unflagged", "sum"),
            min_raw_p=("p", "min"),
            min_q=("q", "min"),
        )
        .reset_index()
    )
    out = out.merge(META[["sample", "mean_depth_x"]], on="sample")
    save(out, "tf_focus_summary")
    print(out.to_string(index=False), flush=True)
    view = df[df.tested].copy()
    view["site"] = view.groupby("sample").unit.transform(lambda u: pd.factorize(u)[0] + 1)
    tracks = []
    # One top-coverage example per specimen and scope, preferring unflagged windows.
    view["example"] = False
    for (sid, scope), g in view.groupby(["sample", "scope"]):
        best = g.sort_values(["unflagged", "shared", "unit"], ascending=[False, False, True]).iloc[0]
        view.loc[best.name, "example"] = True
        for i, (allele, lo, hi, points) in enumerate(best.tracks, 1):
            for d, state in sorted(points.items()):
                if -500 <= d < 500:
                    tracks.append(
                        dict(
                            sample=sid,
                            scope=scope,
                            site=best.site,
                            read=i,
                            allele="ALT" if allele else "REF",
                            start=max(-500, lo),
                            end=min(499, hi),
                            offset_bp=d,
                            state=state,
                        )
                    )
    save(pd.DataFrame(tracks), "tf_focus_tracks")
    save(view.drop(columns=["unit", "tracks", "tested"]), "tf_focus_loci")
    print(
        view.loc[
            view.example,
            [
                "sample",
                "scope",
                "factor",
                "shared",
                "n_ref",
                "n_alt",
                "delta_pp",
                "p",
                "q",
                "context",
                "shared_center",
            ],
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
