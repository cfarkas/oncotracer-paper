"""Locate existing SNVs relative to predicted motifs and rescore both alleles.

A score change applies to the same reference window. This screen cannot test
de novo binding sites, binding activity, inheritance or somatic status.
"""

from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from tf_common import CACHE, META, positions, states, save
from tf_intervals import genome, pairs, WIDTH, SCORES, THRESH, BASE, META_PWM
from tf_scan import SCALE


def local_calls(c, records):
    """Count confident calls near each variant, masking both bases of its own dyad."""
    out = []
    for sid, v in records.groupby("sample"):
        raw = positions(sid)
        a, b = raw["chr"].searchsorted(np.array([c, c + 1], "u1"))
        calls = raw[a:b]
        code = states(calls)
        order = np.argsort(calls["pos"], kind="stable")
        points = calls["pos"][order].astype("i4")
        p = v.pos.to_numpy("i4")
        j, k = pairs(points, p - 100, p + 99)
        ok = (points[k] != p[j]) & (points[k] != p[j] - 1)
        j, k = j[ok], k[ok]
        valid = code[order[k]]
        for name, mask in (("local_calls", valid > 0), ("local_m", valid == 2), ("local_h", valid == 3)):
            v[name] = np.bincount(j[mask], minlength=len(v))
        out.append(v)
    return pd.concat(out)


def one(c):
    seq, hit = genome(c)
    v = V[V.chrom == c].sort_values("pos").copy().reset_index(drop=True)
    p = v.pos.values.astype("i4")
    ref, alt = (np.frombuffer("".join(v[k]).encode(), "u1") for k in ("ref", "alt"))
    np.testing.assert_array_equal(ref, seq[p])
    for base, label in [(ref, "loss"), (alt, "gain")]:
        v[label] = ((base == 67) & (seq[p + 1] == 71)) | ((base == 71) & (seq[p - 1] == 67))
    v["snvs"] = 1
    start = hit["start"]
    end = start + WIDTH[hit["motif"]]
    mid = np.sort(start + WIDTH[hit["motif"]] // 2)
    v["near"] = mid.searchsorted(p + 100, "right") > mid.searchsorted(p - 100, "right")
    hi, vi = pairs(p, start, end)
    j = hit["motif"][hi]
    s = start[hi]
    assert len(vi) > 0

    # Recompute from the complete sequence so the preferred strand may change.
    def score(allele):
        plus = np.zeros(len(j), int)
        minus = np.zeros(len(j), int)
        for k in range(WIDTH.max()):
            ok = k < WIDTH[j]
            x = j[ok]
            pos = s[ok] + k
            q = vi[ok]
            base = BASE[np.where(pos == p[q], allele[q], seq[pos])]
            plus[ok] += SCORES[x, base, k]
            minus[ok] += SCORES[x, 3 - base, WIDTH[x] - 1 - k]
        return np.maximum(plus, minus)

    a, b = score(ref), score(alt)
    np.testing.assert_array_equal(a, hit["score"][hi])
    event = pd.DataFrame(
        dict(
            variant=vi,
            idx=j,
            start=s,
            score=a / SCALE,
            alt_score=b / SCALE,
            change=(b - a) / SCALE,
            below=b < THRESH[j],
        )
    )
    for key, ids in [("core", vi), ("below", vi[b < THRESH[j]]), ("rise2", vi[b - a >= 2 * SCALE])]:
        v[key] = np.bincount(ids, minlength=len(v)) > 0
    assert (v.near | ~v.core).all()
    v["near_only"] = v.near & ~v.core
    v["away"] = ~v.near
    v["cpg_loss_core"] = v.loss & v.core
    v["cpg_gain_core"] = v.gain & v.core
    v["cpg_loss_near"] = v.loss & v.near
    v["cpg_gain_near"] = v.gain & v.near
    v = local_calls(c, v)
    v["covered_core"] = (v.local_calls > 0) & v.core
    e = event.join(v, on="variant", rsuffix="_any")
    print(c, len(v), len(e), flush=True)
    return v, e


def main():
    global V
    V = pd.read_table(CACHE / "direct.tsv")
    assert not V.duplicated(["sample", "chrom", "pos", "alt"]).any()
    with ProcessPoolExecutor(7) as pool:
        variants, events = zip(*pool.map(one, range(1, 23)))
    v = pd.concat(variants)
    e = pd.concat(events)
    e = e.merge(META_PWM[["index", "matrix", "tf", "width", "threshold"]], left_on="idx", right_on="index")
    e.to_csv(CACHE / "core_variants.tsv", sep="\t", index=False)
    v.to_csv(CACHE / "variant_context.tsv", sep="\t", index=False)
    cols = "snvs near core near_only away below rise2 loss gain cpg_loss_near cpg_gain_near cpg_loss_core cpg_gain_core covered_core".split()
    result = v.groupby("sample")[cols].sum().reindex(META["sample"], fill_value=0)
    save(META[["sample", "group", "mean_depth_x"]].join(result, on="sample"), "tf_variants")
    print(result.sum())
    # Count a given sample and alternate allele once per motif, even with overlapping hits.
    per = (
        e.groupby(["matrix", "tf", "chrom", "pos", "sample", "alt"])
        .agg(below=("below", "any"), loss=("loss", "any"), gain=("gain", "any"), change=("change", "min"))
        .reset_index()
    )
    stats = (
        per.groupby(["matrix", "tf"])
        .agg(
            snvs=("sample", "size"),
            libraries=("sample", "nunique"),
            below=("below", "sum"),
            cpg_loss=("loss", "sum"),
            cpg_gain=("gain", "sum"),
            median_min_change_bits=("change", "median"),
        )
        .reset_index()
    )
    save(stats, "tf_variant_matrices")


if __name__ == "__main__":
    main()
