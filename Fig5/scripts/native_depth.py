"""Assess two CpG states at native depth and diagnostic features on identical reads."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from blast_sites import FIG, OUT, FASTA

sys.path.insert(0, str(FIG.parent / "run_settings/paper_figures"))
from multimodal_diagnosis import evaluate

BASES = {f"chr{i}": i for i in range(1, 23)}
SBS = ["CA", "CG", "CT", "TA", "TC", "TG"]
LABEL = {
    "Acute myeloid leukemia": "AML",
    "Acute lymphoblastic leukemia": "ALL",
    "Non-oncological control": "Control",
}
DEPTHS = (0.01, 0.02, 0.03)
REPS = 12
SEED = 8711


def write(frame, name):
    frame.to_csv(OUT / (name + ".tsv"), sep="\t", index=False, float_format="%.11g")


def candidate_calls(path):
    """Each site has a variable-length list of reads. Decode once for all thinnings."""
    kinds = []
    starts = []
    calls = bytearray()
    with path.open("rb") as f:
        for line in f:
            kinds.append(SBS.index(line[:2].decode()))
            starts.append(line.count(b"\t"))
            calls.extend(line[3:])
    flat = np.fromstring(calls.decode(), dtype=np.int64, sep=" ")
    assert flat.size == sum(starts)
    return np.array(kinds), np.cumsum(starts) - starts, flat // 3, flat % 3


def spectrum(sites, keep):
    kinds, offset, read, code = sites
    seen = keep[read]

    def counts(mask):
        return np.add.reduceat(mask, offset, dtype=np.int32)

    eligible = (counts(seen) >= 3) & (counts(seen & (code == 1)) >= 2) & (counts(seen & (code == 2)) == 0)
    return np.bincount(kinds[eligible], minlength=len(SBS))


def summarize(a):
    # One primary alignment contributes to one autosome only.
    return np.array([np.bincount(a[:, 0] - 1, weights=col, minlength=22) for col in a[:, 1:].T], dtype=int)


def shuffled_indices(i, records):
    # The first draw makes the two independent sets for the heatmaps. Then
    # each replicate has a random order shared across all layers and depths.
    rng = np.random.default_rng(SEED + i)
    yield rng.random(records) < 0.5
    for _ in range(REPS):
        yield rng.permutation(records)


def process(job):
    i, sid, group, material, expected = job
    folder = FIG / "work/depth" / sid
    lengths = pd.read_table(FASTA + ".fai", header=None, index_col=0).loc[list(BASES), 1].to_numpy()
    a = pd.read_table(folder / "reads.tsv", header=None, dtype=np.int32).to_numpy()
    whole = summarize(a)
    orders = shuffled_indices(i, len(a))
    half = summarize(a[next(orders)])
    actual = whole[0].sum() / lengths.sum()
    np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-5)
    rows = []
    for j, chrom in enumerate(BASES):
        row = dict(sample=sid, group=group, specimen=material, depth=actual, chrom=chrom)
        for name, part in [("", whole), ("first_", half), ("second_", whole - half)]:
            bp, m, h, u = part[:, j]
            n = m + h + u
            row.update(
                {
                    name + k: v
                    for k, v in dict(
                        bp=bp,
                        m=m,
                        h=h,
                        u=u,
                        n=n,
                        m_pct=100 * m / n if n else np.nan,
                        h_pct=100 * h / n if n else np.nan,
                    ).items()
                }
            )
        row["covered"] = min(row["first_n"], row["second_n"]) >= 100
        rows.append(row)
    features = []
    if group == "CNS":
        return rows, features
    sites = candidate_calls(folder / "sites.tsv")
    for rep, order in enumerate(orders):
        total = a[order, 1].cumsum()
        for d in DEPTHS:
            # Stop at the whole molecule closest to the target autosomal base count.
            goal = d * lengths.sum()
            k = int(total.searchsorted(goal))
            k += int(total[k] - goal < goal - total[k - 1])
            keep = np.zeros(len(a), bool)
            keep[order[:k]] = True
            bp, m, h, u = summarize(a[keep])
            mut = spectrum(sites, keep)
            cn = np.log2((bp + 1) / (bp.sum() + 22) / (lengths / lengths.sum()))
            n = m + h + u
            assert n.min() > 0
            row = dict(
                sample=sid,
                group=group,
                depth=d,
                replicate=rep,
                actual=bp.sum() / lengths.sum(),
                molecules=k,
                calls=n.sum(),
                candidates=mut.sum(),
            )
            for prefix, vector in [("cn", cn), ("m", m / n), ("h", h / n)]:
                row.update({prefix + str(j + 1): v for j, v in enumerate(vector)})
            row.update(dict(zip(SBS, mut)))
            features.append(row)
    print(
        sid,
        "candidate sites at 0.03x",
        np.median([r["candidates"] for r in features if r["depth"] == 0.03]),
        flush=True,
    )
    return rows, features


def add_cell_fractions(meta, features):
    """Recover EB50 from precisely the same molecule prefixes used for genomic features."""
    from eb50_depth import blood, fit, core, torch, counts, predict

    torch.set_num_threads(1)
    blood.inference.bench.WORKERS = 8
    ix = np.load(fit.OBS / "final/panel.npz")["ix"]
    model, panel, recipe, _ = blood.prepare_model(ix, [])
    classes = core.class_list(core.load_references())
    reference = pd.read_table(FIG.parent / "Fig4/source_data/blood_model_update/patient_projections.tsv")
    expected = reference.pivot(index="sample", columns="cell_type", values="consensus_fraction")[classes]
    lookup = np.full(ix.max() + 1, -1)
    lookup[ix] = np.arange(len(ix))
    batch, keys = [], []
    for i, sid in meta.loc[meta.domain.eq("blood"), "sample"].items():
        folder = FIG / "work/depth" / sid
        bp = pd.read_table(folder / "reads.tsv", header=None, usecols=[1])[1].to_numpy()
        with np.load(folder / "eb50.npz") as z:
            read = z["read"]
            site = z["site"]
            state = z["modified"]
            region = lookup[z["feature"]]
        assert region.min() >= 0
        batch.append(counts(site, region, state, np.ones(len(site), bool), len(ix)))
        keys.append((sid, None))
        orders = shuffled_indices(i, len(bp))
        next(orders)
        for rep, order in enumerate(orders):
            subset = features[features["sample"].eq(sid) & features.replicate.eq(rep)]
            for idx, row in subset.iterrows():
                selected = order[: int(row.molecules)]
                np.testing.assert_allclose(bp[selected].sum() / 2875001522, row.actual, atol=1e-9)
                keep = np.zeros(len(bp), bool)
                keep[selected] = True
                batch.append(counts(site, region, state, keep[read], len(ix)))
                keys.append((sid, idx))
    pred = np.concatenate(
        [predict(batch[j : j + 128], ix, model, panel, recipe) for j in range(0, len(batch), 128)]
    )
    for (sid, idx), p in zip(keys, pred):
        if idx is None:
            np.testing.assert_allclose(p, expected.loc[sid].to_numpy(), atol=1e-5)
        else:
            for name, value in zip(classes, p):
                features.at[idx, "EB50_" + name] = float(value)
    assert features.filter(like="EB50_").shape[1] == 17
    np.testing.assert_allclose(features.filter(like="EB50_").sum(axis=1), 1, atol=1e-5)
    return features


def diagnostic(features):
    # Only labels from the other 15 donors enter each model. No imputation
    # with diagnosis, library size, compartment or native-depth measurements.
    models = {
        "Copy number": ("CN",),
        "Substitutions": ("SNV",),
        "CpG states": ("CpG",),
        "Genomic": ("CN", "SNV"),
        "Combined": ("CN", "SNV", "CpG"),
        "EB50": ("Cells",),
        "All layers": ("CN", "SNV", "CpG", "Cells"),
    }
    scores = []
    for (d, rep), group in features.groupby(["depth", "replicate"]):
        x = group.set_index("sample")

        def chrom(prefix):
            return x[[prefix + str(i) for i in range(1, 23)]]

        # Require at least 20 sites. Incomplete spectra are treated as an
        # unavailable block in that fold by the shared complete-feature rule.
        spectrum = x[SBS].div(x.candidates.where(x.candidates >= 20), axis=0)
        blocks = {
            "Cells": x.filter(like="EB50_"),
            "CN": chrom("cn"),
            "SNV": spectrum,
            "CpG": pd.concat([chrom("m"), chrom("h")], axis=1),
        }
        y = evaluate(
            x.index.to_numpy(), x.group.to_numpy(), blocks, models, folds=[(i,) for i in range(len(x))]
        )
        y["depth"], y["replicate"] = d, rep
        y["complete_spectra"] = int((x.candidates >= 20).sum())
        scores.append(y)
    pred = pd.concat(scores, ignore_index=True)
    pred["bits"] = np.log2(3) - pred.loss_bits
    write(pred, "layer_predictions")
    rng = np.random.default_rng(SEED)
    results = []
    for d, g in pred.groupby("depth"):
        donors = g.groupby(["truth", "donor", "model"])[["correct", "bits"]].mean().unstack()
        # Draw the same donor indices for every model in each bootstrap.
        indices = [
            np.where(donors.index.get_level_values("truth") == c)[0] for c in ("ALL", "AML", "Control")
        ]
        resamples = [rng.choice(idx, (10000, len(idx))) for idx in indices]
        for metric in ("correct", "bits"):
            values = donors[metric].copy()
            values["Increment"] = values.Combined - values.Genomic
            values["With EB50"] = values["All layers"] - values.Genomic
            values["EB50 increment"] = values["All layers"] - values.Combined
            point = values.groupby(level=0).mean().mean()
            boot = np.mean([values.to_numpy()[ix].mean(axis=1) for ix in resamples], axis=0)
            for j, name in enumerate(values.columns):
                lo, hi = np.quantile(boot[:, j], [0.025, 0.975])
                results.append(
                    dict(
                        depth=d,
                        model=name,
                        metric=metric,
                        estimate=point[name],
                        lower=lo,
                        upper=hi,
                        donors=len(values),
                        repeats=REPS,
                    )
                )
    result = pd.DataFrame(results)
    write(result, "layer_metrics")
    print(result.query("depth==0.03").round(4).to_string(index=False))


def signature(meta):
    ref = pd.read_table(OUT / "blast_reference.tsv").query("status=='retained'")
    calls = pd.read_table(OUT / "cpg_marker_counts.tsv")
    tab = calls.merge(ref, on=["chrom", "start"], validate="many_to_one")
    assert len(tab) == len(calls)
    tab["n"] = tab.m + tab.h + tab.u
    assert tab.n.min() > 0
    tab["m_pct"] = 100 * tab.m / tab.n
    tab["h_pct"] = 100 * tab.h / tab.n
    tab["modified_pct"] = tab.m_pct + tab.h_pct
    tab["difference_pp"] = tab.modified_pct - 100 * tab.normal_beta
    p = tab.groupby("sample").agg(
        sites=("probe", "size"),
        calls=("n", "sum"),
        m_pct=("m_pct", "mean"),
        h_pct=("h_pct", "mean"),
        modified_pct=("modified_pct", "mean"),
        difference_pp=("difference_pp", "mean"),
        normal_beta=("normal_beta", "mean"),
        ALL_beta=("ALL_beta", "mean"),
    )
    p = p.join(meta.set_index("sample")[["group", "specimen", "mean_depth_x"]])
    write(p.reset_index(), "all_signature")
    tests = []
    for label in ["ALL", "AML"]:
        for pb in [False, True]:
            subset = p[p.specimen.eq("Peripheral blood")] if pb else p
            a, b = [subset.loc[subset.group == g, "difference_pp"] for g in [label, "Control"]]
            tests.append(
                dict(
                    group=label,
                    peripheral_only=pb,
                    cases=len(a),
                    controls=len(b),
                    median_cases=a.median(),
                    median_controls=b.median(),
                    delta_pp=a.median() - b.median(),
                    raw_p=(
                        mannwhitneyu(a, b, alternative="two-sided", method="exact").pvalue
                        if len(a) > 1
                        else np.nan
                    ),
                )
            )
    write(pd.DataFrame(tests), "signature_tests")
    print(pd.DataFrame(tests).round(4))


def main():
    meta = pd.read_table(OUT / "clinical.tsv")
    meta["group"] = meta.clinical_group.map(LABEL).where(meta.domain == "blood", "CNS")
    meta["specimen"] = meta.registry_specimen
    assert meta.loc[meta["sample"].eq("LocalStudya2d6a6a8276176f8"), "specimen"].item() == "CNS tissue"
    assert meta.group.value_counts().to_dict() == dict(Control=7, ALL=6, AML=3, CNS=11)
    signature(meta)
    jobs = list(meta[["sample", "group", "specimen", "mean_depth_x"]].itertuples(name=None))
    profiles, features = [], []
    with ProcessPoolExecutor(4) as pool:
        for p, f in pool.map(process, jobs):
            profiles.extend(p)
            features.extend(f)
    write(pd.DataFrame(profiles), "chromosome_marks")
    x = add_cell_fractions(meta, pd.DataFrame(features))
    write(x, "layer_inputs")
    diagnostic(x)


if __name__ == "__main__":
    main()
