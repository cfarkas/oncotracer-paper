"""Like-for-like donor holdouts at 0.03x. Score each draw before averaging."""

from pathlib import Path
import sys
from itertools import product
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "Fig5/scripts"), str(ROOT / "run_settings/paper_figures")]
from multimodal_diagnosis import evaluate
from tf_common import LENGTHS
from native_depth import SBS

OUT = ROOT / "analyses/depth_benchmark/paired"
DEPTH = 0.03
R = 12
MODELS = {
    "Dosage": ("CN",),
    "Substitutions": ("SNV",),
    "Genomic": ("CN", "SNV"),
    "CpG states": ("CpG",),
    "EB50": ("Cells",),
    "All layers": ("CN", "SNV", "CpG", "Cells"),
}
NAMES = ["accuracy", "macro_f1", "balanced_accuracy"]


def save(frame, stem):
    frame.to_csv(OUT / (stem + ".tsv"), index=False, sep="\t", float_format="%.11g")


def paired_inputs():
    reg = pd.read_table(ROOT / "analyses/multimodal_diagnosis/cellular_cohort.tsv")
    paired = reg[reg.relationship == "Matched specimen"]
    assert paired.groupby("specimen_id").platform.nunique().eq(2).all()
    short = paired[paired.platform == "Illumina"]
    assert short.specimen_id.nunique() == 7 and len(short) == 7
    rows = []
    for row in short.itertuples():
        file = OUT / (row.library_id.split(":")[-1] + ".tsv")
        cn = np.loadtxt(file, max_rows=R, dtype=np.int64)
        sub = np.loadtxt(file, skiprows=R, dtype=np.int64)
        assert cn.shape == (R, 26) and sub.shape == (R, 7)
        assert (cn[:, 0] == np.arange(R)).all() and (sub[:, 0] == cn[:, 0]).all()
        for v, s in zip(cn, sub):
            j, size, bases, templates, *bp = v
            assert size == LENGTHS.sum() and sum(bp) == bases
            dosage = np.log2((np.array(bp) + 1) / (bases + 22) / (LENGTHS / size))
            rows.append(
                dict(
                    sample=row.specimen_id,
                    group=row.group,
                    platform="Illumina",
                    depth=DEPTH,
                    actual=bases / size,
                    molecules=templates,
                    replicate=j,
                    candidates=s[1:].sum(),
                    **dict(zip(SBS, s[1:])),
                    **{"cn" + str(k + 1): x for k, x in enumerate(dosage)}
                )
            )
    nano = pd.read_table(ROOT / "Fig5/source_data/layer_inputs.tsv")
    nano = nano[(nano.depth == DEPTH) & nano["sample"].isin(short.specimen_id)]
    x = pd.concat([pd.DataFrame(rows), nano.assign(platform="ONT")], ignore_index=True)
    assert x.groupby(["sample", "replicate"]).platform.nunique().eq(2).all() and len(x) == 168
    assert x.groupby("sample").group.nunique().eq(1).all()
    assert (x.actual - DEPTH).abs().max() < 0.0001
    print(x.groupby("platform")[["actual", "candidates"]].agg(["min", "median", "max"]))
    save(x, "inputs")
    return x


def fit(x, balanced=False):
    records = []
    for (tech, j), data in x.groupby(["platform", "replicate"]):
        d = data.set_index("sample").sort_index()

        def chrom(k):
            return d[[k + str(i) for i in range(1, 23)]]

        blocks = {"CN": chrom("cn"), "SNV": d[SBS].div(d.candidates.where(d.candidates >= 20), axis=0)}
        models = dict(MODELS)
        if tech == "ONT":
            blocks.update(CpG=pd.concat([chrom("m"), chrom("h")], axis=1), Cells=d.filter(like="EB50_"))
        else:
            models = {m: v for m, v in models.items() if set(v) <= set(blocks)}
        pred = evaluate(
            d.index.to_numpy(),
            d.group.to_numpy(),
            blocks,
            models,
            folds=None if balanced else [(i,) for i in range(len(d))],
        )
        records.append(pred.assign(replicate=j, platform=tech, depth=DEPTH))
    return pd.concat(records, ignore_index=True)


def metrics(y, p, k):
    # Arrays index independent draws and then donors. Never count redraws as new donors.
    actual = y[..., None] == np.arange(k)
    calls = p[..., None] == np.arange(k)
    tp = (actual & calls).sum(axis=-2)
    total = actual.sum(axis=-2)
    return (
        np.stack(
            [
                (p == y).mean(axis=-1),
                (2 * tp / (total + calls.sum(axis=-2))).mean(axis=-1),
                (tp / total).mean(axis=-1),
            ],
            axis=-1,
        )
        * 100
    )


def augmentation():
    """Compare fits on the same held-out local donors. Keep a donor's draws together."""
    source = ROOT / "analyses/external_methylomes/results/augmented_folds.tsv"
    folds = pd.read_table(source)
    rows, draws, recall = [], [], []
    for task, frame in folds.groupby("task"):
        labels = sorted(frame.truth.unique())
        k = len(labels)
        n = frame.donor.nunique()
        assert not frame.duplicated(["donor", "replicate", "training"]).any()
        a, b = [frame[frame.training == key].sort_values(["replicate", "donor"]).reset_index(drop=True)
                for key in ("Local", "Local + GSE280090")]
        keys = ["donor", "replicate", "truth"]
        assert a[keys].equals(b[keys]) and len(a) == n * R
        assert a.training_donors.eq(n-1).all() and b.training_donors.eq(b.public_training+n-1).all()
        def codes(series):
            return np.array([labels.index(v) for v in series]).reshape(R, n)
        truth = codes(a.truth)
        calls = [codes(part.predicted) for part in (a, b)]
        scores = [metrics(truth, p, k) for p in calls]
        info = dict(task=task, model="EB50", depth=DEPTH, donors=n, public_training=b.public_training.iloc[0])
        for part, drawscores in zip((a,b), scores):
            for j, score in enumerate(drawscores):
                draws.append(dict(info, training=part.training.iloc[0], public_training=part.public_training.iloc[0], replicate=j,
                                  **dict(zip(NAMES, score))))
            for label, records in part.groupby("truth"):
                recall.append(dict(task=task, training=part.training.iloc[0], truth=label,
                                   donors=records.donor.nunique(), repeats=R,
                                   correct_calls=records.predicted.eq(label).sum(),
                                   recall=records.predicted.eq(label).mean()))
        # Exact paired randomization of predictions, conditional on fitted folds.
        # Double-counting subsamples here would exaggerate the evidence.
        original, augmented = [v.mean(0) for v in scores]
        delta = augmented - original
        def average(p):
            return metrics(np.broadcast_to(truth, p.shape), p, k).mean(axis=1)
        extreme = np.zeros(len(NAMES), dtype=int)
        for start in range(0, 1 << n, 512):
            mask = np.arange(start, min(start + 512, 1 << n))[:, None, None]
            swap = ((mask >> np.arange(n)) & 1).astype(bool)
            u, v = calls
            differences = average(np.where(swap, u, v)) - average(np.where(swap, v, u))
            extreme += (np.abs(differences) >= np.abs(delta) - 1e-10).sum(0)
        for j, name in enumerate(NAMES):
            rows.append(dict(**info, metric=name, local=original[j], augmented=augmented[j],
                             change_pp=delta[j], assignments=1 << n, extreme=extreme[j],
                             raw_p=extreme[j] / (1 << n)))
    summary = pd.DataFrame(rows)
    from scipy.stats import false_discovery_control
    summary["q"] = false_discovery_control(summary.raw_p)
    save(summary, "augmentation")
    save(pd.DataFrame(draws), "augmentation_draws")
    save(pd.DataFrame(recall), "augmentation_recall")
    print(summary.query("metric == 'macro_f1'").round(4).to_string(index=False))


def main():
    inputs = paired_inputs()
    pairs = fit(inputs)
    # Leave one ALL donor and one control out together so training counts
    # cannot disclose the class of a single withheld specimen.
    balanced = fit(inputs, balanced=True)
    save(balanced, "paired_folds")
    keys = ["platform", "model", "replicate", "donor", "truth", "depth", "training_donors"]
    z = balanced.groupby(keys, as_index=False)[["p_ALL", "p_Control"]].mean()
    z["correct"] = (np.where(z.p_ALL > z.p_Control, "ALL", "Control") == z.truth).astype(int)
    large = pd.concat(
        [pd.read_table(ROOT / "Fig5/source_data" / (n + "_predictions.tsv")) for n in ("layer", "tf")]
    )
    large = large[large.depth == DEPTH].assign(platform="ONT")
    rows = []
    conf = []
    predictions = []
    scores = []
    values = {}
    binary = pd.read_table(OUT / "binary_folds.tsv")
    tasks = [("Paired", pairs), ("Two held out", z), ("Three classes", large)]
    tasks.extend(binary.groupby("task"))
    for task, df in tasks:
        labels = sorted(df.truth.unique())
        k = len(labels)
        cols = ["p_" + l for l in labels]
        prob = df[cols].to_numpy()
        assert (np.isclose(prob, prob.max(axis=1, keepdims=True), atol=1e-12, rtol=0).sum(axis=1) == 1).all()
        df = df.assign(task=task, predicted=np.array(labels)[prob.argmax(axis=1)])
        np.testing.assert_equal(df.correct.to_numpy(), (df.predicted == df.truth).astype(int).to_numpy())
        predictions.append(df)
        for (tech, name), z in df.groupby(["platform", "model"]):
            z = z.sort_values(["replicate", "donor"])
            n = z.donor.nunique()
            assert len(z) == R * n and not z.duplicated(["donor", "replicate"]).any()
            y = np.array([labels.index(l) for l in z.truth]).reshape(R, n)
            pred = np.array([labels.index(l) for l in z.predicted]).reshape(R, n)
            assert (y == y[0]).all()
            score = metrics(y, pred, k)
            if task in ("Paired", "Two held out"):
                values[task, tech, name] = pred
                truth = y
            desc = dict(task=task, platform=tech, model=name, donors=n, depth=DEPTH)
            for j, m in enumerate(NAMES):
                rows.append(
                    dict(
                        **desc,
                        metric=m,
                        mean=score[:, j].mean(),
                        minimum=score[:, j].min(),
                        maximum=score[:, j].max()
                    )
                )
            for j, v in enumerate(score):
                scores.append(dict(**desc, replicate=j, **dict(zip(NAMES, v))))
            for a in labels:
                for b in labels:
                    sel = z[z.truth == a]
                    hits = (sel.predicted == b).sum()
                    conf.append(
                        dict(
                            **desc,
                            truth=a,
                            predicted=b,
                            draw_calls=hits,
                            denominator=len(sel),
                            percent=100 * hits / len(sel),
                            mean_donors=hits / R
                        )
                    )
    # Swap complete bundles of twelve predictions per specimen. This evaluates
    # the observed cross-fitted predictions conditional on their training folds.
    swaps = np.asarray(list(product([False, True], repeat=7)))[:, None, :]
    diff = []
    for task in ["Paired", "Two held out"]:
        for t, m, b in [
            ("Illumina", "Genomic", "Genomic"),
            ("Illumina", "Genomic", "All layers"),
            ("ONT", "Genomic", "All layers"),
            ("Illumina", "Dosage", "Dosage"),
            ("Illumina", "Genomic", "EB50"),
        ]:
            a = values[task, t, m]
            c = values[task, "ONT", b]
            perf = lambda v: metrics(np.broadcast_to(truth, v.shape), v, 2).mean(axis=1)
            d = perf(np.where(swaps, a, c)) - perf(np.where(swaps, c, a))
            for j, metric in enumerate(NAMES):
                diff.append(
                    dict(
                        task=task,
                        reference=t,
                        baseline=m,
                        alternative="ONT",
                        model=b,
                        metric=metric,
                        difference=d[0, j],
                        combinations=len(d),
                        p=(abs(d[:, j]) >= abs(d[0, j]) - 1e-10).mean(),
                    )
                )
    tab = pd.DataFrame(rows)
    for df, k in [
        (pd.concat(predictions), "predictions"),
        (pd.DataFrame(conf), "confusion"),
        (pd.DataFrame(scores), "draw_scores"),
        (tab, "performance"),
        (pd.DataFrame(diff), "comparisons"),
    ]:
        save(df, k)
    print(tab.pivot(index=["task", "platform", "model"], columns="metric", values="mean").round(2))
    print(pd.DataFrame(diff).round(3))
    augmentation()


if __name__ == "__main__":
    main()
