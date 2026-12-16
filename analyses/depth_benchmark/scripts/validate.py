"""Reconstruct matched-depth performance from donor predictions in Table 11."""

from pathlib import Path
import json, hashlib, subprocess, sys

FIG = Path(__file__).resolve().parents[1]
EXT = FIG.parent / "external_methylomes"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    subprocess.run([sys.executable, EXT / "scripts/validate.py"], check=True)
    import numpy as np
    import pandas as pd
    from sklearn.metrics import f1_score, balanced_accuracy_score

    folder = FIG / "paired"
    z = pd.read_table(folder / "inputs.tsv")
    assert len(z) == 168 and (z.actual - 0.03).abs().max() < 0.0001
    assert z.groupby(["sample", "replicate"]).platform.nunique().eq(2).all()
    assert z.candidates.min() >= 20
    predictions = pd.read_table(folder / "predictions.tsv")
    keys = ["task", "platform", "model", "replicate"]
    actual = pd.read_table(folder / "draw_scores.tsv").set_index(keys)
    assert len(actual) == predictions.groupby(keys).ngroups
    for ids, group in predictions.groupby(keys):
        n = {"Three classes":16, "ALL vs controls":13, "AML vs controls":10,
             "Paired":7, "Two held out":7}[ids[0]]
        if ids[0].endswith("vs controls"):
            assert set(group.truth) == {ids[0].split()[0], "Control"}
            assert group.training_donors.eq(n-1).all()
            target = np.where(group.truth == "Control", group.p_Control, 1-group.p_Control)
            np.testing.assert_allclose(group.p_true, target, atol=1e-9)
        assert len(group) == group.donor.nunique() == n
        y, p = group.truth, group.predicted
        f1 = f1_score(y, p, average="macro")
        bal = balanced_accuracy_score(y, p)
        v = actual.loc[ids]
        np.testing.assert_allclose(
            [v.accuracy, v.macro_f1, v.balanced_accuracy], 100 * np.array([(y == p).mean(), f1, bal])
        )
    assert set(pd.read_table(folder / "comparisons.tsv").combinations) == {128}
    mixed = pd.read_table(EXT / "results/augmented_folds.tsv")
    aug = pd.read_table(folder / "augmentation_draws.tsv")
    summary = pd.read_table(folder / "augmentation.tsv")
    for (task, training, rep), grp in mixed.groupby(["task", "training", "replicate"]):
        y, p = grp.truth, grp.predicted
        res = aug[(aug.task == task) & (aug.training == training) & (aug.replicate == rep)].squeeze()
        np.testing.assert_allclose([res.accuracy, res.macro_f1, res.balanced_accuracy],
                                   100*np.array([(y==p).mean(),f1_score(y,p,average="macro"),balanced_accuracy_score(y,p)]))
        if training == "Local" and task in ("ALL vs controls", "AML vs controls", "Three classes"):
            test = predictions.query("task==@task & model=='EB50' & replicate==@rep").set_index("donor").loc[grp.donor]
            assert test.predicted.tolist() == list(p)
            np.testing.assert_allclose(test.p_true, grp.p_true, atol=2e-7)
    for row in summary.itertuples():
        scores = aug[aug.task == row.task].groupby("training")[row.metric].mean()
        np.testing.assert_allclose([row.local, row.augmented, row.change_pp],
                                   [scores.iloc[0], scores.iloc[1], scores.iloc[1]-scores.iloc[0]], atol=1e-7)
        assert row.assignments == 2**row.donors
        np.testing.assert_allclose(row.raw_p, row.extreme / row.assignments)
    tests = pd.read_table(folder / "binary_tests.tsv")
    null = pd.read_table(folder / "binary_assignments.tsv")
    for row in tests.itertuples():
        assignments = null[null.task == row.task]
        assert len(assignments) == row.assignments and assignments.observed.sum()==1
        assert (assignments[row.model] >= row.observed_bits-1e-8).sum() == row.at_least_observed
        np.testing.assert_allclose(row.raw_p, row.at_least_observed / row.assignments)
    paths = [
        *sorted((EXT / "results").glob("*.tsv")),
        *sorted((EXT / "scripts").glob("*.py")),
        EXT / "scripts/bed_counts.cpp",
        *sorted((FIG / "scripts").glob("*.py")),
        *sorted(folder.glob("*.tsv")),
        FIG / "scripts/template_depth.cpp",
        FIG / "scripts/short_reads.sh",
    ]
    audit = dict(status="passed", sha256={str(p.relative_to(FIG.parent)): sha(p) for p in paths})
    (FIG / "provenance/validation.json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    main()
