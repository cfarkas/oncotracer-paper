"""Retrospective ALL versus AML classification from the exact dots in Figure 8D.

Public cross-validation estimates performance within GSE280090. The transfer
fit sees only the public cohort. The local linked-read exercise is separate.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
import torch
from torch import nn

from genomic_context import display_samples

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
WORK = HERE.parent / "work" / "subtype"
PUBLIC = "GSE280090"
LOCAL = "This Study"
CV, TRANSFER, LINKED = "Public CV", "Study transfer", "Study leave-one-out"
MAIN = "Network"
MYELOID = "Myeloid progenitor"
EPOCHS = 40
SEEDS = (83, 137, 251, 337, 467)


def read(name):
    return pd.read_table(OUT / (name + ".tsv"))


def save(name, frame):
    frame.to_csv(
        OUT / ("subtype_" + name + ".tsv"), sep="\t", index=False, float_format="%.12g"
    )


def design():
    meta = read("coverage").query("diagnosis!='Control'").set_index("unit")
    people = display_samples()
    a = read("marker_signal").query("diagnosis!='Control'").copy()
    a["sample"] = a.unit.map(people.set_index("unit")["sample"])
    b = read("public_markers")
    columns = ["unit", "sample", "state", "modified_pct", "covered", "sites"]
    dots = pd.concat([b[columns], a[columns]], ignore_index=True)
    assert dots.groupby("unit")["sample"].nunique().eq(1).all()
    codes = dots.groupby("unit")["sample"].first()
    order = list(meta[meta.study == PUBLIC].index) + list(
        people[people.diagnosis != "Control"].unit
    )
    meta = meta.loc[order].copy()
    meta["sample"] = meta.index.map(codes)
    assert meta["sample"].is_unique and meta["sample"].notna().all()
    assert meta.study.eq(PUBLIC).sum() == 36 and meta.study.eq(LOCAL).sum() == 9
    meta = meta.set_index("sample")[["study", "diagnosis", "tissue"]]
    dots["missing_pct"] = 100 * (1 - dots.covered / dots.sites)

    def matrix(field):
        z = dots.pivot(index="sample", columns="state", values=field).loc[meta.index]
        assert z.shape == (45, 17) and np.isfinite(z).all().all()
        return z

    return meta, matrix("modified_pct"), matrix("missing_pct")


class Classifier(nn.Module):
    """The first two hidden layers contain eight and four units."""

    def __init__(self, width):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(width, 8), nn.Tanh(), nn.Linear(8, 4), nn.Tanh(), nn.Linear(4, 1)
        )

    def forward(self, x):
        return self.layers(x).squeeze(-1)


def standardize(train, test):
    mu, sd = train.mean(0), train.std(0)
    sd = np.where(sd > 1e-9, sd, 1.0)
    return (train - mu) / sd, (test - mu) / sd, mu, sd


def loss(y, p):
    """Average the two class-specific log losses with equal weight."""
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return -0.5 * (np.log(p[y == 1]).mean() + np.log1p(-p[y == 0]).mean())


def network(x, y, test, *, history=False, store_states=None):
    train, other, mu, sd = standardize(x, test)
    a, b = torch.from_numpy(train), torch.from_numpy(other)
    target = torch.from_numpy(y.astype("f8"))
    weights = 0.5 * len(y) / np.bincount(y)[y]
    criterion = nn.BCEWithLogitsLoss(weight=torch.from_numpy(weights))
    traces = []
    models = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = Classifier(a.shape[1]).double()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.05)
        scores = []
        for epoch in range(EPOCHS + 1):
            if epoch:
                optimizer.zero_grad(set_to_none=True)
                criterion(model(a), target).backward()
                optimizer.step()
            if history or epoch == EPOCHS:
                with torch.no_grad():
                    scores.append(torch.sigmoid(model(torch.cat([a, b]))).numpy())
        traces.append(scores)
        models.append(model.state_dict())
    if store_states is not None:
        # Numeric weights and public training scalers only. Do not store study measurements.
        parameters = {k: np.stack([s[k].numpy() for s in models]) for k in models[0]}
        np.savez(
            WORK / "network.npz",
            mean=mu,
            sd=sd,
            states=np.array(store_states),
            seeds=np.array(SEEDS),
            epochs=EPOCHS,
            **parameters,
        )
    avg = np.mean(traces, axis=0)
    return avg[:, : len(a)], avg[:, len(a) :], np.array(traces)[:, -1, len(a) :]


def logistic(x, y, test):
    train, other, _, _ = standardize(x, test)
    clf = LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000)
    return clf.fit(train, y).predict_proba(other)[:, 1]


def performance(pred, key="model"):
    rows = []
    for (evaluation, name), x in pred.groupby(["evaluation", key], sort=False):
        y = x.diagnosis.eq("ALL").astype(int).to_numpy()
        call = x.score.ge(0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, call, labels=[0, 1]).ravel()
        ci = (
            binomtest(int(tp + tn), len(x)).proportion_ci()
            if evaluation == TRANSFER
            else None
        )
        rows.append(
            dict(
                evaluation=evaluation,
                model=name,
                n=len(x),
                correct=tp + tn,
                accuracy=(tp + tn) / len(x),
                ci_low=ci.low if ci else np.nan,
                ci_high=ci.high if ci else np.nan,
                all_precision=tp / (tp + fp) if tp + fp else np.nan,
                aml_precision=tn / (tn + fn) if tn + fn else np.nan,
                all_recall=tp / (tp + fn),
                aml_recall=tn / (tn + fp),
                balanced_accuracy=0.5 * (tp / (tp + fn) + tn / (tn + fp)),
                all_f1=2 * tp / (2 * tp + fp + fn),
                aml_f1=2 * tn / (2 * tn + fp + fn),
                macro_f1=f1_score(y, call, average="macro"),
                roc_auc=roc_auc_score(y, x.score),
                balanced_log_loss=loss(y, x.score.to_numpy()),
                aml_as_aml=tn,
                aml_as_all=fp,
                all_as_aml=fn,
                all_as_all=tp,
            )
        )
    return pd.DataFrame(rows).rename(columns={"model": key})


def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    WORK.mkdir(parents=True, exist_ok=True)
    meta, dots, missing = design()
    x = dots.to_numpy()
    sparse = missing.to_numpy()
    y = meta.diagnosis.eq("ALL").astype(int).to_numpy()
    pub = np.flatnonzero(meta.study == PUBLIC)
    local = np.flatnonzero(meta.study == LOCAL)
    assert (
        np.array_equal(pub, np.arange(len(pub)))
        and y[pub].sum() == 11
        and y[local].sum() == 6
    )
    flags = meta.iloc[pub]
    strata = flags.diagnosis + " " + flags.tissue
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=7841)
    folds = list(cv.split(pub, strata))
    markers = dots.columns.to_list()
    history, records, ablations, single = [], [], [], []

    def record(name, score, *, by_state=False):
        destination = single if by_state else records
        for i, v in zip(test, score, strict=True):
            person = meta.iloc[i]
            destination.append(
                dict(
                    evaluation=task,
                    model=name,
                    fold=k,
                    sample=meta.index[i],
                    study=person.study,
                    diagnosis=person.diagnosis,
                    tissue=person.tissue,
                    score=v,
                    call="ALL" if v >= 0.5 else "AML",
                )
            )

    # A single fixed budget. Validation labels are used only to report loss.
    for k, (train, test) in enumerate(folds + [(pub, local)], 1):
        task = TRANSFER if k == 6 else CV
        assert set(train) <= set(pub) and set(train).isdisjoint(test)
        fitted, forecasts, starts = network(
            x[train],
            y[train],
            x[test],
            history=task == CV,
            store_states=markers if task == TRANSFER else None,
        )
        record(MAIN, forecasts[-1])
        if task == CV:
            for step, (a, b) in enumerate(zip(fitted, forecasts, strict=True)):
                history.append(
                    dict(
                        fold=k,
                        epoch=step,
                        n_fit=len(train),
                        n_held_out=len(test),
                        training=loss(y[train], a),
                        held_out=loss(y[test], b),
                    )
                )
        else:
            sd = pd.DataFrame(starts.T, columns=[f"seed_{i}" for i in SEEDS])
            sd.insert(0, "sample", meta.index[test])
            save("starts", sd)
        _, aug, _ = network(np.c_[x, sparse][train], y[train], np.c_[x, sparse][test])
        record("Network + sparsity", aug[-1])
        for name, features in [
            ("Ridge logistic", x),
            ("Sparsity only", sparse),
        ]:
            record(name, logistic(features[train], y[train], features[test]))
        # Each omission is a full refit on the public training subset.
        for j, state in enumerate(markers):
            # Classifying with just this input and refitting without it answer
            # different questions. Match the folds and scaler rules in both tests.
            univariate = logistic(x[train, j : j + 1], y[train], x[test, j : j + 1])
            record(state, univariate, by_state=True)
            if state == MYELOID:
                record("Myeloid only", univariate)
            subset = np.delete(x, j, axis=1)
            _, reduced, _ = network(subset[train], y[train], subset[test])
            for i, full, omit in zip(test, forecasts[-1], reduced[-1], strict=True):
                ablations.append(
                    dict(
                        evaluation=task,
                        sample=meta.index[i],
                        omitted=state,
                        diagnosis=meta.diagnosis.iloc[i],
                        full_score=full,
                        omitted_score=omit,
                    )
                )

    # Only the study data retain read identities. Never impute linkage for public cases.
    pairs = read("linked_cpg").set_index(["sample", "state"])
    extra = np.column_stack(
        [
            pairs[k].unstack().loc[meta.index[local], markers].to_numpy()
            for k in ["both_pct", "discordant_pct"]
        ]
    )
    assert np.isfinite(extra).all()
    task = LINKED
    for k, i in enumerate(local, 1):
        test = np.array([i])
        use = local != i
        for name, features in [
            ("Ridge logistic", x[local]),
            ("Ridge + linked pairs", np.c_[x[local], extra]),
            ("Linked pairs only", extra),
        ]:
            record(name, logistic(features[use], y[local[use]], features[~use]))
    isolated = pd.DataFrame(single).rename(columns={"model": "state"})
    save("single_predictions", isolated)
    save("single_metrics", performance(isolated, key="state"))
    pred = pd.DataFrame(records)
    metrics = performance(pred)
    save("predictions", pred)
    save("metrics", metrics)
    save("curves", pd.DataFrame(history))
    save("omissions", pd.DataFrame(ablations))
    print(
        metrics[["evaluation", "model", "n", "correct", "macro_f1", "roc_auc"]]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
