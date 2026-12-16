"""Compare reference methylation contrasts with local profiles. Permute only whole donors."""

import numpy as np
import pandas as pd
from scipy.stats import rankdata, false_discovery_control
from atlas import ROOT, OUT, save

BLOOD = {
    "B cells": ["Naive B cell", "Memory B cell"],
    "CD4 T": ["Naive CD4 T cell", "Memory CD4 T cell", "Regulatory T cell"],
    "CD8 T": ["Naive CD8 T cell", "Memory CD8 T cell"],
    "NK": ["NK cell"],
    "Monocytes": ["Monocyte"],
}
CNS = {
    "Astrocytes": "Astro",
    "Oligodendrocytes": "Oligo",
    "OPCs": "OPC",
    "Microglia": "Micro",
    "Endothelium": "Endo",
    "Excitatory": "Exc",
    "Inhibitory": "Inh",
}

# Only lineages with a clear correspondence between the two reference taxonomies enter the test.
MATCH = {
    "B cells": ["c7-b1", "c7-b4"],
    "CD4 T": ["c1-b8", "c15-b0", "c15-b1"],
    "CD8 T": ["c1-b12", "c15-b2", "c15-b3"],
    "NK": ["c27-b3", "c27-b5"],
    "Monocytes": ["c0-b10"],
    "Astrocytes": ["c31-b0"],
    "Oligodendrocytes": ["c14-b0", "c14-b1", "c14-b3", "c14-b4"],
    "OPCs": ["c14-b2"],
    "Microglia": ["c0-b16"],
    "Endothelium": ["c3-b13"],
    "Excitatory": [f"c10-b{i}" for i in range(14)],
    "Inhibitory": [f"c16-b{i}" for i in range(14)],
}


def get(name):
    return pd.read_table(OUT / (name + ".tsv"))


def datasets():
    a = pd.read_table(ROOT / "Fig4/source_data/blood_model_update/patient_projections.tsv")
    a = a.pivot(index="sample", columns="cell_type", values="consensus_fraction")
    b = pd.read_table(ROOT / "analyses/external_methylomes/results/external_features.tsv").query(
        'depth=="full"'
    )
    b = b.set_index("sample").filter(like="EB50_").rename(columns=lambda c: c[5:])
    m = pd.read_table(ROOT / "Fig5/source_data/clinical.tsv").set_index("sample")
    sub = pd.read_table(ROOT / "analyses/external_methylomes/results/cohort.tsv").set_index("sample")
    for study, d, group in [("This Study", a, m.clinical_group), ("GSE280090", b, sub.lineage)]:
        y = pd.DataFrame({label: d[names].sum(axis=1) for label, names in BLOOD.items()})
        yield "blood", study, y, group.loc[y.index], y.index.to_series()
    q = pd.read_table(ROOT / "Fig4/cns_fine/source_data/tian_projections.tsv").query("assessable")
    t = q.pivot(index="sample", columns="cell_type", values="fraction")
    y = t[list(CNS.values())].set_axis(list(CNS), axis=1)
    yield "CNS", "This Study", y, m.domain.loc[y.index], m.donor.loc[y.index]


def standard(v):
    v = v - v.mean(axis=0, keepdims=True)
    norm = np.linalg.norm(v, axis=0, keepdims=True)
    assert np.all(norm > 0)
    return v / norm


def test():
    # All eligible factors enter the projection. Only the figure uses a shorter list.
    z = get("reference_cell_factors").query("eligible")
    records = []
    details = []
    global_rows = []
    ranks = 100000
    rng = np.random.default_rng(91717)
    for tissue, study, y, group, donor in datasets():
        r = z[z.domain == tissue].pivot(index="subtype", columns="factor", values="difference_pp")
        ref = np.array([r.loc[MATCH[k]].mean(axis=0).values for k in y.columns])
        # Use one template for each broad lineage. Remove the mean over lineages
        # and each lineage's average shift across all factors.
        ref -= ref.mean(axis=0)
        ref -= ref.mean(axis=1, keepdims=True)
        profiles = get("local_factor_profiles" if study == "This Study" else "public_factor_profiles")
        profiles = profiles[profiles["sample"].isin(y.index)]
        assert profiles.eligible.all()
        signal = profiles.pivot(index="sample", columns="factor", values="total_diff").loc[
            y.index, r.columns
        ]
        # The two CNS aliquots from one donor contribute one average to each statistic.
        y = y.groupby(donor).mean()
        signal = signal.groupby(donor).mean().loc[y.index]
        strata = group.groupby(donor).first().loc[y.index]
        measured = signal.values.copy()
        measured -= measured.mean(axis=0)
        measured -= measured.mean(axis=1, keepdims=True)
        coefficients = measured @ ref.T / (ref**2).sum(axis=1)
        # Rank association between cell fraction and an independently derived regional score.
        a = standard(rankdata(y.values, axis=0))
        b = standard(rankdata(coefficients, axis=0))
        perm = np.argsort(rng.random((ranks, len(y))), axis=1)
        grouped = np.tile(np.arange(len(y)), (ranks, 1))
        for level in strata.unique():
            pos = np.where(strata.values == level)[0]
            grouped[:, pos] = pos[np.argsort(perm[:, pos], axis=1)]
        obs = (a * b).sum(axis=0)

        def tail(order):
            value = np.einsum("snk,nk->sk", a[order], b, optimize=True)
            return (1 + (abs(value) >= abs(obs) - 1.0e-12).sum(axis=0)) / (ranks + 1)

        p = tail(perm)
        within = tail(grouped) if tissue == "blood" else p
        for j, cell in enumerate(y.columns):
            records.append(
                dict(
                    study=study,
                    domain=tissue,
                    cell=cell,
                    donors=len(y),
                    factors=len(r.columns),
                    rho=obs[j],
                    p=p[j],
                    p_grouped=within[j],
                )
            )
            details.append(
                pd.DataFrame(
                    dict(
                        study=study,
                        domain=tissue,
                        donor=y.index,
                        cell=cell,
                        fraction=y.iloc[:, j].values,
                        projection=coefficients[:, j],
                    )
                )
            )
        # One omnibus test per cohort compares an independently specified reference
        # combination to measured profiles. A matched donor dominates only one diagonal entry.
        predicted = y.values @ ref
        predicted -= predicted.mean(axis=0)
        kernel = predicted @ measured.T
        kernel /= np.linalg.norm(predicted) * np.linalg.norm(measured)
        trace = np.trace(kernel)

        def trace_p(ix):
            sim = kernel[ix, np.arange(len(y))].sum(axis=1)
            return (1 + (abs(sim) >= abs(trace) - 1e-12).sum()) / (len(sim) + 1)

        global_rows.append(
            dict(
                domain=tissue,
                study=study,
                donors=len(y),
                similarity=trace,
                p=trace_p(perm),
                p_grouped=trace_p(grouped) if tissue == "blood" else trace_p(perm),
            )
        )
    for name, rows in [("lineage_tests", records), ("cohort_tests", global_rows)]:
        t = pd.DataFrame(rows)
        for col in ["", "_grouped"]:
            t["q" + col] = false_discovery_control(t["p" + col].values)
        save(t, name)
        print(t.round(4).to_string(index=False))
    save(pd.concat(details), "lineage_scores")


if __name__ == "__main__":
    test()
