"""Reproduce the Tian fit before calculating uncertainty for the four lineages."""

import sys
import numpy as np
import pandas as pd

from case_models import CODES, ROOT, save

sys.path.insert(0, str(ROOT / 'Fig4/cns_fine'))
import analyze as tian


def lineage_intervals():
    sid = CODES["Sturgeon"]
    sources, selected = tian.resolve_sources(ROOT)
    samples = sorted((row for row in tian.read_tsv(sources["library_inventory"])
                      if row["domain"] == "CNS"), key=lambda row: row["sample"])
    i, = [i for i, sample in enumerate(samples) if sample["sample"] == sid]
    marker, reads, calls, _ = tian.observations("Tian7", samples[i], selected, None)
    rid = np.unique(reads, return_inverse=True)[1]
    nreads = int(rid.max()) + 1
    results = pd.read_table(tian.OUT / "tian_projections.tsv").query("sample == @sid").set_index("subtype")
    assert results.informative_reads.eq(nreads).all() and results.assessable.all()
    atlas = pd.read_table(tian.TIAN, float_precision="round_trip")[results.index].to_numpy()
    method, = results.method.unique()

    def fit(weights):
        n = np.bincount(marker, weights=weights, minlength=len(atlas))
        m = np.bincount(marker, weights=weights*calls, minlength=len(atlas))
        return tian.solver(atlas, n, method)(m)

    # The marker calls from a given molecule travel together in every draw.
    count = tian.load_json(tian.POLICY)["bootstrap_replicates"]
    panel = tian.load_json(tian.ROUTING)["CNS"]["references"].index("Tian7")
    rng = np.random.default_rng([20261201, panel*1000+i])
    estimate = fit(np.ones(len(marker)))
    boot = np.array([fit(rng.multinomial(nreads, np.full(nreads, 1/nreads))[rid]) for _ in range(count)])
    np.testing.assert_allclose(estimate, results.fraction, atol=1e-9)
    np.testing.assert_allclose(np.quantile(boot, [.05,.95], axis=0),
                               results[["lower90","upper90"]].to_numpy().T, atol=1e-9)
    np.testing.assert_allclose(boot.sum(axis=1), 1)
    # Aggregate first. Adding the lower and upper limits separately would
    # discard the covariance among subtypes constrained to sum to one.
    data = pd.read_table(ROOT / "Fig4/source_data/figure4_displayed_compositions.tsv")
    case = data[data["sample"].eq(sid)]
    parent = case.query("level == 'fine'").set_index("cell_type").parent.loc[results.index]
    groups = pd.get_dummies(parent, dtype=float)
    fractions = estimate @ groups.to_numpy()
    low, high = np.quantile(boot @ groups.to_numpy(), [.05,.95], axis=0)
    broad = case.query("level == 'broad'").set_index("cell_type")
    np.testing.assert_allclose(fractions, broad.loc[groups.columns, "fraction"], atol=1e-9)
    return pd.DataFrame(dict(sample=sid, lineage=groups.columns, method=method, reads=nreads,
                             draws=count, fraction=fractions, lower90=low, upper90=high))


if __name__ == "__main__":
    intervals = lineage_intervals()
    save(intervals, "case_lineage_intervals")
    print(intervals.to_string(index=False))
