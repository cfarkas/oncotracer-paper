"""Independent checks on the exported clinical table, plotted results and read support."""

import pandas as pd, numpy as np, hashlib, itertools, json
from pathlib import Path
from scipy import stats
from statsmodels.stats.multitest import multipletests
import sys

root = Path(__file__).resolve().parents[3]
sub = root / "Supplementary_Tables"
dest = root / "analyses/clinical_associations/results"


def data(n):
    return pd.read_table(dest / (n + ".tsv"))


t = pd.read_csv(dest / "tests.csv.gz", low_memory=False)
assert len(t) == 628973 and t.p.count() == 620369 and t.p_r.count() == 535474


def check(x, y):
    np.testing.assert_allclose(x, y, rtol=2e-6, atol=2e-12)


v = t[t.p.notna()].copy()
# The two means in the exported CSV have been rounded independently to 12 significant digits.
np.testing.assert_allclose(v.difference, v.mean_high - v.mean_low, rtol=2e-9, atol=2e-9)
check(v.df, v.n_high + v.n_low - 2)
assert min(v.n_low) >= 3 and min(v.n_high) >= 3
check(v.p, stats.t.sf(abs(v.t), v.df) * 2)
for p, q in [("p", "q"), ("p_r", "q_r")]:
    z = t[t[p].notna()]
    check(multipletests(z[p].values, method="fdr_bh")[1], z[q + "_all"].values)
    for fam, block in z.groupby("family"):
        check(multipletests(block[p].values, method="fdr_bh")[1], block[q].values)
plots = data("plots")
for name, b in plots.groupby("panel"):
    row = t[t.panel == name].iloc[0]
    y = b.measurement
    g = b.exposure_value > row.split
    check(stats.ttest_ind(y[g], y[~g]).pvalue, row.p)
    if np.isfinite(row.r):
        corr = stats.pearsonr(b.exposure_value, y)
        check(corr.statistic, row.r)
        check(corr.pvalue, row.p_r)
local = data("local_regions")
a = local.query("sample=='LocalStudy6f449086d666035d' and coverage_pass and reads>=2").groupby("arm").modified_pct
assert a.size().tolist() == [112, 41]
check(a.mean().round(1).values, [4.9, 88.1])
assert not local.query("sample=='LocalStudy6f449086d666035d' and feature.str.endswith('DPP6')", engine="python").calls.sum()
r = data("transfer").query("group!='Control'")
s = r.signed.to_numpy()


def diff(ix):
    chosen = np.zeros(9, dtype=bool)
    chosen[list(ix)] = True
    return abs(s[chosen].mean() - s[~chosen].mean())


value = diff(np.flatnonzero(r.group == "AML"))
assert sum(diff(ix) >= value - 1e-6 for ix in itertools.combinations(range(9), 3)) == 9
w = root / "dossiers/OncoTracer_Supplementary_Tables.xlsx"
# Adjustments are checked on all eligible tests. The reader files contain the panel results only.
h = pd.read_csv(sub/"Supp_Table3.csv",low_memory=False).query("section == 'histology_tests'")
m = pd.read_csv(sub/"Supp_Table5.csv",low_memory=False)
for frame, keys in [(h, ["exposure","feature"]), (m[m.section=="regional_tests"],["family","exposure","feature"])]:
    source=t if "family" in keys else t[t.family=="H&E"]
    matched=frame.merge(source,on=keys,validate="1:1",suffixes=("","_full"))
    assert len(matched)==len(frame)
    for key in (["r","q_r","p_r"] if frame is h else ["r","q_r","p_r","p","q"]):
        check(matched[key],matched[key+"_full"])
assert len(h)==78 and len(m[m.section=="clinical_points"])==200
sys.path.insert(0,str(root/"run_settings/paper_figures"))
from table_workbook import check_workbook
check_workbook(w)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


report = dict(
    workbook=sha(w),
    graphical_abstract=sha(root / "Graphical_Abstract/OncoTracer_graphical_abstract.pdf"),
    association_source=sha(dest / "tests.csv.gz"),
    figure_tables={n:sha(sub/f"Supp_Table{n}.csv") for n in (3,5)},
    group_tests=int(t.p.count()),
    continuous_tests=int(t.p_r.count()),
    LocalStudy7993696049128366_2_coverage=a.size().to_dict(),
    plot_checks=plots.panel.nunique(),
    exact_assignments=84,
    exact_extreme=9,
)
(root / "run_settings/paper_code_review/clinical_check.json").write_text(
    json.dumps(report, indent=2) + "\n"
)
print("Verified clinical table, independent adjustments, plots, transfer, case-level values and workbook.")
