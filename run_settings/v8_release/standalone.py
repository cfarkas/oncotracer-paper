"""Check per-study fits and tests using the released executable format and cached counts."""

from pathlib import Path
import os, subprocess, shutil
import pandas as pd
import numpy as np

v = Path(__file__).resolve().parent
# Use the same program and model as the joint analysis.
cli = os.environ.get("ONCOTRACER_BIN", "oncotracer")
model = os.environ.get("ONCOTRACER_MODEL", str(v / "bundle/oncotracer-cohort-v1.npz"))
pair = v / "private/wheel/results"
m = pd.read_table(v / "private/all.tsv", dtype=str, keep_default_na=False)
m["path"] = m["path"].map(lambda f: str((v / "private" / f).resolve()))
qc = pd.read_table(pair / "qc.tsv")
for k in ["Study", "GSE280090"]:
    d = v / ("private/single-" + k)
    (d / "counts").mkdir(parents=True, exist_ok=True)
    m.loc[m.study == k].to_csv(d / "input.tsv", sep="\t", index=False)
    for digest in qc[qc.study == k].input_sha256.unique():
        for path in (pair.parent / "counts").glob("*" + digest + ".*"):
            if not (d / "counts" / path.name).exists():
                shutil.copyfile(path, d / "counts" / path.name)
    extra = ["--cell-contrast", "ALL", "Control"] if k == "Study" else []
    subprocess.run(
        [
            cli,
            "cohort",
            "--samples",
            d / "input.tsv",
            "--outdir",
            d,
            "--contrast",
            "ALL",
            "AML",
            "--discovery",
            k,
            "--jobs",
            "4",
            "--model",
            model,
            *extra,
        ],
        cwd=v,
        check=True,
    )
    one = d / "results"
    for tab, idx, cols in [
        (
            "fractions",
            ["sample", "panel", "state"],
            ["fraction", "nnls", "encoder", "bayesian"],
        ),
        (
            "factor_profiles",
            ["sample", "factor"],
            ["site_bins", "flank_bins", "observed", "expected", "residual"],
        ),
        ("factor_tests", ["study", "contrast", "factor"], ["estimate", "p"]),
    ]:
        a = pd.read_table(one / (tab + ".tsv")).set_index(idx)
        b = pd.read_table(pair / (tab + ".tsv")).set_index(idx)
        compare = b.index.intersection(a.index)
        assert len(compare) == len(a) or tab == "factor_tests" and len(compare) == 294
        np.testing.assert_allclose(
            a.loc[compare, cols], b.loc[compare, cols], atol=1e-11
        )
        print(
            "Separate study",
            tab,
            len(compare),
            "matched. Output rows",
            len(a),
            flush=True,
        )
