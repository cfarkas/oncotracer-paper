"""Enrichment among nearest genes of B-ALL versus AML windows in GSE280090."""

import re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import hypergeom, false_discovery_control

HOME = Path(__file__).resolve().parents[1]
SOURCE = HOME.parent / "clinical_associations/results"


def enrichment():
    tests = pd.read_csv(
        SOURCE / "tests.csv.gz", usecols=["family", "exposure", "feature", "p", "q", "difference"]
    )
    s = tests[
        (tests.family == "Site external") & (tests.exposure == "B_ALL_vs_AML") & tests.p.notna()
    ].copy()
    s["gene"] = s.feature.str.rsplit("|", n=1).str[-1]
    # Eligible genes were actually tested. Keep genes with no GO term in the universe.
    universe = s.groupby("gene").size()
    groups = universe.groupby(universe)
    strata = {k: set(r.index) for k, r in groups}
    directions = {"Higher": s.difference > 0, "Lower": s.difference < 0}
    selected = {k: set(s[(s.q < 0.05) & mask].gene) for k, mask in directions.items()}
    rows = []
    for line in (HOME / "inputs/GO_Biological_Process_2025.gmt").read_text().splitlines():
        code, _, *members = line.rstrip().split("\t")
        name, accession = re.fullmatch(r"(.+) \((GO:\d+)\)", code).groups()
        members = set(members).intersection(universe.index)
        if not 10 <= len(members) <= 500:
            continue
        for arm, genes in selected.items():
            hits = sorted(members & genes)
            # Exact null. Condition on the number of tested windows per gene to
            # account for unequal opportunities to be selected as a hit.
            pmf = np.ones(1)
            for pool in strata.values():
                size, marked, draw = len(pool), len(members & pool), len(genes & pool)
                if marked and draw:
                    prob = hypergeom.pmf(np.arange(min(marked, draw) + 1), size, marked, draw)
                    pmf = np.convolve(pmf, prob)
            expected = np.arange(len(pmf)) @ pmf
            rows.append(
                dict(
                    arm=arm,
                    go_id=accession,
                    term=name,
                    universe=len(universe),
                    selected=len(genes),
                    annotated=len(members),
                    overlap=len(hits),
                    expected=expected,
                    enrichment=len(hits) / expected if expected else np.nan,
                    p=min(1.0, pmf[len(hits) :].sum()),
                    genes="|".join(hits),
                )
            )
    out = pd.DataFrame(rows)
    assert not out.duplicated(["arm", "go_id"]).any()
    out["q"] = false_discovery_control(out.p)
    out = out.sort_values(["arm", "p", "go_id"])
    out.to_csv(HOME / "results/go.tsv", sep="\t", index=False, float_format="%.11g")
    print("Genes with both directions", len(selected["Higher"] & selected["Lower"]))
    print(out.groupby("arm").q.agg(["count", "min", lambda v: (v < 0.05).sum()]))
    print(out.groupby("arm").head(6).drop(columns="genes").round(5).to_string(index=False))


if __name__ == "__main__":
    enrichment()
