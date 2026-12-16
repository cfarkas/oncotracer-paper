"""Link literature markers to measured probes without assuming expression or mutation."""

import sys
import numpy as np
import pandas as pd
from case_models import ROOT, GENES, Model, save

# Selected observations in the cited studies, not exhaustive signatures.
# AML links include co-occurring alterations in HOX-group cases. No variants
# are inferred from the presence of a methylation probe at that locus.
STUDIES = [
    (
        "MARLIN",
        "Dickson",
        2013,
        "10.3324/haematol.2012.079012",
        "HOXA and TALE expression",
        "HOXA6 HOXA9 PBX3 MEIS1",
    ),
    (
        "MARLIN",
        "Umeda",
        2024,
        "10.1038/s41588-023-01640-3",
        "Pediatric AML HOX groups",
        "HOXA9 HOXB5 WT1 FLT3 NPM1 NUP98",
    ),
    (
        "MARLIN",
        "Steinicke",
        2025,
        "10.1038/s41588-025-02321-z",
        "Alterations reported in HOX Group 4 cases",
        "WT1 FLT3 NPM1 NUP98",
    ),
    (
        "Sturgeon",
        "Barton",
        2010,
        "10.1111/j.1750-3639.2009.00333.x",
        "Pediatric myxopapillary expression",
        "HOXB13 NEFL PRAC1 ARL15 HOXC10",
    ),
    (
        "Sturgeon",
        "Ahmad",
        2021,
        "10.1093/noajnl/vdab043",
        "Spinal tumor expression",
        "HOXA13 HOXB13 NEFL HNF1B KMO",
    ),
    (
        "Sturgeon",
        "Vriend",
        2022,
        "10.3390/ijms232012330",
        "Myxopapillary expression",
        "HOXB13 HOXA13 HNF1B PRAC1 HOXC13 HOXB9",
    ),
]


def main():
    edges = pd.DataFrame(
        [
            dict(
                model=model,
                first_author=author,
                year=year,
                source="https://doi.org/" + doi,
                evidence=ev,
                gene=gene,
            )
            for model, author, year, doi, ev, genes in STUDIES
            for gene in genes.split()
        ]
    )
    results = []
    for model, group in edges.groupby("model"):
        classifier = Model(model)
        calls = classifier.sites
        spans = GENES.set_index("gene").loc[sorted(group.gene.unique())].reset_index()
        assert spans.gene.is_unique
        # All RefSeq coding isoforms, extended 2 kb upstream on the transcribed strand.
        spans["start"] -= 2000 * (spans.strand == "+").astype(int)
        spans["end"] += 2000 * (spans.strand == "-").astype(int)
        idx = [
            calls.index[(calls.chrom == r.chrom) & calls.pos.between(r.start, r.end - 1)]
            for r in spans.itertuples()
        ]
        effect = classifier.mask(idx)
        effect["score_change"] = effect.full - effect.masked
        effect.loc[effect.probes == 0, ["masked", "score_change", "delta", "log_odds_drop"]] = float("nan")
        effect["modified_probes"] = [(calls.loc[i, "value"] > 0).sum() for i in idx]
        results.append(pd.concat([spans, effect], axis=1))
    data = pd.concat(results, ignore_index=True)
    # A gene can have real nanopore calls outside the fixed feature panel.
    sys.path.insert(0, str(ROOT / "Fig5/scripts"))
    from tf_common import positions, states

    for sid, part in data.groupby("sample"):
        calls = positions(sid)
        for row in part.itertuples():
            lo, hi = np.searchsorted(calls["chr"], [row.chrom, row.chrom + 1])
            c = calls[lo:hi]
            c = c[(c["pos"] >= row.start) & (c["pos"] < row.end - 1)]
            state = states(c)
            data.loc[row.Index, ["reads", "sites", "confident_calls", "m5", "hm5"]] = [
                len(np.unique(c["read"][state > 0])),
                len(np.unique(c["pos"][state > 0])),
                sum(state > 0),
                sum(state == 2),
                sum(state == 3),
            ]
    edges = edges.merge(data[["sample", "model", "gene"]], on=["model", "gene"], validate="m:1")
    save(edges, "marker_studies")
    save(data, "marker_effects")
    print(data[["sample", "gene", "probes", "modified_probes", "score_change"]].to_string(index=False))


if __name__ == "__main__":
    main()
