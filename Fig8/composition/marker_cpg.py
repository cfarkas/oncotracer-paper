"""Read every CpG in the EB50 marker regions of the 16 local blood and marrow samples.

The atlas distinguishes cell states at 1 kb resolution. Labels describe the
reference windows, never the origin of the reads measured inside them.
"""

from pathlib import Path
import sys
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / "results"
SITE_FILE = OUT / "marker_sites.tsv.gz"


def panel():
    from prepare import INDEX, OBS, keys
    from tf_common import FASTA
    import pysam

    model = np.load(OBS / "panel.npz")
    regions = pd.read_table(INDEX).iloc[model["ix"]].copy()
    design = pd.read_table(OUT / "design.tsv").iloc[0]
    assert len(regions) == design.encoder == design.bayesian == design.marker_union
    regions["chrom"] = regions.chrom.str[3:].astype(int)
    # Compare each reference with the equally weighted mean of all other states.
    ref = model["A"].astype(float)
    names = model["classes"]
    assert np.isfinite(ref).all() and set(names) == set(
        pd.read_table(OUT / "states.tsv").state
    )
    diff = (ref - ref.mean(axis=1, keepdims=True)) * len(names) / (len(names) - 1)
    top = np.abs(diff) == np.abs(diff).max(axis=1, keepdims=True)
    # Keep ties in both sets, but store and count each genomic position just once.
    regions["state"] = ["|".join(names[row]) for row in top]
    lead = np.argmax(top, axis=1)
    regions["contrast_pp"] = 100 * diff[np.arange(len(lead)), lead]
    regions["reference_pct"] = 100 * ref[np.arange(len(lead)), lead]
    np.testing.assert_allclose(
        diff[top], np.repeat(diff[np.arange(len(lead)), lead], top.sum(axis=1))
    )
    regions["region"] = keys(regions.chrom.to_numpy(), regions.start.to_numpy())
    regions = regions.sort_values("region").reset_index(drop=True)
    assert regions.region.is_unique and (regions.end - regions.start).eq(1000).all()
    pos = []
    with pysam.FastaFile(str(FASTA)) as fa:
        for row in regions.itertuples():
            dna = fa.fetch(f"chr{row.chrom}", row.start, row.end).upper()
            assert len(dna) == 1000
            # A dyad crossing a window boundary is excluded by the BAM reader.
            pos.extend(
                row.region * 1000 + i for i in range(999) if dna[i : i + 2] == "CG"
            )
    coord = np.array(pos, dtype=np.int64)
    assert (np.diff(coord) > 0).all()
    regions["sites"] = (
        pd.Series(coord // 1000)
        .value_counts()
        .reindex(regions.region, fill_value=0)
        .values
    )
    return (
        regions[
            [
                "region",
                "chrom",
                "start",
                "end",
                "state",
                "reference_pct",
                "contrast_pp",
                "sites",
            ]
        ],
        coord,
    )


def observed(sample, coord):
    from prepare import keys, positions, N

    raw = positions(sample)
    active = np.zeros(N, bool)
    active[coord // 1000] = True
    counts = np.zeros((2, len(coord)), dtype=np.int64)
    for offset in range(0, len(raw), 1_500_000):
        block = raw[offset : offset + 1_500_000]
        region = keys(block["chr"], block["pos"])
        take = active[region] & (block["pos"] % 1000 != 999)
        part = block[take]
        site = region[take].astype(np.int64) * 1000 + part["pos"] % 1000
        index = np.searchsorted(coord, site)
        np.testing.assert_array_equal(coord[index], site)
        # EB50 uses the summed ML bytes. The binding-region analysis in B-C
        # instead requires high confidence in one specific modification.
        prob = part["m"].astype(np.int16) + part["h"]
        for dest, keep in zip(counts, [prob >= 204, prob <= 49]):
            np.add.at(dest, index[keep], 1)
    return counts[0], counts.sum(axis=0)


def extract():
    from prepare import libraries, STUDIES, STEP, save

    regions, coord = panel()
    print(
        len(regions), "marker regions,", len(coord), "complete GRCh38 CpGs", flush=True
    )
    people = pd.read_table(OUT / "coverage.tsv").query("study == @STUDIES[0]").copy()
    meta = libraries()[0].query("study == @STUDIES[0]")
    assert list(people.unit) == [f"L{i+1:02d}" for i in range(16)]
    np.testing.assert_array_equal(
        people[["diagnosis", "tissue"]].values, meta[["diagnosis", "tissue"]].values
    )
    sites = pd.DataFrame(
        dict(
            chrom=coord // (1000 * STEP),
            start=coord % (1000 * STEP),
            region=coord // 1000,
        )
    )
    for sample, unit in zip(meta.index, people.unit):
        m, n = observed(sample, coord)
        sites[unit + "_mod"], sites[unit + "_depth"] = m, n
        print(
            unit,
            "regions, sites, calls",
            len(np.unique(coord[n > 0] // 1000)),
            (n > 0).sum(),
            n.sum(),
            flush=True,
        )
    save("marker_regions", regions)
    sites.to_csv(
        SITE_FILE, sep="\t", index=False, compression={"method": "gzip", "mtime": 0}
    )


# The figure has space for 12 rows per marker set. Keep the actual sites
# available for inspection, including positions missed in every sample.
BANDS = 12


def inputs():
    regions = pd.read_table(OUT / "marker_regions.tsv").set_index("region")
    sites = pd.read_table(SITE_FILE)
    units = [x.removesuffix("_depth") for x in sites if x.endswith("_depth")]
    n = sites[[u + "_depth" for u in units]].to_numpy()
    m = sites[[u + "_mod" for u in units]].to_numpy()
    assert np.all((0 <= m) & (m <= n))
    return regions, sites[["chrom", "start", "region"]], units, m, n


def sets(regions, sites):
    """Within each set order the reference contrasts, without using clinical measurements."""
    order = regions.sort_values(["contrast_pp", "chrom", "start"]).index
    rank = order.get_indexer(sites.region)
    assert rank.min() >= 0
    labels = regions.state.str.split("|", regex=False).explode()
    for state, group in labels.groupby(labels):
        take = np.flatnonzero(sites.region.isin(group.index))
        yield state, take[np.argsort(rank[take], kind="stable")]


def summaries():
    sys.path.insert(0, str(OUT.parents[1] / "scripts"))
    from results import contrast_data

    regions, sites, units, m, n = inputs()
    percent = np.divide(100.0 * m, n, out=np.full(n.shape, np.nan), where=n > 0)
    people = (
        contrast_data()[2].query("study=='This Study' and row==1").sort_values("column")
    )
    assert len(people) == len(units) == 16 and set(people.unit) == set(units)
    fraction = pd.read_table(OUT / "state_contributions.tsv")[
        ["unit", "state", "fraction"]
    ].drop_duplicates()
    assert len(fraction) == 17 * 16
    share = fraction.pivot(index="unit", columns="state", values="fraction")
    top = share.rank(axis=1, ascending=False, method="min") <= 3
    result = []
    summary = []
    for state, positions in sets(regions, sites):
        blocks = np.array_split(positions, BANDS)
        for col, person in enumerate(people.itertuples(), 1):
            j = units.index(person.unit)

            def signals(ix):
                values = percent[ix, j]
                k = np.isfinite(values).sum()
                return dict(
                    unit=person.unit,
                    diagnosis=person.diagnosis,
                    column=col,
                    state=state,
                    sites=len(ix),
                    covered=k,
                    modified_pct=np.nanmean(values) if k else np.nan,
                )

            summary.append(
                dict(
                    **signals(positions),
                    eb50_pct=100 * share.loc[person.unit, state],
                    top_three=top.loc[person.unit, state],
                )
            )
            for band, ix in enumerate(blocks, 1):
                result.append(dict(**signals(ix), band=band))
    profiles = []
    for col, person in enumerate(people.itertuples(), 1):
        j = units.index(person.unit)
        use = n[:, j] > 0
        profiles.append(
            dict(
                unit=person.unit,
                diagnosis=person.diagnosis,
                column=col,
                regions=sites.region[use].nunique(),
                sites=len(sites),
                covered=use.sum(),
                calls=n[:, j].sum(),
                modified_calls=m[:, j].sum(),
                modified_pct=np.nanmean(percent[:, j]),
            )
        )
    for name, rows in [
        ("marker_signal", summary),
        ("marker_bands", result),
        ("marker_samples", profiles),
    ]:
        pd.DataFrame(rows).to_csv(
            OUT / (name + ".tsv"), sep="\t", index=False, float_format="%.11g"
        )


if __name__ == "__main__":
    extract()
    summaries()
