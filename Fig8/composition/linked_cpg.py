"""Count pairs of adjacent reference CpGs called on the same study molecule."""

import numpy as np
import pandas as pd

from marker_cpg import inputs, sets


def marker_calls(sample, coord, enabled, depth, modified):
    from prepare import keys, positions

    # Retain only confident EB50 marker calls. Read indices are local to one library.
    calls = positions(sample)
    chunks = []
    for start in range(0, len(calls), 1_500_000):
        part = calls[start : start + 1_500_000]
        region = keys(part["chr"], part["pos"])
        inside = enabled[region] & (part["pos"] % 1000 != 999)
        block = part[inside]
        value = block["m"].astype("i2") + block["h"]
        ok = (value >= 204) | (value <= 49)
        loc = region[inside].astype("i8") * 1000 + block["pos"] % 1000
        ix = coord.searchsorted(loc[ok])
        np.testing.assert_array_equal(coord[ix], loc[ok])
        chunks.append(np.column_stack([block["read"][ok], ix, value[ok] >= 204]))
    reads, idx, mark = np.concatenate(chunks).T
    np.testing.assert_array_equal(np.bincount(idx, minlength=len(coord)), depth)
    np.testing.assert_array_equal(
        np.bincount(idx, weights=mark, minlength=len(coord)), modified
    )
    return reads, idx, mark


def pairs(sample, coord, sites, enabled, cells, depth, modified):
    reads, idx, mark = marker_calls(sample, coord, enabled, depth, modified)
    order = np.lexsort((idx, reads))
    reads, idx, mark = reads[order], idx[order], mark[order]
    region = sites.region.to_numpy()[idx]
    same = (reads[1:] == reads[:-1]) & (region[1:] == region[:-1])
    assert not (same & (idx[1:] == idx[:-1])).any()
    adjacent = same & (idx[1:] == idx[:-1] + 1)
    first = idx[:-1][adjacent]
    total = (mark[:-1] + mark[1:])[adjacent]
    # Validate genomic adjacency independently of call order. Overlapping pairs count once each.
    gap = coord[first + 1] - coord[first]
    assert (gap >= 2).all() and (gap < 1000).all()
    for state, positions_in_set in cells:
        take = np.isin(first, positions_in_set)
        x = total[take]
        n = len(x)
        zero, one, both = np.bincount(x, minlength=3)
        yield dict(
            sample=sample,
            state=state,
            pairs=n,
            molecules=len(np.unique(reads[:-1][adjacent][take])),
            neither=zero,
            discordant=one,
            both=both,
            both_pct=100 * both / n if n else np.nan,
            discordant_pct=100 * one / n if n else np.nan,
        )


def main():
    from prepare import N, STEP, save
    from genomic_context import display_samples

    regions, sites, units, modified, depth = inputs()
    coord = sites.chrom.to_numpy("int64") * STEP * 1000 + sites.start.to_numpy()
    assert np.all(np.diff(coord) > 0)
    enabled = np.zeros(N, bool)
    enabled[regions.index] = True
    cells = list(sets(regions, sites))
    records = []
    for person in display_samples().itertuples():
        if person.diagnosis == "Control":
            continue
        i = units.index(person.unit)
        records.extend(
            pairs(
                person.sample, coord, sites, enabled, cells, depth[:, i], modified[:, i]
            )
        )
    df = pd.DataFrame(records)
    assert (
        len(df) == 9 * 17 and (df.pairs == df.neither + df.discordant + df.both).all()
    )
    save("linked_cpg", df)
    print("Same-read pairs per marker set", df.pairs.describe().round(1).to_dict())


if __name__ == "__main__":
    main()
