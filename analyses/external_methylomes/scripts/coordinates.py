"""Map autosomal, intact GRCh38 CpG dyads to unique forward hg19 chain blocks."""

import gzip
from collections import defaultdict
from shared import PAPER, WORK, np


def alignment(chain=PAPER / "Fig4/inputs/references/hg38ToHg19.over.chain.gz"):
    segments = defaultdict(list)
    with gzip.open(chain, "rt") as stream:
        for line in stream:
            t = line.split()
            if not t:
                continue
            if t[0] == "chain":
                use = t[2] == t[7] and t[4] == t[9] == "+"
                chrom = t[2]
                start, old = int(t[5]), int(t[10])
            elif use:
                length = int(t[0])
                segments[chrom].append((start, start + length, old - start))
                if len(t) == 3:
                    start += length + int(t[1])
                    old += length + int(t[2])
    return segments


def previous_positions(blocks, name, cg):
    """Use only CpGs whose two bases map within a single forward chain segment."""
    starts, ends, delta = np.array(sorted(blocks[name]), dtype="i4").T
    assert (starts[1:] >= ends[:-1]).all()
    i = starts.searchsorted(cg, side="right") - 1
    old = np.where((i >= 0) & (cg + 1 < ends[i]), cg + delta[i], -1)
    uniq, n = np.unique(old, return_counts=True)
    old[np.isin(old, uniq[n > 1])] = -1
    return old


def main():
    from tf_common import FASTA
    import pysam

    blocks = alignment()
    rows = []
    with pysam.FastaFile(FASTA) as fasta:
        for c in range(1, 23):
            name = f"chr{c}"
            seq = np.frombuffer(fasta.fetch(name).upper().encode(), dtype="u1")
            cg = np.flatnonzero((seq[:-1] == 67) & (seq[1:] == 71)).astype("i4")
            old = previous_positions(blocks, name, cg)
            rows.append(np.column_stack([np.full_like(cg, c), cg, old]))
    x = np.concatenate(rows)
    np.save(WORK / "coordinate_grid.npy", x)
    for col, genome in [(1, "grch38"), (2, "hg19")]:
        keep = np.flatnonzero(x[:, col] >= 0).astype("i4")
        ordered = keep[np.lexsort((x[keep, col], x[keep, 0]))]
        np.column_stack([x[ordered, 0], x[ordered, col], ordered]).tofile(
            WORK / (genome + ".idx")
        )
        print(genome, len(keep), len(x), flush=True)


if __name__ == "__main__":
    main()
