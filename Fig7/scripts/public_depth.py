"""Measure autosomal depth in the exact public BAM batches plotted in Figure 7.

MinKNOW reports aligned bases for the primary alignment of each read. Summing
these values avoids counting insertions, deletions or supplementary hits twice.
Only files in the verified four-run manifest contribute to these estimates.
"""
from collections import Counter
from pathlib import Path
import csv
import pysam

BASE = Path(__file__).resolve().parents[1]
RAW = BASE / "raw_data"
AUTOSOMES = {f"chr{n}".encode() for n in range(1, 23)}


def summarize(destination=None):
    complete = BASE / "updates/complete" if destination is None else destination
    with (complete / "provenance/assigned_bams.tsv").open() as source:
        records = list(csv.DictReader(source, delimiter="\t"))
    assert len(records) == 272
    totals = Counter()
    high_quality = Counter()
    read_counts = Counter()
    lookups = {}
    for r in records:
        path = RAW / r["path"]
        # Read the start of each BAM sequentially. No index is needed.
        with path.open("rb") as handle, pysam.AlignmentFile(handle, "rb") as bam:
            size = sum(bam.get_reference_length(k.decode()) for k in AUTOSOMES)
            assert size == 2875001522 and "5mCG_5hmCG" in bam.header.to_dict()["RG"][0]["DS"]
            first = next(read for read in bam if read.has_tag("MM") and read.has_tag("ML"))
            assert {"m", "h"} <= {key[2] for key in first.modified_bases}
        lookups[path.name.encode()] = (r["specimen"], int(r["run"]), int(r["barcode"]), int(r["batch"]))
    assert len(lookups) == len(records)
    summaries = sorted((RAW / "ONT_2026.11").glob("Barcoded_4plex_REP*/*/sequencing_summary*.txt"))
    assert len(summaries) == 4
    for p in summaries:
        print("Processing", p.name, flush=True)
        with p.open("rb") as stream:
            fields = stream.readline().decode().split()
            idx = [fields.index(k) for k in ("filename_bam", "alignment_genome", "alignment_num_aligned", "alignment_mapping_quality")]
            name, chrom, length, mapq = idx
            for line in stream:
                row = line.split(b"\t", max(idx) + 1)
                key = lookups.get(row[name])
                if key is None or row[chrom] not in AUTOSOMES:
                    continue
                bases = int(row[length])
                read_counts[key] += 1
                totals[key] += bases
                if int(row[mapq]) >= 20:
                    high_quality[key] += bases
    assert set(totals) == set(lookups.values())
    outputs = [(BASE, False), (complete, True)] if destination is None else [(complete, True)]
    for folder, full in outputs:
        with (folder / "source_data/public_autosomal_depth.tsv").open("w") as out:
            writer = csv.writer(out, delimiter="\t", lineterminator="\n")
            writer.writerow(["specimen", "run", "barcode", "batches", "autosomal_reads", "aligned_bases", "depth_x", "depth_mapq20_x"])
            for s, r, b in sorted({k[:3] for k in totals}):
                if r != 1 and not full:
                    continue
                keys = [k for k in totals if k[:3] == (s, r, b) and (full or k[3] == 0)]
                assert len(keys) == (17 if full else 1)
                n, aligned, kept = (sum(data[k] for k in keys) for data in [read_counts, totals, high_quality])
                writer.writerow([s, r, b, len(keys), n, aligned, round(aligned / size, 6), round(kept / size, 6)])


if __name__ == "__main__":
    summarize()
