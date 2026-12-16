"""Measure an external ALL CpG signature in all full-depth Blood17 alignments."""

from bisect import bisect_left
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pysam
from pyliftover import LiftOver

FIG = Path(__file__).resolve().parents[1]
PAPER = FIG.parent
OUT = FIG / "source_data"
BOOK = FIG / "raw_data/nordlund_2013/gb-2013-14-9-r105-S2.xlsx"
CHAIN = PAPER / "Fig4/inputs/references/hg19ToHg38.over.chain.gz"
FASTA = json.loads((PAPER / "Fig4/cpg_calling/inputs/hg38_lr_hq.json").read_text())["inputs"]["reference"][
    "path"
]
ROUTES = PAPER / "Fig4/read_attention/source_data/cohort_assignments.tsv"
SITES = OUT / "blast_reference.tsv"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reference():
    """Require both bases of a unique CpG to lift together and still be CG."""
    if sha(BOOK) != "503a80f615c0b3f74bc08b9e3169bd10a66d1b25ba131c3f65af440852fccaca":
        raise ValueError("Unexpected file for Nordlund et al. Table S2")
    raw = pd.read_excel(BOOK, sheet_name="Table S2", header=None, skiprows=4, nrows=9406)
    assert raw[2].is_unique and len(raw) == 9406 and raw[2].str.startswith("cg").all()
    lift = LiftOver(str(CHAIN))
    rows = []
    with pysam.FastaFile(FASTA) as genome:
        for row in raw.itertuples(index=False, name=None):
            chrom = "chr" + str(row[0])
            pos = int(row[1]) - 1
            normal = np.mean(row[7:11])
            tumor = np.mean(row[12:22])
            a, b = [lift.convert_coordinate(chrom, x) for x in (pos, pos + 1)]
            record = dict(
                probe=row[2],
                gene=row[3],
                chrom_hg19=chrom,
                pos1_hg19=pos + 1,
                normal_beta=normal,
                ALL_beta=tumor,
                chrom=None,
                start=None,
                status="nonunique",
            )
            if (
                a
                and b
                and len(a) == len(b) == 1
                and a[0][0] == b[0][0]
                and a[0][2] == b[0][2]
                and abs(a[0][1] - b[0][1]) == 1
            ):
                target = a[0][0]
                start = min(a[0][1], b[0][1])
                cg = genome.fetch(target, start, start + 2).upper() == "CG"
                status = (
                    "retained"
                    if cg and target == chrom and target in {"chr" + str(i) for i in range(1, 23)}
                    else "context_or_chromosome"
                )
                record.update(chrom=target, start=start, status=status)
            rows.append(record)
    sites = pd.DataFrame(rows)
    sites.loc[sites.duplicated(["chrom", "start"], keep=False) & sites.start.notna(), "status"] = (
        "nonunique"
    )
    sites["start"] = sites.start.astype("Int64")
    sites.to_csv(SITES, sep="\t", index=False)
    print(sites.status.value_counts().to_dict(), flush=True)
    if sites.status.eq("retained").mean() < 0.90:
        raise ValueError("Check liftOver convention before scoring")


def extract(job):
    """Classify explicit CpG calls, then pair each marker with its nearest non-marker on that read."""
    from collections import Counter, defaultdict

    sample, path = job
    probes = pd.read_table(SITES).query("status=='retained'")
    targets = {c: sorted(g.start.astype(int)) for c, g in probes.groupby("chrom")}
    marker_set = {c: set(sites) for c, sites in targets.items()}
    counts = defaultdict(Counter)
    # Only load the reference context of covered markers and their immediate neighborhoods.
    from functools import lru_cache

    with pysam.AlignmentFile(path, "rb", threads=2) as bam, pysam.FastaFile(FASTA) as genome:

        @lru_cache(maxsize=8192)
        def sequence(chrom, block):
            return genome.fetch(chrom, block * 10000, (block + 1) * 10000 + 1).upper()

        for r in bam:
            if r.flag & 0xF04 or r.mapping_quality < 20 or r.reference_name not in targets:
                continue
            chrom = r.reference_name
            sites = targets[chrom]
            strand = int(r.is_reverse)
            left = bisect_left(sites, r.reference_start - strand)
            if left == len(sites) or sites[left] + strand >= r.reference_end:
                continue
            mods = r.modified_bases
            if mods is None:
                raise ValueError("Invalid modification tag")
            m = dict(mods.get(("C", strand, "m"), []))
            h = dict(mods.get(("C", strand, "h"), []))
            if not m or not h or r.query_qualities is None:
                continue
            positions = r.get_reference_positions(full_length=True)
            bases, qualities = r.query_sequence, r.query_qualities
            observed = {}
            for i in m.keys() & h.keys():
                if positions[i] is None or not 20 <= qualities[i] < 255 or min(m[i], h[i]) < 0:
                    continue
                pos = positions[i] - strand
                if pos < 0 or bases[i] != "CG"[strand]:
                    continue
                block, offset = divmod(pos, 10000)
                if sequence(chrom, block)[offset : offset + 2] != "CG":
                    continue
                # The two ML bytes represent mutually exclusive modified states.
                pm, ph = (m[i] + 0.5) / 256, (h[i] + 0.5) / 256
                state = "m" if pm >= 0.8 else "h" if ph >= 0.8 else "u" if 1 - pm - ph >= 0.8 else None
                if state:
                    observed[pos] = state
            marker = marker_set[chrom]
            background = sorted(observed.keys() - marker)
            for pos in observed.keys() & marker:
                key = chrom, pos
                current = counts[key]
                current[observed[pos]] += 1
                if not background:
                    continue
                b = bisect_left(background, pos)
                near = min(background[max(0, b - 1) : b + 1], key=lambda v: abs(pos - v))
                if abs(pos - near) <= 1000:
                    current["paired_" + observed[pos]] += 1
                    current["neighbor_" + observed[near]] += 1
                    current["distance_bp"] += abs(pos - near)
    print(sample, len(counts), "covered external CpGs", flush=True)
    return [dict(sample=sample, chrom=c, start=x, **counter) for (c, x), counter in sorted(counts.items())]


def main():
    routes = pd.read_csv(ROUTES, sep="\t").query("atlas=='Blood17'")
    jobs = list(routes[["sample", "analysis_modbam"]].itertuples(index=False, name=None))
    assert len(jobs) == 16 and routes["sample"].is_unique
    target = OUT / "cpg_marker_counts.tsv"
    receipt = FIG / "provenance/cpg_extraction.json"
    inputs = dict(
        book=sha(BOOK),
        chain=sha(CHAIN),
        script=sha(Path(__file__)),
        bams={s: [p, Path(p).stat().st_size, Path(p).stat().st_mtime_ns] for s, p in jobs},
    )
    if all(p.is_file() for p in [receipt, SITES, target]):
        if json.loads(receipt.read_text()) == dict(inputs=inputs, sites=sha(SITES), counts=sha(target)):
            return
    reference()
    with ProcessPoolExecutor(max_workers=5) as pool:
        frame = pd.DataFrame([r for group in pool.map(extract, jobs) for r in group])
    assert set(frame["sample"]) == set(routes["sample"])
    fields = [
        "sample",
        "chrom",
        "start",
        "m",
        "h",
        "u",
        "paired_m",
        "paired_h",
        "paired_u",
        "neighbor_m",
        "neighbor_h",
        "neighbor_u",
        "distance_bp",
    ]
    frame = frame[fields].fillna(0)
    frame[fields[3:]] = frame[fields[3:]].astype(int)
    frame.to_csv(target, sep="\t", index=False)
    receipt.write_text(
        json.dumps(dict(inputs=inputs, sites=sha(SITES), counts=sha(target)), indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
