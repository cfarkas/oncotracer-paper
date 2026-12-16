"""Pool the assigned ONT WGS batches by biological specimen, never by barcode alone."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv
import json
import re
import subprocess
import tempfile

import numpy as np
import pandas as pd
import pysam

from acquire import MANIFEST, RAW, ARCHIVE, receipt, valid_receipt
from haplotypes import ROOT, WORK, GRID, OUT, CALL, chromosome_patterns
from tf_common import FASTA

EXTRACT = ROOT / "Fig5/work/regulatory/tf_positions"
DEST = WORK / "public_extension"
STAGES = {"early": 1, "complete": 17}


def plan(stage):
    # A different barcode identifies the same specimen on each sequencing run.
    sample_sheet = RAW / ARCHIVE / "Barcoded_WGS_barcodes.csv"
    manifest = list(csv.DictReader(MANIFEST.open(), delimiter="\t"))
    mapping = {}
    for row in csv.DictReader(sample_sheet.open(encoding="utf-8-sig")):
        for run in range(1, 5):
            mapping[run, int(row[f"MultiOmic_4plex_REP{run}"])] = row["sample"]
    assert len(mapping) == 16 and set(mapping.values()) == {"VQL", "6RC", "FLU", "CAF"}
    rows = []
    for entry in manifest:
        path = entry["path"]
        if entry["study"] != ARCHIVE:
            continue
        match = re.search(r"_REP(\d+)/[^/]+/bam_pass/barcode(\d+)/[^/]+_(\d+)\.bam$", path)
        if not match:
            continue
        run, bc, batch = map(int, match.groups())
        if (run, bc) not in mapping or batch >= STAGES[stage]:
            continue
        ready = False
        try:
            rec = json.loads(receipt(entry).read_text())
            ready = valid_receipt(entry, RAW / path, rec)
        except (FileNotFoundError, json.JSONDecodeError):
            pass
        rows.append(
            dict(
                specimen=mapping[run, bc],
                run=run,
                barcode=bc,
                batch=batch,
                path=path,
                bytes=int(entry["bytes"]),
                sha256=rec["sha256"] if ready else "",
                ready=ready,
            )
        )
    t = pd.DataFrame(rows).sort_values(["specimen", "run", "batch"])
    assert not t.duplicated(["specimen", "run", "batch"]).any()
    assert len(t) == 16 * STAGES[stage] and t.batch.nunique() == STAGES[stage]
    return t


def pool(args):
    stage, key, group = args
    target = DEST / stage
    target.mkdir(exist_ok=True, parents=True)
    cores = pd.read_table(OUT / "annotated_blocks.tsv").set_index("block")
    counts = np.zeros(len(cores), dtype=int)
    # A uniform random priority for each complete molecule allows streaming over
    # unequal batches without favoring sparse batches or counting runs as donors.
    missing = np.iinfo(np.uint64).max
    # Random priorities make incremental selection identical to a single pass.
    # Save the priorities as well as the winning patterns for the next update.
    checkpoint = target / f"{key}.npz"
    hashes = dict(zip(group.path, group.sha256))
    if checkpoint.exists():
        with np.load(checkpoint, allow_pickle=False) as saved:
            done = json.loads(saved["hashes"].item())
            if not done.items() <= hashes.items():
                raise ValueError(f"An input changed or disappeared for {key}")
            np.testing.assert_array_equal(saved["cores"], cores["index"].to_numpy())
            winners, counts = saved["winners"], saved["counts"]
            observations = json.loads(saved["records"].item())
            assert len(winners) == len(GRID) and len(observations) == len(done)
            group = group[~group.path.isin(done)]
    else:
        winners = np.full(len(GRID), missing, dtype=np.uint64)
        observations = []
    with tempfile.TemporaryDirectory(dir=target) as td:
        loc = Path(td)
        for r in group.itertuples():
            path = RAW / r.path
            with pysam.AlignmentFile(str(path), require_index=False) as source:
                assert source.get_reference_length("chr1") == 248956422
                hdr = source.header.to_dict()
                assert hdr["HD"].get("SO") == "coordinate"
                assert "5mCG_5hmCG" in hdr["RG"][0]["DS"]
            # Reuse Figure 5's exact GRCh38 dyad and alignment checks.
            tmp = loc / "calls.bin"
            z = subprocess.run(
                [EXTRACT, path, FASTA, tmp], check=True, capture_output=True, text=True
            )
            n = int(re.search(r"(\d+) primary autosomal", z.stderr).group(1))
            calls = np.memmap(tmp, mode="r", dtype=CALL)
            assert len(calls) > 0 and calls["read"].max() < n
            rng = np.random.default_rng([3271, r.run, r.barcode, r.batch])
            total = 0
            for starts, code in chromosome_patterns(calls):
                if not len(starts):
                    continue
                total += len(starts)
                score = (rng.integers(0, 1 << 53, len(starts), dtype="uint64") << 11) | code.astype(
                    "uint64"
                )
                np.minimum.at(winners, starts, score)
                # The number of reads supporting a candidate is separate from
                # the number of sequenced specimens covering it.
                match = np.isin(starts, cores["index"].to_numpy())
                if match.any():
                    counts += np.bincount(
                        pd.Index(cores["index"]).get_indexer(starts[match]), minlength=len(cores)
                    )
            assert total > 0
            observations.append(
                dict(
                    run=r.run,
                    barcode=r.barcode,
                    batch=r.batch,
                    primary_reads=n,
                    cpg_calls=len(calls),
                    complete_windows=total,
                )
            )
            del calls
            tmp.unlink()
            print(stage, key, r.run, r.batch, total, flush=True)
        reduced = (winners & 2047).astype("u2")
        reduced[winners == missing] = 0
        assert (reduced <= 1024).all()
        assert np.array_equal(reduced[cores["index"]] > 0, counts > 0)
        np.save(loc / f"{key}.npy", reduced)
        pd.DataFrame({"block": cores.index, "complete_reads": counts, "specimen": key}).to_csv(
            loc / f"{key}.cores.tsv", sep="\t", index=False
        )
        pd.DataFrame(observations).sort_values(["run", "batch"]).to_csv(
            loc / f"{key}.batches.tsv", sep="\t", index=False
        )
        np.savez(
            loc / checkpoint.name,
            winners=winners,
            counts=counts,
            cores=cores["index"].to_numpy(),
            records=json.dumps(observations),
            hashes=json.dumps(hashes),
        )
        for path in loc.iterdir():
            path.replace(target / path.name)


def extract(stage, selection=None):
    d = plan(stage) if selection is None else selection
    if not d.ready.all():
        raise RuntimeError("Assigned BAMs are still arriving")
    base = DEST / stage
    base.mkdir(parents=True, exist_ok=True)
    manifest = base / "verified.tsv"
    prior = set()
    if manifest.is_file():
        old = pd.read_table(manifest)
        if not set(zip(old.path, old.sha256)) <= set(zip(d.path, d.sha256)):
            raise ValueError("A verified public BAM changed or disappeared. Check the archive.")
        prior = set(old.path)
    jobs = [
        (stage, k, g)
        for k, g in d.groupby("specimen")
        if not set(g.path) <= prior
        or not (base / f"{k}.npy").is_file()
        or not (base / f"{k}.batches.tsv").is_file()
        or not (base / f"{k}.cores.tsv").is_file()
    ]
    with ThreadPoolExecutor(4) as executor:
        list(executor.map(pool, jobs))
    with tempfile.NamedTemporaryFile("w", dir=base, delete=False) as f:
        d.to_csv(f, sep="\t", index=False)
    Path(f.name).replace(manifest)


if __name__ == "__main__":
    import sys

    extract(sys.argv[1])
