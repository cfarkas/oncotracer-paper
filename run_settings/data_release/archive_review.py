"""Prepare held, coded review lists. No encryption, transfer, or release is performed."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
import json
import os
from pathlib import Path
import re
import tempfile
import time

from inventory import F1, OUT, require, save, table


def cohort():
    keys = table(OUT / "key.tsv")
    groups = {r["selected_library_id"]: r["specimen_type"].strip().lower()
              for r in table(F1 / "figure_row_metadata.tsv")}
    selected = {}
    for r in table(F1 / "selected_cna_summary.tsv"):
        for lib in r["represented_libraries"].split(";"):
            require(lib not in selected, "Repeated library mapping")
            selected[lib] = r["selected_library_id"]
    require(set(selected.values()) == set(groups) and all(groups.values()), "Check specimen annotations")
    require(set(selected) == {r["library_id"] for r in keys}, "Inventory is stale")
    exclude = {r["library"] for r in keys if groups[selected[r["library_id"]]] == "cfdna"}
    require(len(exclude) == 1, "Review change to the cell-free group")
    review = table(OUT / "library_review.tsv")
    require({(r["library"], r["specimen"]) for r in review}
            == {(r["library"], r["specimen"]) for r in keys}, "Review list is stale")
    require(len(review) == len(keys) == len({x["library"] for x in keys}), "Duplicate library")
    keep = {r["library"]: r for r in review if r["library"] not in exclude}
    require(Counter(x["platform"] for x in keep.values()) == {"Illumina": 36, "ONT": 27},
            "Check current platform membership")
    require(len({r["specimen"] for r in keep.values()}) == 56, "Check specimen grouping")
    scope = [dict(library=r["library"], specimen=r["specimen"], platform=r["platform"],
                  proposed_set="exclude_cell_free" if r["library"] in exclude else "cellular_candidate",
                  release="hold") for r in review]
    save(OUT / "scope_review.tsv", scope)
    return keep, {r["library"]: r for r in review}


def receipts(items):
    checks = {}
    if (OUT / "original_checksums.tsv").exists():
        for row in table(OUT / "original_checksums.tsv"):
            # An active hashing job may still be writing the last line.
            if not re.fullmatch("[0-9a-f]{64}", row.get("sha256") or ""):
                continue
            name = row["name"]
            require(name in items and name not in checks, "Unexpected checksum receipt")
            require(re.fullmatch("[0-9a-f]{32}", row["md5"]), "Check MD5")
            src = items[name]
            require(all(src[k] == row[k] for k in ("bytes", "mtime_ns")), "Receipt is stale")
            require(not src["prior_sha256"] or src["prior_sha256"] == row["sha256"], "Digest mismatch")
            checks[name] = row
    return checks


def drafts(keep, items, checks):
    # Do not submit instrument BAMs as another sequencing run for the same molecules.
    reads, signal = [], []
    acqs = defaultdict(dict)
    for r in items.values():
        lib = r["library"]
        if lib not in keep or r["kind"] not in {"R1", "R2", "fastq_pass", "pod5_pass"}:
            continue
        require(all(r[k] == keep[lib][k] for k in ("platform", "specimen")), "Library link changed")
        batch = acqs[lib].setdefault(r["acquisition"], len(acqs[lib]) + 1)
        check = checks.get(r["name"], {})
        row = {k: r[k] for k in ("library", "specimen", "platform", "name", "kind", "bytes")}
        row.update(acquisition=batch, md5=check.get("md5", ""), sha256=check.get("sha256", ""),
                   release="hold")
        (signal if r["kind"] == "pod5_pass" else reads).append(row)
    require({r["library"] for r in reads} == set(keep), "Missing read files")
    ont = {lib for lib, r in keep.items() if r["platform"] == "ONT"}
    require({r["library"] for r in signal} == ont, "Check signal sources")
    for lib in keep:
        kinds = Counter(r["kind"] for r in reads if r["library"] == lib)
        require(set(kinds) == {"fastq_pass"} if lib in ont else kinds == {"R1": 1, "R2": 1},
                "Unexpected read layout")
    fastq_runs = {(r["library"], r["acquisition"]) for r in reads if r["library"] in ont}
    signal_runs = {(r["library"], r["acquisition"]) for r in signal}
    require(fastq_runs == signal_runs and len(fastq_runs) == 35, "Unmatched raw signal acquisition")
    save(OUT / "ega_candidates.tsv", reads)
    save(OUT / "ega_signal_review.tsv", signal)
    return reads, signal


def state(stem):
    path = OUT / (stem + ".exit")
    if not path.exists() or not path.read_text().strip():
        return "pending"
    return "complete" if path.read_text().strip() == "0" else "failed"


def refresh():
    require(not OUT.is_symlink() and not (OUT.stat().st_mode & 0o077), "Restrict the archive directory")
    keep, all_libraries = cohort()
    sources = table(OUT / "originals.tsv")
    items = {r["name"]: r for r in sources}
    require(len(items) == len(sources), "Duplicate source")
    checks = receipts(items)
    reads, signal = drafts(keep, items, checks)
    verified = {}
    for path in (OUT / "derived").glob("L*/verified.json"):
        row = json.loads(path.read_text())["result"]
        key = row["library"]
        require(key == path.parent.name and key in all_libraries and row["release"] == "hold",
                "Unexpected projection receipt")
        verified[key] = row
    tracks = {x["library"] for x in table(OUT / "track_counts.tsv") if x["release"] == "hold"}
    require(tracks == {k for k in keep if keep[k]["platform"] == "ONT"}, "Check methylation tracks")
    require(all((OUT / "methylation" / (k + ".cpg1kb.tsv.gz")).is_file() for k in tracks), "Missing track")
    ncbi = [dict(library=k, specimen=r["specimen"], platform=r["platform"],
                 depth_100kb="verified" if k in verified else "pending",
                 cpg_1kb="verified" if k in tracks else "not_applicable",
                 raw_sra_eligible="no_reference_projection", destination="curator_review", release="hold")
            for k, r in keep.items()]
    save(OUT / "ncbi_review.tsv", ncbi)
    jobs = {k: state(k) for k in ("hash", "projection", "methylation")}
    matches = sum(x["matches_figure1"] == "yes" for x in verified.values())
    if jobs["hash"] == "complete" and len(checks) != len(items):
        jobs["hash"] = "inconsistent"
    if jobs["projection"] == "complete" and (len(verified) != len(all_libraries) or matches != 57):
        jobs["projection"] = "inconsistent"
    errors = sum(line.startswith("ERROR") for line in (OUT / "projection.log").read_text().splitlines())
    status = dict(updated=datetime.now().astimezone().isoformat(timespec="seconds"), jobs=jobs,
                  inventory_libraries=len(all_libraries), inventory_files=len(items),
                  inventory_bytes=sum(int(x["bytes"]) for x in sources), hashed_files=len(checks),
                  hashed_bytes=sum(int(x["bytes"]) for x in checks.values()),
                  verified_projections=len(verified), projection_errors=errors, matches_figure1=matches,
                  cellular_candidates=len(keep), cellular_specimens=len({r["specimen"] for r in keep.values()}),
                  verified_cellular_projections=len(set(keep) & set(verified)), cpg_tracks=len(tracks),
                  ega_fastq_files=len(reads), ega_fastq_hashed=sum(bool(x["md5"]) for x in reads),
                  signal_files_for_review=len(signal), release="hold")
    with tempfile.NamedTemporaryFile("w", dir=OUT, delete=False) as tmp:
        json.dump(status, tmp, indent=2)
        tmp.write("\n")
    Path(tmp.name).replace(OUT / "status.json")
    print(json.dumps(status), flush=True)
    return jobs, errors


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true", help="Refresh once per minute until the jobs exit")
    args = parser.parse_args()
    while True:
        jobs, errors = refresh()
        if not args.watch or "pending" not in jobs.values():
            break
        time.sleep(60)
    if errors or set(jobs.values()) - {"pending", "complete"}:
        raise SystemExit("Review the incomplete jobs")
