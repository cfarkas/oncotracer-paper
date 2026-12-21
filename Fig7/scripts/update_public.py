"""Publish a separate Figure 7 when the specified ONT WGS data are ready."""

from pathlib import Path
import argparse
from datetime import datetime, timedelta
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
import traceback
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import block_features
import switches
from public_batches import ROOT, OUT, DEST, STAGES, plan, extract

BASE = ROOT / "Fig7"
UPDATES = BASE / "updates"
ORDER = ["VQL", "6RC", "FLU", "CAF"]
INTERVAL = 600


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(folder):
    p = folder / "provenance"
    files = json.loads((p / "files.json").read_text())
    panels = json.loads((p / "subpanels.json").read_text())
    for name, digest in files.items():
        assert sha(folder / name) == digest, name
    assert len(panels["files"]) == 22
    for name, digest in panels["files"].items():
        assert sha(folder / "subpanels" / name) == digest, name


def evaluate(stage, folder):
    inputs = DEST / stage
    out = folder / "source_data"
    shutil.copytree(OUT, out, ignore=shutil.ignore_patterns("public_autosomal_depth.tsv"))
    (folder / "provenance").mkdir()
    shutil.copyfile(inputs / "verified.tsv", folder / "provenance/assigned_bams.tsv")
    shutil.copyfile(BASE / "provenance/environment.txt", folder / "provenance/environment.txt")

    def publish(frame, name):
        frame.to_csv(out / (name + ".tsv"), index=False, sep="\t", float_format="%.10g")

    def read(name, original=False):
        return pd.read_table(
            (OUT if original else out) / (name + ".tsv"), dtype={"haplotype": str, "hydroxy": str}
        )

    batches = pd.concat(
        [pd.read_table(inputs / (s + ".batches.tsv")).assign(specimen=s) for s in ORDER]
    )
    coverage = batches.groupby("specimen").agg(
        runs=("run", "nunique"),
        files=("batch", "size"),
        alignments=("primary_reads", "sum"),
        cpg_calls=("cpg_calls", "sum"),
        observations=("complete_windows", "sum"),
    )
    assigned = pd.read_table(inputs / "verified.tsv")
    keys = ["specimen", "run", "barcode", "batch"]
    assert len(coverage) == 4 and coverage.runs.eq(4).all()
    pd.testing.assert_frame_equal(
        assigned[keys].sort_values(keys, ignore_index=True),
        batches[keys].sort_values(keys, ignore_index=True),
    )
    publish(coverage.reset_index(), "public_coverage")
    publish(batches, "public_batches")
    hits = pd.concat([pd.read_table(inputs / (s + ".cores.tsv")) for s in ORDER])
    candidates = read("annotated_blocks")
    retained = candidates.loc[~candidates.segmental_duplication].set_index("block")
    hits = hits[hits.block.isin(retained.index)].copy()
    hits["nearest_TSS"] = hits.block.map(retained.nearest_TSS)
    publish(hits, "public_cores")
    sens = read("core_sensitivity")
    sens["external_reads"] = sens.block.map(hits.groupby("block").complete_reads.sum())
    sens["external_specimens"] = sens.block.map(hits.complete_reads.gt(0).groupby(hits.block).sum())
    publish(sens.drop(columns="external_barcodes"), "core_sensitivity")
    patterns = read("block_read_patterns")
    patterns = patterns[patterns.study == "This Study"]
    new = []
    for key in ORDER:
        vec = np.load(inputs / (key + ".npy"), mmap_mode="r")
        for r in candidates.itertuples():
            code = int(vec[r.index]) - 1
            new.append(
                dict(
                    study="ONT 2026.11",
                    unit=key,
                    block=r.block,
                    haplotype=f"{code&31:05b}"[::-1] if code >= 0 else "",
                    hydroxy=f"{code>>5:05b}"[::-1] if code >= 0 else "",
                )
            )
    publish(pd.concat([patterns, pd.DataFrame(new)]), "block_read_patterns")
    # Recompute the external component using exactly the Figure 7 window grid and tests.
    block_features.landscape(ORDER, inputs, publish)
    switches.main(ORDER, inputs, publish)
    old = read("switch_tests", True).set_index("factor")
    cur = read("switch_tests").set_index("factor")
    pd.testing.assert_frame_equal(
        old.drop(columns="external_median"), cur.drop(columns="external_median"), check_exact=True
    )
    for name in ["same_read_summary", "pattern_counts", "matched_switches", "factor_haplotypes"]:
        original = read(name, True)
        study = original[original["sample"].isin(read("library_checks")["sample"])].reset_index(
            drop=True
        )
        assert len(study) > 0
        current = read(name)
        pd.testing.assert_frame_equal(
            study,
            current[current["sample"].isin(study["sample"])].reset_index(drop=True),
            check_exact=True,
        )
    comparison = cur[["median", "q", "external_median"]].rename(
        columns={
            "median": "study_difference",
            "q": "study_q",
            "external_median": "expanded_difference",
        }
    )
    comparison.insert(2, "initial_difference", old.external_median)
    publish(comparison.reset_index(), "public_comparison")
    rho = [
        spearmanr(cur["median"], col).statistic
        for col in [old.external_median, cur.external_median]
    ]
    same = [
        int(((cur.q < 0.05) & (cur["median"] * col > 0)).sum())
        for col in [old.external_median, cur.external_median]
    ]
    n = int((cur.q < 0.05).sum())
    prev = read("core_sensitivity", True)
    total = len(batches)
    span = "the first batch of each run" if stage == "early" else "all 17 batches per run"
    if total < 16 * STAGES[stage]:
        span = f"the batches verified so far ({total} of {16 * STAGES[stage]} files across the four specimens)"
    notes = f"""# Figure 7 with the four public WGS runs

The comparison uses {span}. The ONT barcode sheet maps all four runs back to VQL, 6RC, FLU and CAF. A read with a uniformly random priority was retained per specimen and window. Each specimen contributes once, with more complete windows becoming available as reads accumulate.

| Measure | Initial REP1 batch | Four runs |
| --- | ---: | ---: |
| Biological specimens | 4 | 4 |
| Public BAMs | 4 | {total} |
| Covered five-CpG windows across specimens | {read('same_read_summary',True).query("cohort=='External'").covered.sum():,} | {read('same_read_summary').query("cohort=='External'").covered.sum():,} |
| Complete reads at six candidate cores | {prev.external_reads.sum()} | {sens.external_reads.sum()} |
| Candidate cores with public coverage | {(prev.external_reads>0).sum()}/6 | {(sens.external_reads>0).sum()}/6 |
| Spearman correlation across {len(cur)} factors | {rho[0]:.3f} | {rho[1]:.3f} |
| Same direction among {n} locally significant factors | {same[0]}/{n} | {same[1]}/{n} |

Panels G and K contain the new public data. Panel E compares local peripheral blood groups. The underlying study estimates were checked against the original tables. Four specimens remain below the eight-donor requirement for the block screen. This is a depth and reproducibility check. Extra technical runs do not establish clinical validity. No clinical prediction was retrained.

See the [baseline design](../../README.md), [comparison by factor](source_data/public_comparison.tsv) and [core coverage](source_data/public_cores.tsv).
"""
    (folder / "README.md").write_text(notes)
    story = (BASE / "Figure_7_legend.txt").read_text()
    old_text = "four public EPI2ME tumors (run 1, first batch) at 0.16–0.21× aligned autosomal depth"
    assert old_text in story
    depth = ""
    if stage == "complete" and total == 272:
        from public_depth import summarize
        summarize(folder)
        coverage = read("public_autosomal_depth")
        per_run = coverage.depth_x
        pooled = coverage.groupby("specimen").depth_x.sum()
        depth = (f". Aligned autosomal depth was {per_run.min():.2f}–{per_run.max():.2f}× per run "
                 f"and {pooled.min():.2f}–{pooled.max():.2f}× after pooling")
    story = story.replace(
        old_text,
        f"four public EPI2ME tumors. Each public specimen pools {span} across four technical runs{depth}",
    )
    (folder / "Figure_7_legend.txt").write_text(story)
    print(notes, flush=True)


def update(stage, selection):
    """Make a validated snapshot. Only the link to the latest version changes."""
    final = len(selection) == 16 * STAGES[stage]
    target = UPDATES / (stage if final else f"batch-{len(selection):03d}")
    if target.exists():
        manifest = target / "provenance/assigned_bams.tsv"
        if manifest.read_text() != selection.to_csv(sep="\t", index=False):
            raise ValueError(f"Different source files for {target.name}")
        if (UPDATES / "latest").resolve() == target and not final:
            print("No new verified files. Skipping rebuild.", flush=True)
            return
        verify(target)
    else:
        extract(stage, selection)
        with tempfile.TemporaryDirectory(dir=UPDATES) as temp:
            folder = Path(temp) / "figure"
            evaluate(stage, folder)
            subprocess.run(
                ["bash", "Fig7/make_figure7.sh"],
                cwd=ROOT,
                env={**os.environ, "FIG7_OUTPUT": str(folder)},
                check=True,
            )
            verify(folder)
            folder.rename(target)
    if stage == "complete":
        with tempfile.TemporaryDirectory(dir=UPDATES) as temp:
            link = Path(temp) / "latest"
            link.symlink_to(target.name, target_is_directory=True)
            link.replace(UPDATES / "latest")
    print("Verified figure available", target, flush=True)


def check(stage, watch, status):
    d = plan(stage)
    ready = d[d.ready]
    print(
        datetime.now().astimezone().isoformat(timespec="seconds"),
        stage,
        f"{len(ready)}/{len(d)} assigned WGS BAMs verified",
        f"{ready.bytes.sum()/1e9:.2f}/{d.bytes.sum()/1e9:.2f} GB",
        flush=True,
    )
    if status:
        return True
    if len(ready) == len(d):
        update(stage, ready)
        return True
    if not watch:
        raise SystemExit("Waiting for verified BAM files")
    # Wait until every specimen has its first batch from each of the four runs.
    if stage == "complete" and ready.batch.eq(0).sum() == 16:
        update(stage, ready)
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument(
        "--watch",
        action="store_true",
        help="Refresh changed data every ten minutes until the run is complete.",
    )
    parser.add_argument("--status", action="store_true")
    args = parser.parse_args()
    UPDATES.mkdir(exist_ok=True)
    with (DEST.parent / ("update_" + args.stage + ".lock")).open("w") as lock:
        if not args.status:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        deadline = time.monotonic()
        while True:
            try:
                if check(args.stage, args.watch, args.status):
                    return
            except Exception:
                if not args.watch:
                    raise
                traceback.print_exc()
                print("Keeping the last verified figure. Retrying on the next check.", flush=True)
            # One worker, with start times ten minutes apart. Skip missed slots.
            deadline += INTERVAL
            while deadline <= time.monotonic():
                deadline += INTERVAL
            delay = max(0, deadline - time.monotonic())
            when = datetime.now().astimezone() + timedelta(seconds=delay)
            print("Next check", when.isoformat(timespec="seconds"), flush=True)
            time.sleep(delay)


if __name__ == "__main__":
    main()
