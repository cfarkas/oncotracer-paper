"""Harmonize public bedMethyl records. Keep integer counts and document mapping losses."""

from concurrent.futures import ThreadPoolExecutor
from shared import RAW, WORK, HERE, grid, pd, save
import subprocess


def decode(file):
    sample = file.name.split("_")[0]
    paired = file.parent.name == "GSE280090"
    align = "hg19" if paired else "grch38"
    target = WORK / f"{sample}.counts"
    audit = target.with_suffix(".qc")
    if not (target.exists() and audit.exists()):
        tmp = target.with_suffix(".temp")
        cmd = [WORK / "bed_counts", WORK / (align + ".idx"), file, tmp, str(len(grid())), str(int(paired))]
        values = subprocess.check_output(cmd, text=True)
        tmp.replace(target)
        audit.write_text(values)
    stats = list(map(int, audit.read_text().split()))
    print(sample, align, stats, flush=True)
    return [file.parent.name, sample, file.name, align, *stats]


def main():
    subprocess.run(
        ["g++", "-O3", "-std=c++17", HERE / "scripts/bed_counts.cpp", "-lz", "-o", WORK / "bed_counts"],
        check=True,
    )
    files = sorted((RAW / "GSE280090").glob("*all_cpgs.txt.gz")) + sorted(
        (RAW / "GSE304784").glob("*.bed.gz")
    )
    assert len(files) == 44
    with ThreadPoolExecutor(7) as pool:
        results = list(pool.map(decode, files))
    save(
        pd.DataFrame(
            results,
            columns="study sample file assembly positive_rows paired_rows mapped_sites raw_calls mapped_calls".split(),
        ),
        "mapping",
    )


if __name__ == "__main__":
    main()
