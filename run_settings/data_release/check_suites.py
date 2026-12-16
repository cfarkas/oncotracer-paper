"""Execute study test suites in separate processes because some figure modules share names."""
import os
import csv
import sys
import subprocess
from pathlib import Path
from xml.etree import ElementTree as ET


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "metadata/archive_preparation/tests"
SUITES = [
    "Fig1/scripts/tests", "Fig2/tests", "Fig4/tests", "Fig4/benchmark/tests",
    "Fig4/blood_menet/malignant_20261122/tests", "Supp1/tests",
    "Supp1/scripts/tests", "Supp2/tests", "Supp3/tests",
]


def main():
    os.umask(0o077)
    OUT.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
           "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MPLBACKEND": "Agg"}
    rows = []
    for path in sys.argv[1:] or SUITES:
        name = path.replace("/", "_")
        target = OUT / (name + ".xml")
        target.unlink(missing_ok=True)
        with (OUT / (name + ".log")).open("w") as log:
            step = subprocess.run([ROOT / "Fig4/env/bin/python", "-m", "pytest", "-p", "no:cacheprovider",
                                   "-q", "--tb=short", "--junitxml=" + str(target), path],
                                  stdout=log, stderr=subprocess.STDOUT, cwd=ROOT, env=env)
        row = dict(suite=path, exit=step.returncode)
        suites = ET.parse(target).getroot().findall("testsuite") if target.exists() else []
        for key in ("tests","failures","errors","skipped"):
            row[key] = sum(int(x.attrib[key]) for x in suites)
        print(row, flush=True)
        rows.append(row)
    if len(rows) == len(SUITES):
        with (OUT / "summary.tsv").open("w") as f:
            writer = csv.DictWriter(f, list(rows[0]), delimiter="\t")
            writer.writeheader()
            writer.writerows(rows)
    if any(row["exit"] or not row["tests"] for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
