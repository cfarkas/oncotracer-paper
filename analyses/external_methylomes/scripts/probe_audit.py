"""Describe the probe-limited CNS files without treating rows as individual reads or donors."""

import tarfile, gzip
from shared import RAW, pd, save


def audit():
    rows = []
    with tarfile.open(RAW / "GSE209865/GSE209865_RAW.tar") as archive:
        for item in archive:
            if not item.name.endswith(".bed.gz"):
                continue
            with gzip.open(archive.extractfile(item)) as f:
                a = pd.read_csv(f, sep=r"\s+")
            rows.append(
                dict(
                    study="GSE209865",
                    sample=item.name.split("_")[0],
                    file=item.name,
                    records=len(a),
                    unique_probes=a.probe_id.nunique(),
                    classes=a.methylation_call.nunique(),
                    read_id="read_id" in a,
                )
            )
    frame = save(pd.DataFrame(rows), "probe_audit")
    print(frame.agg({"records": "sum", "unique_probes": "median", "sample": "nunique", "read_id": "sum"}))


if __name__ == "__main__":
    audit()
