"""Match the complete culture archive to the images used for Figure 8F."""
import csv
import hashlib
import json
import os
from zipfile import ZipFile

import numpy as np

from marrow_channels import channel_table, local_name
from marrow_tiles import RAW, OUT, MASKS, SERIES, source, acquisition, checksum, projection


def digest(path, algorithm="sha256"):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, algorithm).hexdigest()


def check_he():
    original = RAW / "CMA_20261217.zip"
    # Compare the archive with the checksum supplied by the file service.
    assert digest(original, "md5") == "6f091d8b3e3e1ad1f89dce3adf9832a0"
    index = json.loads((RAW / "he_manifest.json").read_text())
    files = {r["file"]: r["sha256"] for r in index}
    with ZipFile(original) as archive:
        assert len(files) == len(index) == len(archive.namelist()) == 49
        assert set(files) == set(archive.namelist())
        for name, signature in files.items():
            assert digest(RAW / "HE_100x" / name) == signature
            assert hashlib.sha256(archive.read(name)).hexdigest() == signature
    return len(files)


def check_archive():
    index = json.loads((RAW / "leica_manifest.json").read_text())
    assert len(index) == len({entry["name"] for entry in index}) == 10
    assert (RAW/"channel_assignments.tsv").read_text() == channel_table()
    assert all(local_name(r["acquisition_name"]) == r["name"] for r in index)
    names = {r["name"] for r in index}
    lif = {f for f in names if f.endswith(".lif")}
    assert len(lif) == 5 and {f+"ext" for f in lif} == names - lif
    for item in index:
        path = RAW / item["name"]
        assert path.parent == RAW and path.stat().st_size == item["bytes"]
        assert digest(path) == item["sha256"], path.name
    return sum(r["bytes"] for r in index)


def check_measurements():
    with (OUT / "marrow_fields.tsv").open() as stream:
        table = list(csv.DictReader(stream, delimiter="\t"))
    fields = {(r["series"], int(r["field"])): r for r in table}
    assert len(table) == len(fields) == 64
    for key in SERIES:
        path = source(key)
        info = acquisition(path)
        for tile in range(1, info["tiles"] + 1):
            record = fields[key, tile]
            assert (record["green"],record["red"]) == SERIES[key][1:]
            assert int(record["planes"]) == info["planes"]
            assert record["block"] == info["block"]
            image = checksum(projection(path, info, tile))
            with np.load(MASKS / f"{key}_{tile:02d}.npz") as mask:
                assert mask["projection"].item() == image == record["projection_sha256"]
                assert mask["weights"].item() == record["weights"]
                assert mask["cellpose"].item() == record["cellpose"]
                assert mask["labels"].max() == int(record["objects"])
    return len(fields)


if __name__ == "__main__":
    os.umask(0o077)
    os.environ.pop("LEICA_NATIVE_ONLY", None)
    archive = RAW / "leica_manifest.json"
    result = dict(he_images=check_he(), leica_bytes=check_archive(),
                  matched_projections=check_measurements(), leica_manifest_sha256=digest(archive),
                  he_manifest_sha256=digest(RAW / "he_manifest.json"),
                  channel_assignments_sha256=digest(RAW / "channel_assignments.tsv"),
                  signals_sha256=digest(OUT / "marrow_signals.tsv"))
    (RAW / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    print("Verified", result["he_images"], "H&E fields,", result["leica_bytes"],
          "Leica bytes and", result["matched_projections"], "native projections.")
