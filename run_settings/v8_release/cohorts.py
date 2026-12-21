"""Private manifests for comparison with the paper. Never attach them to a release."""

from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from concurrent.futures import ProcessPoolExecutor

V = Path(__file__).resolve().parent
root = V.parents[1]
raw = root / "Fig7/work/public/work"
out = V / "private"


def convert(s, raw=raw, out=out):
    dest = out / (s + ".parquet")
    if dest.exists():
        return
    tab = np.memmap(raw / (s + ".counts"), mode="r", dtype="<u2").reshape(-1, 3)
    grid = np.load(raw / "coordinate_grid.npy", mmap_mode="r")
    assert len(tab) == len(grid)
    rows = 0
    with pq.ParquetWriter(
        str(dest) + ".partial",
        pa.schema(
            [
                ("chrom", pa.int8()),
                ("start", pa.int32()),
                ("depth", pa.int32()),
                ("m", pa.int32()),
                ("h", pa.int32()),
            ]
        ),
        compression="zstd",
    ) as w:
        for i in range(0, len(tab), 1000000):
            a = tab[i : i + 1000000]
            ind = a[:, 0] > 0
            if not ind.any():
                continue
            pos = grid[i : i + len(a)][ind, :2]
            vals = a[ind].astype("i4")
            assert (vals[:, 0] >= vals[:, 1] + vals[:, 2]).all()
            w.write_table(
                pa.table(
                    [pos[:, 0].astype("i1"), pos[:, 1], *vals.T],
                    names=["chrom", "start", "depth", "m", "h"],
                )
            )
            rows += len(vals)
    Path(str(dest) + ".partial").replace(dest)
    print(s, rows, flush=True)


if __name__ == "__main__":
    out.mkdir(mode=0o700, exist_ok=True)
    keys = ["sample", "participant", "study", "group", "tissue", "domain", "path"]
    s = pd.read_table(root / "Fig5/source_data/clinical.tsv").set_index("sample")
    routes = (
        pd.read_table(root / "Fig4/read_attention/source_data/cohort_assignments.tsv")
        .drop_duplicates("sample")
        .set_index("sample")
    )
    l = pd.read_table(root / "Fig8/composition/results/coverage.tsv").query(
        "study=='This Study'"
    )
    # Figure 8 assigns local units in the order of the blood subset of the clinical table.
    study = []
    for i, (name, x) in enumerate(s[s.domain == "blood"].iterrows()):
        t = l.iloc[i]
        assert t.unit == f"L{i+1:02d}"
        assert (
            t.tissue
            == {
                "Peripheral blood": "PB",
                "Bone marrow": "BM",
                "Peripheral blood / bone marrow": "Mixed",
            }[x.registry_specimen]
        )
        assert (
            t.diagnosis
            == {
                "Acute lymphoblastic leukemia": "ALL",
                "Acute myeloid leukemia": "AML",
                "Non-oncological control": "Control",
            }[x.clinical_group]
        )
        study.append(
            [
                t.unit,
                t.unit,
                "Study",
                t.diagnosis,
                t.tissue,
                "blood",
                routes.loc[name, "analysis_modbam"],
            ]
        )
    brain = []
    for j, (name, x) in enumerate(s[s.domain != "blood"].iterrows()):
        brain.append(
            [
                f"C{j+1:02d}",
                x.donor,
                "Study",
                "CNS",
                "CNS",
                "cns",
                routes.loc[name, "analysis_modbam"],
            ]
        )
    ext = pd.read_table(root / "analyses/external_methylomes/results/cohort.tsv").query(
        "lineage in ('B-ALL','AML')"
    )
    chosen = pd.read_table(
        root / "analyses/external_methylomes/results/external_features.tsv"
    ).query("depth=='full'")["sample"]
    print("public", len(ext), len(chosen), flush=True)
    ext = ext.set_index("sample").loc[chosen]
    public = [
        [
            name,
            name,
            "GSE280090",
            x.lineage.replace("B-", ""),
            x.material,
            "blood",
            name + ".parquet",
        ]
        for name, x in ext.iterrows()
    ]
    assert (len(public), len(brain), len(study)) == (36, 11, 16)
    for name, rows in [
        ("public", public),
        ("study", study),
        ("brain", brain),
        ("all", study + brain + public),
        ("pilot", [study[2], brain[0]]),
        ("joint", study + public),
    ]:
        pd.DataFrame(rows, columns=keys).to_csv(
            out / (name + ".tsv"), sep="\t", index=False
        )
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(convert, ext.index))
