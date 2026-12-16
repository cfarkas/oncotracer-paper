"""Match by accession and study ID. A material decision is independent of diagnosis."""

from shared import HERE, RAW, save, pd
from openpyxl import load_workbook


def blood():
    table = load_workbook(RAW / "GSE280090/tables.xlsx", read_only=True, data_only=True)["Table S11"]
    clinical = pd.DataFrame(
        [(r[0], r[7], r[8], r[3]) for r in list(table.values)[3:] if r[0]],
        columns=["id", "material", "lineage", "timepoint"],
    )
    files = pd.read_table(HERE / "registry/GSE280090.files")
    files = files[files.Name.str.endswith("_all_cpgs.txt.gz")]
    key = files.Name.str.extract(r"^(?P<sample>GSM\d+)_(?P<id>(?:RTC|AL)_\d+)_all_cpgs")
    meta = key.merge(clinical, on="id", validate="one_to_one")
    meta["study"] = "GSE280090"
    meta["blood_or_marrow"] = meta.material.isin(["BM", "PB"])
    meta["binary_transfer"] = meta.blood_or_marrow & meta.lineage.isin(["B-ALL", "AML"])
    assert (len(meta), meta.blood_or_marrow.sum(), meta.binary_transfer.sum()) == (39, 38, 36)
    assert meta["sample"].is_unique
    return meta.sort_values("id").reset_index(drop=True)


if __name__ == "__main__":
    print(save(blood(), "cohort").groupby(["lineage", "material"]).size())
