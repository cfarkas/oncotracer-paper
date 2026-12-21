"""Map Leica acquisition names to the study's annotated local files."""

from pathlib import Path

# The investigator corrected the channel assignments for the CD3/Ki-67 scan.
# Keep the original instrument label here so a fresh download gets the same mapping.
INSTRUMENT_NAME = "LocalStudy64646fab6e6efb62_ki67_555_cd3_488"
LOCAL_NAME = "LocalStudy64646fab6e6efb62_ki67_488_cd3_555"

# Each tuple gives the file stem after the sample ID, then green and red.
SERIES = {
    "CD20-ZEB2": ("cd20_488_zeb2_555", "CD20", "ZEB2"),
    "CD3-Ki67": (LOCAL_NAME.removeprefix("LocalStudy64646fab6e6efb62_"), "Ki-67", "CD3"),
    "ZEB1-actin": ("actina_555_zeb1_488", "ZEB1", "Actin"),
    "MYC-ZEB2": ("zeb2_555_myc_488", "MYC", "ZEB2"),
}


def local_name(name):
    return name.replace(INSTRUMENT_NAME, LOCAL_NAME)


def channel_table():
    rows = ["series\tacquisition_file\tlocal_file\tblue\tgreen_488\tred_555\tassignment"]
    for key, (stem, green, red) in SERIES.items():
        local = f"LocalStudy64646fab6e6efb62_{stem}.lif"
        original = local.replace(LOCAL_NAME, INSTRUMENT_NAME)
        basis = "Investigator correction" if original != local else "Acquisition name"
        rows.append("\t".join([key, original, local, "DAPI", green, red, basis]))
    return "\n".join(rows) + "\n"


def save_assignments(folder: Path):
    (folder/"channel_assignments.tsv").write_text(channel_table())
