"""Check the figures, legends, workbook and panel manifests after each build."""

import json
import xml.etree.ElementTree as ET
from zipfile import ZipFile
from PIL import Image
from pathlib import Path
import sys
import hashlib


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(folder, stem, letters):
    proof = folder / "provenance"
    info = json.loads((proof / "subpanels.json").read_text())
    assert digest(folder / info["source"]) == info["source_sha256"]
    assert digest(folder / info["legend"]) == info["legend_sha256"]
    assert "".join(row["panel"] for row in info["panels"]) == letters
    expected = {f"{stem}_{k}.{suffix}" for k in letters for suffix in ("png", "pdf")}
    assert set(info["files"]) == expected
    exported = {
        p.name for p in (folder / "subpanels").glob(stem + "_*.*") if p.suffix in {".pdf", ".png"}
    }
    assert exported == expected, exported ^ expected
    assert ET.parse(folder / (stem + ".svg")).getroot().tag.endswith("svg")
    for name, sha in info["files"].items():
        file = folder / "subpanels" / name
        assert digest(file) == sha
        if name.endswith(".png"):
            with Image.open(file) as panel:
                panel.verify()
    with Image.open(folder / (stem + ".png")) as image:
        assert image.height / image.width <= 1.6 and image.width >= 6000
        shape = image.size
        image.verify()
    with ZipFile(folder / (stem + "_source_data.xlsx")) as book:
        assert book.testzip() is None
    files = [
        *folder.glob(stem + "*"),
        folder / "README.md",
        proof / "subpanels.json",
        proof / "panels.json",
    ]
    FIG = folder
    files.extend(FIG.glob("scripts/*.py"))
    if folder.name == "Fig8":
        files.extend(FIG.glob("malignant/*.py"))
        files.extend(FIG.glob("malignant/results/*.tsv"))
        files.extend(FIG.glob("composition/*.py"))
        files.extend(FIG.glob("composition/results/*.tsv"))
        files.append(FIG / "composition/results/marker_sites.tsv.gz")
        files.extend([FIG / "composition/plan.md", FIG / "subpanels/Figure_8_A.svg"])
        files.extend([FIG / "make_figure8.sh", proof / "panel_tests.tsv"])
    else:
        files.extend([*FIG.glob("scripts/*.cpp"), FIG / "make_supp7.sh"])
        files.extend(
            sorted(
                p
                for p in (FIG / "factor_screen").iterdir()
                if p.suffix in {".py", ".sh", ".tsv", ".md", ".R"}
            )
        )
        files.extend(
            sorted(p for p in (FIG / "literature").iterdir() if p.suffix in {".py", ".md", ".csv"})
        )
        files.extend(sorted(proof.glob("hic_ranges*.json")))
        files.extend(sorted((FIG / "position_results").glob("*.tsv")))
        for name in [
            "analysis_checks",
            "public_sources",
            "gse115896",
            "contact_comparators",
            "blood_sources",
        ]:
            files.append(proof / (name + ".json"))
    manifest = {str(p.relative_to(folder)): digest(p) for p in sorted(files)}
    (proof / "outputs.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{stem} verified at {shape[0]} × {shape[1]} px with {len(letters)} panels in both formats.")


if __name__ == "__main__":
    (name,) = sys.argv[1:]
    folder = Path(__file__).resolve().parents[2] / name
    if name == "Supp7":
        out = folder / "source_data"
        analysis = json.loads((folder / "provenance/analysis_checks.json").read_text())
        assert {p.name for p in out.iterdir() if p.is_file()} == set(analysis["inputs"])
        for path, expected in analysis["inputs"].items():
            assert digest(out / path) == expected, path
    verify(folder, {"Fig8": "Figure_8", "Supp7": "Supplementary_Figure_7"}[name], "ABCDE" if name=="Fig8" else "ABCDEFGH")
