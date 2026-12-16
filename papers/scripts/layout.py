"""Reference rectangles and hashes for the archived original artwork."""

from pathlib import Path
import hashlib
import json
import pymupdf as pdf

HERE = Path(__file__).resolve().parents[1]
PAPER = HERE.parent
OUT = HERE / "edition"
BASE = HERE / "baseline"
PLAN = BASE / "panels.json"
# Keep the original artwork in all formats, including the standalone panels.
ORIGINAL_ART = frozenset({"Fig1", "Fig2", "Fig3", "Fig4"})


def hashfile(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def original_path(rel):
    """The active graphical abstract is independent of the original proof."""
    return BASE / rel if Path(rel).parts[0] == "Graphical_Abstract" else PAPER / rel


def snapshot():
    pages = {}
    for name in [
        *[f"Fig{i}" for i in range(1, 7)],
        *[f"Supp{i}" for i in range(1, 7)],
        "Graphical_Abstract",
    ]:
        d = PAPER / name
        if name == "Graphical_Abstract":
            src = original_path(Path(name) / "OncoTracer_graphical_abstract.pdf")
            panels = []
        else:
            data = json.loads((d / "provenance/subpanels.json").read_text())
            src = d / data["source"]
            panels = data["panels"]
            assert hashfile(src) == data["source_sha256"]
        with pdf.open(src) as doc:
            assert len(doc) == 1
            pages[name] = {
                "reference": str(Path(name) / src.name),
                "data": hashfile(src),
                "size": list(doc[0].rect),
                "legend": hashfile(src.with_name(src.stem + "_legend.txt")),
                "panels": panels,
            }
        for item in panels:
            with pdf.open(d / "subpanels" / (item["stem"] + ".pdf")) as sub:
                item["box"] = list(sub[0].rect)
    hashes = {
        str(f.relative_to(PAPER)): hashfile(f)
        for f in (PAPER / "Supplementary_Tables").glob("Supp_Table*.csv")
    }
    lock = dict(pages=pages, tables=hashes)
    if PLAN.exists():
        assert json.loads(PLAN.read_text()) == lock, "Study files changed since this proof started"
    else:
        PLAN.write_text(json.dumps(lock, indent=2) + "\n")
    print(
        sum(len(row["panels"]) for row in pages.values()),
        "panel positions,",
        len(hashes),
        "tables,",
        len(pages),
        "pages with graphical abstract",
    )
    return pages


if __name__ == "__main__":
    snapshot()
