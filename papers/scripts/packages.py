"""Assemble the three local author packages and verify their combined reading copies."""

import csv
import json
from pathlib import Path
from shutil import copy2, copytree
import sys
from zipfile import ZipFile
from xml.etree import ElementTree

from layout import BASE, OUT, HERE, PAPER, hashfile, pdf

JOURNALS = ("Genome_Biology", "Genome_Research", "Bioinformatics")
DOSSIERS = OUT / "dossiers"
SUPP = DOSSIERS / "OncoTracer_supplementary_figures.pdf"
ABSTRACT = Path("Graphical_Abstract/OncoTracer_graphical_abstract.pdf")
ARCHIVE = BASE / "prior_packages"
STATUS = HERE / "analysis/package_checks.json"


def keep_originals():
    """Keep the first versions outside the active folders when replacing paper files."""
    if (ARCHIVE / "originals.json").is_file():
        return
    rows = {}
    paths = [PAPER / journal for journal in JOURNALS]
    paths.extend(PAPER.glob("OncoTracer_Bioinformatics.*"))
    paths.extend(PAPER / "dossiers" / f"OncoTracer_{name}_review.pdf" for name in JOURNALS)
    paths += [PAPER / "dossiers" / SUPP.name, PAPER / "README.txt"]
    for src in paths:
        if not src.exists():
            continue
        for path in sorted(src.rglob("*")) if src.is_dir() else [src]:
            if not path.is_file():
                continue
            rel = path.relative_to(PAPER)
            dest = ARCHIVE / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                copy2(path, dest)
            assert hashfile(path) == hashfile(dest), path
            rows[str(rel)] = hashfile(dest)
    (ARCHIVE / "originals.json").write_text(json.dumps(rows, indent=2) + "\n")


def prepare():
    """Add the full-length Bioinformatics draft and the standalone graphical abstract."""
    keep_originals()
    bio = OUT / "Bioinformatics"
    bio.mkdir(exist_ok=True)
    for suffix in ("docx", "pdf"):
        source = OUT / f"OncoTracer_Bioinformatics.{suffix}"
        copy2(source, bio / source.name)
    copytree(OUT / "Genome_Research/Figures", bio / "Figures", dirs_exist_ok=True)
    copy2(OUT / "Genome_Research/Supplemental_Tables.zip", bio / "Supplementary_Tables.zip")
    copy2(SUPP, bio / "Supplementary_Figures.pdf")
    for journal in JOURNALS:
        target = OUT / journal
        copytree(OUT / ABSTRACT.parent, target / ABSTRACT.parent, dirs_exist_ok=True)
        if journal == "Bioinformatics":
            note = """Internal review copy, 14 December 2026

Bioinformatics
The editable long-form manuscript and its PDF include six main figures. The separate Figures directory contains the full PDF artwork. Supplementary_Figures.pdf contains six figures with their legends. Supplementary_Tables.zip contains the workbook, twelve CSV files and a guide.

Confirm the article category, length and current journal requirements before submission. The authors still need to supply the histology in Figure 6F and confirm the declarations, ethics, funding, data access and code availability. Review the coded study material and permissions before sharing.
"""
        else:
            note = (ARCHIVE / journal / "Author_review.txt").read_text()
            note = note.replace("13 December 2026", "14 December 2026")
        note = (
            note.strip()
            + """

The Graphical_Abstract directory contains the standalone artwork and its legend. The internal reading copy in dossiers opens with the graphical abstract. Do not submit this checklist.
"""
        )
        (target / "Author_review.txt").write_text(note)
    print("Prepared separate artwork and editable manuscripts for three journals.")


def labels():
    # Check the declared cell types against the classification inputs and ground truth.
    observed = {}
    with (PAPER / "Supp4/source_data/cell_type_detection.tsv").open() as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row["key"] == "blood" and row["method"] == "encoder_BRM_consensus":
                observed[row["cell_type"]] = int(row["positives"])
    with (PAPER / "Fig5/source_data/layer_inputs.tsv").open() as f:
        keys = {col[5:] for col in next(csv.reader(f, delimiter="\t")) if col.startswith("EB50_")}
    ref = json.loads((PAPER / "Supp3/provenance/rendering.json").read_text())["benchmark_example"][
        "states"
    ]
    assert len(observed) == 17 and keys == set(observed) == set(ref)
    assert {k for k, v in observed.items() if v} == {
        "Naive B cell",
        "Naive CD4 T cell",
        "Naive CD8 T cell",
        "NK cell",
        "Monocyte",
    }
    return {k.replace("Naive", "Naïve") for k in observed}


def verify_names(page, names):
    lines = {text.strip() for text in page.get_text().splitlines()}
    missing = names - lines
    assert not missing, (page.parent.name, page.number + 1, missing)


def verify_training_panel(page):
    """Check the printed grouping and mixture labels against the fitted reference pool."""
    d = json.loads((PAPER / "Supp3/provenance/rendering.json").read_text())["training_design"]
    text = " ".join(page.get_text().split())
    for phrase in [
        f"{d['profiles']} methylation profiles",
        f"{d['blood_types']} blood cell types · {d['studies']} studies",
        f"{d['groups']} groups for train/test splits",
        f"{d['donor_groups']} donor groups + {d['study_blocks']} whole studies",
        f"{d['coverage_masks']} clinical libraries",
        "Simulated blood DNA mixtures",
        "Each cell type contributes a known DNA fraction",
        "ED inner validation mixtures",
    ]:
        assert phrase in text, (page.parent.name, phrase)


def verify_abstract(page):
    """Check the standalone abstract and the first page of every reading copy."""
    labels = [
        "27 libraries",
        "247 profiles",
        "12 clinical maps",
        "36,000 mixtures",
        "9,496 regions",
        "Encoder–decoder",
        "Bayesian read mixture",
        "EB50",
        "50:50",
        "17 types · 7 lineages",
        "78.7%",
        "73.5%",
        "78.3%",
        "84.2%",
        "64.3%",
        "70.5%",
        "630 of 648",
        "GSE280090",
        "CTCF",
        "RARA",
        "10,818 SNVs",
        "456 SNVs",
        "5mC",
        "5hmC",
    ]
    text = " ".join(page.get_text().split())
    assert all(label in text for label in labels), [s for s in labels if s not in text]
    assert list(page.rect) == [0, 0, 1080, 432]
    assert not page.get_images(), "Keep all diagrams and measurements in vector form."


def check_figures():
    names = labels()
    for i in [3, 5]:
        stem = f"Supplementary_Figure_{i}"
        for path in [f"{stem}.pdf", f"subpanels/{stem}_A.pdf"]:
            with pdf.open(OUT / f"Supp{i}" / path) as d:
                verify_names(d[0], names)
                if i == 3:
                    verify_training_panel(d[0])
    with pdf.open(SUPP) as d:
        assert len(d) == 6
        for i in [2, 4]:
            verify_names(d[i], names)
        verify_training_panel(d[2])
        assert "GSE184269" in d[3].get_text()
    with pdf.open(OUT / ABSTRACT) as d:
        verify_abstract(d[0])
    svg = ElementTree.parse((OUT / ABSTRACT).with_suffix(".svg"))
    assert svg.getroot().tag.endswith("svg")
    for journal in JOURNALS:
        folder = OUT / journal
        for asset in (OUT / ABSTRACT).parent.glob("OncoTracer_graphical_abstract*"):
            assert hashfile(folder / ABSTRACT.parent / asset.name) == hashfile(asset)
        assert len(list((folder / "Figures").glob("*.pdf"))) == 6
        for i in range(1, 5):
            if journal == "Genome_Biology" and i == 3:
                # The journal validator compares this compressed histology plate pixel by pixel.
                continue
            file = f"Figure_{i}.pdf"
            assert hashfile(folder / "Figures" / file) == hashfile(PAPER / f"Fig{i}" / file)
        with ZipFile(folder / f"OncoTracer_{journal}.docx") as f:
            assert f.testzip() is None and not any("vbaproject" in s.lower() for s in f.namelist())
        tables = list(folder.glob("*.zip"))
        assert len(tables) == 1
        with ZipFile(tables[0]) as z:
            assert z.testzip() is None
            for i in range(1, 13):
                name = f"Supp_Table{i}.csv"
                assert z.read(name) == (PAPER / "Supplementary_Tables" / name).read_bytes()
    return names


def reading_copy(journal, names):
    # The first page belongs only in author reading copies. Keep the article files unchanged.
    name = f"OncoTracer_{journal}_review.pdf"
    target = PAPER / "dossiers" / name
    inputs = [("Graphical abstract", OUT / ABSTRACT)]
    if journal == "Bioinformatics":
        inputs += [
            ("Bioinformatics manuscript", OUT / "OncoTracer_Bioinformatics.pdf"),
            ("Supplementary figures", SUPP),
        ]
    else:
        inputs.append((None, DOSSIERS / name))
    toc = []
    with pdf.open() as out:
        for title, path in inputs:
            with pdf.open(path) as d:
                shift = len(out)
                if title:
                    toc.append([1, title, shift + 1])
                for level, label, num in d.get_toc():
                    if num > 0:
                        toc.append([level + int(title is not None), label, shift + num])
                out.insert_pdf(d)
        out.set_toc(toc)
        out.set_metadata({"title": "OncoTracer | " + journal.replace("_", " ") + " | Author review"})
        n = len(out)
        tmp = target.with_suffix(".work.pdf")
        out.save(tmp, garbage=3, deflate=True)
    with pdf.open(tmp) as d:
        assert len(d) == n and d.get_toc()[0] == [1, "Graphical abstract", 1]
        verify_abstract(d[0])
        assert all(p.get_text().strip() for p in d)
        for i in [3, 5]:
            verify_names(d[n - 7 + i], names)
        verify_training_panel(d[n - 4])
        assert "GSE184269" in d[n - 3].get_text()
        assert all(0 < p <= n for _, _, p in d.get_toc())
    tmp.replace(target)
    print(journal, n, "pages, 17 labels in S3A and S5A, six supplements.")
    return {"pages": n, "sha256": hashfile(target)}


def publish():
    assert (ARCHIVE / "originals.json").is_file()
    names = check_figures()
    receipt = json.loads((OUT / "run_settings/paper_code_review/journal_packages.json").read_text())
    for path, expected in receipt["working_files"].items():
        assert hashfile(OUT / path) == expected, path
    for journal in JOURNALS[:2]:
        assert (
            hashfile(DOSSIERS / f"OncoTracer_{journal}_review.pdf")
            == receipt[journal.lower()]["sha256"]
        )
    reviews = {j: reading_copy(j, names) for j in JOURNALS}
    files = {}
    for src in [OUT / j for j in JOURNALS] + [
        OUT / ABSTRACT.parent,
        SUPP,
        OUT / "OncoTracer_Bioinformatics.docx",
        OUT / "OncoTracer_Bioinformatics.pdf",
    ]:
        for f in sorted(src.rglob("*")) if src.is_dir() else [src]:
            if not f.is_file():
                continue
            rel = f.relative_to(OUT)
            target = PAPER / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(target.suffix + ".work")
            copy2(f, tmp)
            assert hashfile(tmp) == hashfile(f)
            tmp.replace(target)
            files[str(rel)] = hashfile(target)
    STATUS.write_text(
        json.dumps(
            dict(files=files, reading_copies=reviews, labels=sorted(names)),
            indent=2,
            ensure_ascii=False,
        )
        + "\n"
    )
    print("Verified", len(files), "local package files.")


if __name__ == "__main__":
    {"prepare": prepare, "publish": publish}[sys.argv[1]]()
