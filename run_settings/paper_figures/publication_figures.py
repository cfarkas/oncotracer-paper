"""Keep the manuscript, journal exports and the figure archive on the same edition."""

from pathlib import Path
import csv
import hashlib
import json

PAPER = Path(__file__).resolve().parents[2]
MAIN = range(1, 9)
# The parent directory holds the first-batch sensitivity analysis. The publication
# uses the four complete runs, even if a later download moves the 'latest' link.
POOLED = PAPER / "Fig7/updates/complete"
WORKBOOK_7 = POOLED / "Figure_7_source_data.xlsx"
CAPTION_7 = PAPER / "Fig7/legends/Figure_7_caption.txt"


# Stable analysis paths keep every cached count and original provenance intact.
# Only manuscripts and export filenames follow the article's narrative order.
EDITION = PAPER / "papers/figures"
ORDER = {6: 6, 7: 7, 8: 8}
BOOKS = (EDITION / "Fig7/Figure_7_source_data.xlsx",
         EDITION / "Fig8/Figure_8_source_data.xlsx",
         PAPER / "Supp7/Supplementary_Figure_7_source_data.xlsx")


def folder(label, root=PAPER):
    return EDITION / label if label in {"Fig6","Fig7","Fig8"} else root / label


def artwork(number, root=PAPER):
    return folder(f"Fig{number}", root) / f"Figure_{number}.pdf"


def caption(number):
    return folder(f"Fig{number}") / f"Figure_{number}_legend.txt"


def assemble():
    """Publish the same graphics with consistent names, legends and panel hashes."""
    import shutil
    from zipfile import ZipFile
    for n, original in ORDER.items():
        source = POOLED if original==7 else PAPER / f"Fig{original}"
        target = folder(f"Fig{n}")
        name, old = f"Figure_{n}", f"Figure_{original}"
        for d in ["subpanels","provenance"]:
            (target / d).mkdir(exist_ok=True, parents=True)
        proof = json.loads((source/"provenance/subpanels.json").read_text())
        assert sha(source/proof["legend"]) == proof["legend_sha256"]
        assert sha(source/proof["source"]) == proof["source_sha256"]
        for ext in [".png",".pdf",".svg"]:
            shutil.copyfile(source/(old+ext), target/(name+ext))
        for p in proof["panels"]:
            p["stem"]=p["stem"].replace(old,name)
        files = {}
        for item,digest in proof["files"].items():
            new = item.replace(old,name)
            shutil.copyfile(source/"subpanels"/item,target/"subpanels"/new)
            assert sha(target/"subpanels"/new)==digest
            files[new]=digest
        if original==8:
            shutil.copyfile(source/"subpanels/Figure_8_A.svg",target/"subpanels/Figure_8_A.svg")
        heading = f"Figure {original}."
        def renumber(text):
            return text.replace(heading, f"Figure {n}.",1)
        legend = source/proof["legend"]
        if original==7:
            (target/(name+"_detailed_legend.txt")).write_text(renumber(legend.read_text()))
            legend = CAPTION_7
        final_caption = target/(name+"_legend.txt")
        final_caption.write_text(renumber(legend.read_text()))
        proof.update(files=files,figure=f"Fig{n}",source=name+".pdf",
                     legend=final_caption.name,legend_sha256=sha(final_caption),
                     analysis_source=str(source.relative_to(PAPER)))
        (target/"provenance/subpanels.json").write_text(json.dumps(proof,indent=2)+"\n")
        book = source/(old+"_source_data.xlsx")
        if book.exists():
            with ZipFile(book) as original_zip, ZipFile(target/(name+"_source_data.xlsx"),"w") as out:
                for item in original_zip.infolist():
                    data = original_zip.read(item)
                    if item.filename in ("xl/sharedStrings.xml","docProps/core.xml"):
                        data=data.replace(f"Figure {original}".encode(),f"Figure {n}".encode())
                    out.writestr(item,data)
    # Keep the numbered reader directory independent of raw-data folders.
    for category,indices in (("Fig", range(1,6)), ("Supp",range(1,8))):
        for n in indices:
            label=f"{category}{n}"
            src=PAPER/label
            dst=EDITION/label
            if dst.is_symlink():
                assert dst.resolve()==src.resolve()
                dst.unlink()
            for sub in ("provenance","subpanels"):
                (dst/sub).mkdir(exist_ok=True,parents=True)
            proof=json.loads((src/"provenance/subpanels.json").read_text())
            stem=Path(proof["source"]).stem
            names=[proof["source"],proof["legend"],"provenance/subpanels.json",stem+".png"]
            names.extend("subpanels/"+item for item in proof["files"])
            for suffix in (".svg","_source_data.xlsx"):
                if (src/(stem+suffix)).is_file():
                    names.append(stem+suffix)
            for relative in names:
                source, target=src/relative,dst/relative
                assert source.resolve().is_relative_to(src.resolve())
                if target.exists() and sha(target)==sha(source):
                    continue
                shutil.copyfile(source,target)
                assert sha(target)==sha(source)
            assert all(sha(dst/"subpanels"/k)==v for k,v in proof["files"].items())
    assert not any(p.is_symlink() for p in EDITION.rglob("*"))
    assert all(p.is_file() for p in BOOKS)
    assert all(caption(n).read_text().startswith(f"Figure {n}.") for n in MAIN)
    for n, original in ORDER.items():
        src=POOLED if original==7 else PAPER/f"Fig{original}"
        assert sha(artwork(n))==sha(src/f"Figure_{original}.pdf")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def rows(table, root=POOLED):
    with (root / f"source_data/{table}.tsv").open() as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def verify_seven():
    """Check the results quoted in the manuscripts against the frozen source tables."""
    from collections import Counter
    from scipy.stats import spearmanr

    provenance = POOLED / "provenance"
    hashes = json.loads((provenance / "files.json").read_text())
    for name, expected in hashes.items():
        assert sha(POOLED / name) == expected, name
    binding = json.loads((provenance / "subpanels.json").read_text())
    assert "".join(panel["panel"] for panel in binding["panels"]) == "ABCDEFGHIJK"
    for name, expected in binding["files"].items():
        assert sha(POOLED / "subpanels" / name) == expected, name
    with (provenance / "assigned_bams.tsv").open() as stream:
        counts = Counter((r["specimen"], r["run"]) for r in csv.DictReader(stream, delimiter="\t"))
    assert counts == {(s, str(i)): 17 for s in ("VQL", "6RC", "FLU", "CAF") for i in range(1, 5)}
    assert {r["screen"]: int(r["n"]) for r in rows("block_screen")} == {
        "covered": 8374, "variable": 2364, "linked": 14, "merged": 9, "nonduplicated": 6}
    assert all(float(r["q"]) >= .05 for r in rows("window_tests"))
    for root, expected in [(PAPER / "Fig7", (2, 2)), (POOLED, (173, 6))]:
        totals = [int(r["external_reads"]) for r in rows("core_sensitivity", root)]
        assert len(totals) == 6 and (sum(totals), sum(n > 0 for n in totals)) == expected
    one = rows("switch_order_tests")[0]
    assert [int(one[k]) for k in ("switches", "above", "above_10k", "public_above")] == [1, 26, 24, 4]
    assert [round(float(one[k]), 1) for k in ("observed_pct", "expected_pct", "difference_pp")] == [43, 33.6, 9.5]
    counts = rows("leukemia_vs_controls")
    assert len(counts) == 4
    two = min(counts, key=lambda x: float(x["p_holm"]))
    assert [int(two[k]) for k in ("switches", "blood_cases", "controls", "marrow_cases")] == [2, 3, 7, 6]
    assert round(float(two["leukemia_minus_control_pp"]), 2) == -.85
    assert [round(float(two[k]), 3) for k in ("p_holm", "rank_p_holm", "joint_p")] == [.033, .067, .067]
    assert "three leukemia cases and seven controls" in CAPTION_7.read_text()
    comparison = rows("public_comparison")
    selected = [r for r in comparison if float(r["study_q"]) < .05]
    assert len(comparison) == 149 and len(selected) == 123
    assert all(float(r[k]) < 0 for r in selected for k in ("study_difference", "expanded_difference"))
    for key, true_rho in [("initial_difference", .592), ("expanded_difference", .774)]:
        values = [(float(r["study_difference"]), float(r[key])) for r in comparison]
        assert round(spearmanr(*zip(*values)).statistic, 3) == true_rho
    assert {r["method"]: (int(r["cells"]), int(r["correct"]), round(float(r["macro_f1"]), 3))
            for r in rows("supercell_metrics")} == {"Individual": (627, 585, .842), "SuperCell": (627, 584, .875)}
    assert len(rows("supercells")) == 126 and len(rows("plotted_supercells")) == 24
    atlas = rows("plotted_reference")
    # The eight independently selected RNA markers are added to the 36
    # clustered factors. The display retains only 25 of those 36 rows.
    enriched = [r["factor"] for r in rows("monocyte_rna") if r["selected"] == "True"]
    assert len(enriched) == 8 and len(rows("state_labels")) == 50
    assert len(atlas) == len({r["factor"] for r in atlas}) == 36 + len(enriched)
    assert [r["factor"] for r in rows("plotted_supercells")][:8] == enriched
    shown = [r["factor"] for r in atlas if r["displayed"] == "True"]
    assert len(shown) == 33 and shown[:8] == enriched and "33 factors" in CAPTION_7.read_text()
    cohorts = rows("plotted_switches")
    assert [r["factor"] for r in cohorts if r["displayed"] == "True"] == shown * 5
    assert CAPTION_7.read_text().startswith("Figure 7. ")
    return {"subpanels": len(binding["panels"]), "files": {
        str(p.relative_to(PAPER)): sha(p) for p in [artwork(7), artwork(7).with_suffix(".png"),
        artwork(7).with_suffix(".svg"), CAPTION_7, WORKBOOK_7, provenance / "subpanels.json",
        provenance / "files.json"]}}


if __name__ == "__main__":
    assemble()
    # The domain workflow publishes checksums relative to its source folder.
    for folder_id in ("Fig8", "Supp7"):
        manifest = PAPER / folder_id / "provenance/outputs.json"
        measured = json.loads(manifest.read_text())
        for path, expected in measured.items():
            assert sha(manifest.parents[1] / path) == expected, path
        metadata = json.loads((manifest.parent/"subpanels.json").read_text())
        proof = {"files": {f"{folder_id}/{p}": h for p, h in measured.items()},
                 "subpanels": len(metadata["panels"])} 
        dest = PAPER / "run_settings/paper_code_review" / (folder_id + ".json")
        dest.write_text(json.dumps(proof, indent=2) + "\n")
    receipt = verify_seven()
    dest = PAPER / "run_settings/paper_code_review/Fig7.json"
    dest.write_text(json.dumps(receipt, indent=2) + "\n")
    print("Figure 7 verified against 272 public files, four specimens and 149 factor comparisons.")
