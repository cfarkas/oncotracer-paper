"""Verify the current figures, source tables, manuscript and publication archive."""

import argparse
import unicodedata
from zipfile import ZipFile
import hashlib
import json
from pathlib import Path
import publication_figures as platesrc
import subprocess

from PIL import Image
import numpy as np

PAPER = Path(__file__).resolve().parents[2]
AUDIT = PAPER / "run_settings/paper_code_review"


def filehash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def text_pdf(data):
    return subprocess.run(
        ["pdftotext", "-layout", "-", "-"], input=data, stdout=subprocess.PIPE, check=True
    ).stdout


def check_current():
    """Bind the manuscript, supplements and local figure archive to the same exports."""
    from dossier import collect, publication_root
    artwork = publication_root()

    def read(path):
        return json.loads(path.read_text())

    def normalized(text):
        return "".join(c for c in unicodedata.normalize("NFKC", text).lower() if c.isalnum())

    subprocess.run(
        [PAPER / "Fig4/env/bin/python", Path(__file__).with_name("supplementary_tables.py"), "--check"],
        cwd=PAPER,
        check=True,
    )
    folder = PAPER / "Supplementary_Tables"
    tables = {p.name: filehash(p) for p in folder.glob("Supp_Table*.csv")}
    assert set(tables) == {f"Supp_Table{i}.csv" for i in range(1, 13)}
    assert not list(folder.glob("Supp_Table*.pdf"))
    import csv
    def records(n,section=None):
        with (folder/f"Supp_Table{n}.csv").open(encoding="utf-8-sig") as f:
            return [r for r in csv.DictReader(f) if section is None or r["section"]==section]
    for n, section in [(1,"libraries"),(4,"methylation_map")]:
        LocalLocal83ffd7106393b555=[r for r in records(n,section) if r["sample"]=="LocalLocal2a9e7f04d339fba9"]
        assert len(LocalLocal83ffd7106393b555)==1 and LocalLocal83ffd7106393b555[0]["clinical_diagnosis"]=="Acute myeloid leukemia"
    assert all(r.get("record_type")!="b_lineage_score" for r in records(4,"fractions"))
    # Bind the case scores to the actual inputs rendered in Figure 1C.
    t1={r["library_id"]:r for r in records(1)}
    with (PAPER/"Fig1/source_data/figure_methylome_rows.tsv").open() as f:
        for r in csv.DictReader(f,delimiter="\t"):
            if r["recall_applied"]!="True" or not r["top_score"]:
                continue
            sample=t1[r["library_id"]]
            prefix=r["model"]+"_"
            assert sample[prefix+"top_class"]==r["top_class"]
            assert int(float(sample[prefix+"covered_probes"]))==int(float(r["covered_probes"]))
            assert abs(float(sample[prefix+"top_score"])-float(r["top_score"]))<1e-10
    # Reconstruct each printed mean from the draw-level scores in the CSV.
    draws={}
    summary={}
    for r in records(11):
        key=r["task"],r["platform"],r["model"]
        if r["section"]=="performance":
            summary[key+(r["metric"],)]=float(r["mean"])
        if r["section"]=="draw_scores":
            for metric in ("accuracy","macro_f1","balanced_accuracy"):
                draws.setdefault(key+(metric,),[]).append(float(r[metric]))
    assert len(summary)==(9+9+3*27)*3 and summary.keys()==draws.keys()
    for key,scores in draws.items():
        assert len(scores)==12 and np.isclose(np.mean(scores),summary[key])
    added = [r for r in records(11,"augmentation") if r["metric"] == "macro_f1"]
    assert len(added)==5
    for r in added:
        for tag, field in [("Local","local"), ("Local + GSE280090","augmented")]:
            scores = [float(t["macro_f1"]) for t in records(11, "augmentation_draws")
                      if t["training"] == tag and t["task"] == r["task"]]
            assert len(scores)==12 and np.isclose(np.mean(scores),float(r[field]))
    # Verify both atlases against their own fit, including the bootstrap limits.
    for n, section, field in ((1,"libraries","specimen_compartment"),(4,"methylation_map","specimen"),
                              (4,"fractions","specimen"),(5,"tf_coverage","material"),(12,"chromosome_agreement","specimen")):
        case = [r for r in records(n,section) if r["sample"] == "LocalStudya2d6a6a8276176f8" and r[field]]
        assert case and {r[field] for r in case} == {"CNS tissue"}, n
    for panel, code, src in (("E","Micro","tian"),("F","c0-b16","clinical")):
        entry, = [r for r in records(4,"fractions") if r["sample"] == "LocalStudya2d6a6a8276176f8" and r["panel"] == panel
                  and (r["component"] == code or r["reference_subtype_id"] == code)]
        with (PAPER/f"Fig4/cns_fine/source_data/{src}_projections.tsv").open() as raw:
            fit, = [r for r in csv.DictReader(raw, delimiter="\t")
                    if r["sample"] == entry["sample"] and r["subtype"] == code]
        for key in ("fraction", "lower90", "upper90"):
            assert np.isclose(float(entry[key]), float(fit[key]), atol=1e-12)
    primary = [r for r in records(5,"tf_cohort_tests") if r["scope"] == "All cores"]
    assert len(primary) == 2 and all((int(r["leukemia_n"]), int(r["cns_n"]), int(r["permutations"])) ==
                                     (9, 10, 92378) for r in primary)
    checks=[r for r in records(11,"held_out_prediction") if r["sample"]=="LocalLocal2a9e7f04d339fba9" and r["cohort"]=="blood_3class" and r["prediction"]]
    assert len(checks)>=3 and all(r["truth"]=="AML" for r in checks)
    scores=records(4,"b_lineage_score")
    assert len(scores)==39 and len({(r["sample"],r["method"]) for r in scores})==39
    with (PAPER/"analyses/eb50_calibration/source_data/b_lineage_scores.tsv").open() as f:
        expected = {(r["sample"], m): float(r[m]) for r in csv.DictReader(f, delimiter="\t")
                    for m in ("ED", "EB50", "NNLS")}
    assert expected == {(r["sample"], r["method"]):float(r["b_lineage_fraction"]) for r in scores}
    for section in ("stain_nuclei", "stain_pairs", "stain_associations"):
        with (PAPER/f"Fig6/source_data/{section}.tsv").open() as f:
            expected_rows=[r for r in csv.DictReader(f,delimiter="\t")
                           if r.get("status","included")=="included" and float(r.get("marker_clipped_fraction",0))==0]
        assert len(records(6,section))==len(expected_rows)>0
    assert len(records(3,"histology_tests"))==78
    assert len(records(5,"cancer_contrasts"))==6032
    assert len(records(7,"junctions"))==14 and len(records(8,"coding_coverage"))==64
    assert len(records(9,"blood_benchmarks"))==24 and len(records(9,"brain_benchmarks"))==4
    for row in records(10,"confusion"):
        assert sum(int(row[k]) for k in ("true_positive","true_negative","false_positive","false_negative")) == int(row["mixtures"])*int(row["types"])
    assert len(records(12,"mixture_scores"))==78
    assert not list((PAPER/"Fig4/subpanels").glob("Figure_4_H.*"))
    subprocess.run([PAPER/"Fig4/env/bin/python", PAPER/"Supp6/scripts/validate_depth.py"],check=True)
    subprocess.run([PAPER/"Fig4/env/bin/python", PAPER/"Fig5/scripts/validate.py"],check=True)
    subprocess.run([PAPER/"Fig4/env/bin/python", PAPER/"analyses/regulatory_context/scripts/validate.py"],check=True)
    ms = read(artwork / "run_settings/paper_code_review/manuscript.json")
    subprocess.run([PAPER/"Fig4/env/bin/python", PAPER/"Fig6/scripts/validate.py"],check=True)
    subprocess.run([PAPER/"Fig4/env/bin/python", PAPER/"run_settings/paper_figures/validate_platform.py"],check=True)
    assert set(ms["figure_pages"]) == set(map(str, platesrc.MAIN))
    assert platesrc.verify_seven() == read(AUDIT / "Fig7.json")
    for ext in ["pdf", "docx"]:
        assert ms[ext + "_sha256"] == filehash(PAPER / ("OncoTracer_Bioinformatics." + ext))
    for idx, entry in ms["figure_pages"].items():
        assert entry["source_pdf_sha256"] == filehash(platesrc.artwork(idx, artwork))
    extra = PAPER / "dossiers/OncoTracer_supplementary_figures.pdf"
    pages = subprocess.check_output(["pdftotext", extra, "-"], text=True).strip().split("\f")
    assert len(pages) == 7
    for i, page in enumerate(pages, 1):
        legend = artwork / f"Supp{i}/Supplementary_Figure_{i}_legend.txt"
        assert normalized(legend.read_text()) in normalized(page), legend
    from pypdf import PdfReader
    items, panels, bindings = collect()
    ratios={}
    for folder_name in panels:
        stem=("Supplementary_Figure_" if folder_name.startswith("Supp") else "Figure_")+folder_name[-1]
        directory=platesrc.folder(folder_name, artwork)
        pdf=PdfReader(directory/(stem+".pdf"))
        assert len(pdf.pages)==1
        box=pdf.pages[0].mediabox
        ratio=float(box.height)/float(box.width)
        with Image.open(directory/(stem+".png")) as image:
            assert abs(image.height/image.width-ratio)<.002
        assert ratio<=1.6, folder_name
        ratios[folder_name]=round(ratio,4)
    for path in (extra,PAPER/"OncoTracer_Bioinformatics.pdf"):
        assert all(float(p.mediabox.height)/float(p.mediabox.width)<=1.6 for p in PdfReader(path).pages),path
    for n in range(1,13):
        folder_name,stem = (f"Fig{n}",f"Figure_{n}") if n<=6 else (f"Supp{n-6}",f"Supplementary_Figure_{n-6}")
        reference = "Supplementary Tables 2 and 7." if n==2 else f"Supplementary Table {n}."
        assert (platesrc.caption(6) if n==6 else artwork/folder_name/(stem+"_legend.txt")).read_text().strip().endswith(reference)
    assert {r["mark"] for r in records(5,"motifs")} == {"pooled","5mC","5hmC"}
    for name in ("eb50_calibration", "depth_benchmark"):
        subprocess.run([PAPER/"Fig4/env/bin/python", PAPER/f"analyses/{name}/scripts/validate.py"],check=True)
    manuscript = text_pdf((PAPER/"OncoTracer_Bioinformatics.pdf").read_bytes()).decode()
    for n in (6,7,8):
        assert normalized(platesrc.caption(n).read_text()) in normalized(manuscript),n
    assert "Fig. 7" in manuscript and "GSE303678" in manuscript and "0.774" in manuscript
    assert all(normalized(f"Supplementary Fig. {i}") in normalized(manuscript) for i in range(1,8))
    assert all(normalized(f"Supplementary Fig. {i}") not in normalized(manuscript) for i in (8,9))
    for term in ["CNS tumor LocalStudya2d6a6a8276176f8", "IBA-1 immunostaining", "EPI2ME", "0.48–1.04"]:
        assert normalized(term) in normalized(manuscript), term
    assert normalized("LocalStudya2d6a6a8276176f8 was recorded as a blood") not in normalized(manuscript)
    from docx import Document
    paragraphs = [p.text for p in Document(PAPER/"OncoTracer_Bioinformatics.docx").paragraphs]
    assert all("blood specimen" not in p for p in paragraphs if "LocalStudya2d6a6a8276176f8" in p)
    assert len(read(AUDIT/"platform_comparison.json")["assay_evidence_sha256"])==64
    for name in panels:
        source = f"Fig{platesrc.ORDER[int(name[3:])]}" if name in {"Fig6","Fig7","Fig8"} else name
        record = read(AUDIT / (source + ".json"))
        assert record["subpanels"] == panels[name], (name, source)
        assert all(filehash(PAPER / f) == h for f, h in record["files"].items()), name
    archive = read(PAPER / "dossiers/OncoTracer_paper_figures.json")
    assert archive["member_sha256"] == {name: digest for name, (_, digest) in items.items()}
    assert archive["binding_sha256"] == bindings and filehash(Path(archive["path"])) == archive["sha256"]
    with ZipFile(archive["path"]) as z:
        assert set(z.namelist()) == {*items, "Index.txt"} and z.testzip() is None
    report = dict(
        manuscript=ms["pdf_sha256"],
        supplement=filehash(extra),
        figure_aspect_ratios=ratios,
        dossier=archive["sha256"],
        panels=panels,
        tables=tables,
        figure_tables=12,
        source_workbooks={f.name:filehash(f) for f in platesrc.BOOKS},
    )
    (AUDIT / "current_publication.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        f"Verified {len(panels)} figures, {sum(panels.values())} panels, {len(tables)} tables, manuscript and dossier."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--current", action="store_true", help="Verify the current 12-table publication and archive"
    )
    parser.parse_args()
    check_current()
