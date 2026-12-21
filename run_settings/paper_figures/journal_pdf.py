"""Render the editable manuscripts. Replace Word previews with verified original vector plates."""

import json
from pathlib import Path
import publication_figures as platesrc
import re
import subprocess
import sys
import tempfile

import pymupdf as pdf
from manuscript_pdf import normalized, checksum, PAPER

AUDIT = PAPER / "run_settings/paper_code_review"


def render(path):
    numbered_lines = path.parent.name == "Genome_Biology"
    has_art = path.stem in {"OncoTracer_NAR", "OncoTracer_Genome_Research"}
    info = json.loads((AUDIT / (path.stem + "_structure.json")).read_text())
    plates = {}
    proof = path.with_suffix(".pdf")
    with tempfile.TemporaryDirectory(dir=AUDIT) as folder:
        folder = Path(folder)
        subprocess.run(
            [
                "libreoffice",
                "-env:UserInstallation=" + (folder / "profile").as_uri(),
                "--headless",
                "--convert-to",
                "pdf",
                "--outdir",
                folder,
                path,
            ],
            check=True,
            timeout=270,
        )
        with pdf.open(folder / proof.name) as document:
            for number, page in enumerate(document, 1):
                hit = page.get_image_info(xrefs=True)
                txt = page.get_text()
                if not hit:
                    assert len(normalized(txt)) > 8, ("Empty page", number)
                    continue
                match = re.search(r"Figure\s+([1-8])\.", txt)
                assert has_art and len(hit) == 1 and match, ("Missing caption", number, txt[:135])
                idx = match[1]
                for expected in (info["captions"][idx], info["alt"].get(idx, "")):
                    assert normalized(expected) in normalized(txt), ("Page overflow", idx, txt[-145:])
                r = pdf.Rect(hit[0]["bbox"])
                original = path.parent / f"Figures/Figure_{idx}.pdf"
                with pdf.open(original) as art:
                    assert page.rect.contains(r)
                    assert abs(r.width / r.height * art[0].rect.height / art[0].rect.width - 1) < 0.003
                    page.delete_image(hit[0]["xref"])
                    page.show_pdf_page(r, art, 0, overlay=True)
                plates[idx] = dict(
                    page=number, width_mm=round(r.width * 25.4 / 72, 1), sha256=checksum(original)
                )
            if has_art:
                assert list(plates) == [str(n) for n in platesrc.MAIN]
                toc = document.get_toc() + [
                    [1, "Figure " + idx, meta["page"]] for idx, meta in plates.items()
                ]
                document.set_toc(sorted(toc, key=lambda entry: entry[2]))
            document.set_metadata(
                dict(
                    title=info["title"],
                    author="Vinka Azócar Drápela and Carlos Farkas",
                    subject="Research article for author review",
                )
            )
            document.save(folder / "vector.pdf", garbage=4, deflate=True)
        with pdf.open(folder / "vector.pdf") as document:
            nums, height, side = [], [], []
            for number, page in enumerate(document, 1):
                words = page.get_text("words")
                foot = [
                    word[4]
                    for word in words
                    if word[1] > page.rect.height - 43
                    and abs(0.5 * (word[0] + word[2] - page.rect.width)) < 12
                ]
                assert str(number) in foot, ("Missing page number", number, foot)
                if numbered_lines:
                    nums += [int(w[4]) for w in words if w[2] < 72 and w[4].isnumeric()]
                outside = [w[4] for w in words if not page.rect.contains(pdf.Rect(w[:4]))]
                assert not outside, ("Text beyond page", number, outside[:8])
                side.append(round(page.rect.height / page.rect.width, 3))
                height.append(len(words))
            assert max(side) <= 1.6
            for idx, receipt in plates.items():
                page = document[receipt["page"] - 1]
                with pdf.open(path.parent / f"Figures/Figure_{idx}.pdf") as original:
                    source = {w[4] for w in original[0].get_text("words")}
                kept = {w[4] for w in page.get_text("words")}
                assert len(kept & source) / len(source) >= 0.97, ("Lost labels", idx)
            if numbered_lines:
                assert nums and nums[0] == 1 and nums == list(range(1, len(nums) + 1)), (
                    "Line numbers",
                    nums[:7],
                    nums[-7:],
                )
            result = dict(
                pages=len(document),
                plates=plates,
                lines=len(nums),
                docx=checksum(path),
                pdf=checksum(folder / "vector.pdf"),
                page_words=height,
            )
        (folder / "vector.pdf").replace(proof)
    (AUDIT / (path.stem + "_proof.json")).write_text(json.dumps(result, indent=2))
    print(
        proof,
        result["pages"],
        "pages with",
        len(plates),
        "vector figures and",
        len(nums),
        "line numbers.",
    )


if __name__ == "__main__":
    render(Path(sys.argv[1]).resolve())
