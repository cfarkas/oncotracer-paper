"""Prepare the parallel edition. The stored rectangles control every crop."""

import sys
import re
import json
from shutil import copyfile
from layout import original_path, HERE, OUT, PAPER, PLAN, ORIGINAL_ART, hashfile, pdf
from PIL import Image

Image.MAX_IMAGE_PIXELS = 180_000_000
sys.path.insert(0, str(PAPER / "run_settings/paper_figures"))
from export import save_panel

changes = {
    "Fig1": [
        (
            "Copy number and methylation in low-pass genomes.",
            "Copy number and methylation in shallow cancer genomes.",
        ),
        (
            "MARLIN (blood) and Sturgeon (central nervous system) show the top methylation class and its score on a 0–1 scale.",
            "Score bars show the top methylation class score (0–1) for MARLIN in blood and Sturgeon in central nervous system tumors.",
        ),
    ],
    "Fig2": [
        (
            "Variant evidence across sequencing assays.",
            "Sequence variants and read support across assays.",
        ),
        (
            "Reference and alternate template counts are shown for selected variants.",
            "Stacked bars show counts of reference and alternate read templates for selected variants.",
        ),
        (
            "Unpaired tumor sequencing leaves somatic origin unresolved.",
            "Tumor-only data cannot establish somatic origin.",
        ),
    ],
    "Fig3": [],
    "Fig4": [
        (
            "Cell composition from native DNA methylation.",
            "Cell-type contributions to DNA estimated from native methylation.",
        ),
        (
            "EB50 is the 50:50 mean of supervised encoder–decoder and Bayesian read-mixture estimates.",
            "EB50 gives equal weight to the supervised encoder–decoder and Bayesian read-mixture estimates for each cell type.",
        ),
        (
            "Of 17 types, we show the five with raw P < 0.05, monocytes and the next lowest P, ordered by two-sided unpaired Student’s t-test.",
            "Among 17 types we show the five with raw P < 0.05, monocytes and the next type in order of P value (two-sided unpaired Student’s t-test).",
        ),
    ],
    "Fig5": [
        (
            "Methylation at transcription factor motifs and its association with disease group.",
            "Methylation at transcription factor motifs across tumor and control samples.",
        ),
        (
            "Boxes span quartiles with median lines and whiskers within 1.5 interquartile ranges.",
            "Each square represents a donor. The adjacent boxes span the middle 50% with a line at the median and whiskers within 1.5 interquartile ranges.",
        ),
    ],
    "Fig6": [
        (
            "We excluded regions with any saturated pixel in the measured antibody channel.",
            "We excluded regions with antibody-channel saturation.",
        ),
        (
            "All four fields came from one culture without matched negative controls.",
            "Four fields represent one culture without matched negative controls.",
        ),
        (
            "EB50 and Tian estimates accompany median class scores and interquartile ranges over 32 probe subsamples.",
            "EB50 and Tian estimate cell fractions. Curves show median scores and interquartile ranges across 32 probe subsamples.",
        ),
        (
            "Points represent 1-Mb median log₂ ratios, orange lines segments, red gains and blue losses.",
            "Tracks show 1-Mb median log₂ ratios, segments (orange), gains (red) and losses (blue).",
        ),
    ],
    "Supp1": [
        (
            "Each panel (A–N) shows one specimen and gene pair.",
            "Each panel (A–N) pairs a specimen with two candidate partner genes.",
        ),
        (
            "The blue and green tracks show where the bold read aligns to each partner.",
            "Blue and green tracks map the bold read to each partner.",
        ),
    ],
    "Supp2": [
        (
            "Reference and alternate template counts are shown for selected examples.",
            "Each block represents one reference or alternate template.",
        )
    ],
    "Supp3": [
        (
            "Cell-fraction estimates in mixtures of known composition.",
            "How the models estimate and recover known cell fractions.",
        ),
        (
            "The encoder–decoder (ED) estimates each subtype fraction",
            "The matrices show methylation in ten regions by cell type and coverage in 20 regions by library. The encoder–decoder (ED) estimates each subtype fraction",
        ),
        (
            "Filled dots mark modified calls in three example regions. Purple bars show the 17 predicted fractions.",
            "Filled circles mark modified calls in three regions. Blue and orange bars give ED and BRM estimates for each of 17 blood cell types in the same order as the reference matrix. NK denotes natural killer cells. HSC/MPP combines hematopoietic stem cells and multipotent progenitors.",
        ),
    ],
    "Supp4": [
        (
            "Blood mixtures use held-out donors.",
            "The blood panel estimates 17 types (Supplementary Figure 3A). Only five had positive examples at 5% in the six held-out GSE184269 donors’ mixtures. These were naïve B cells, naïve CD4 and CD8 T cells, natural killer (NK) cells and monocytes. For the other 12 types, the mixtures can reveal false positives but cannot establish sensitivity.",
        ),
        (
            "For example, B, T and NK fractions of 50%, 30% and 20% estimated as 40%, 45% and 15% have absolute errors of 10, 15 and 5 percentage points (pp). Halving their sum counts each transfer once and gives a 15 pp mixture error.",
            "For B, T and NK cells, absolute errors of 10, 15 and 5 percentage points (pp) give a mixture error of 15 pp, half their sum.",
        ),
        (
            "All methods within a dataset use identical mixtures.",
            "All methods within a dataset use identical mixtures. Marginal plots show each value, the median, the interquartile range and the full observed range.",
        ),
    ],
    "Supp5": [
        (
            "Clinical classification from individual molecular layers.",
            "Donor classification from copy number, substitutions or methylation.",
        ),
        (
            "For 16 donors with blood or marrow sequenced by Oxford Nanopore, each model used 22 autosomal copy-number ratios, six substitution proportions or 17 cell fractions derived from methylation.",
            "Each column represents one of 16 blood or marrow donors in the order shown in B. Rows show 22 autosomal log₂ read ratios, six substitution proportions and 17 blood cell fractions. Both methylation blocks show the same donors. Their color scale follows the square root of the DNA fraction. Gray marks missing measurements. Ctrl denotes controls, NK natural killer cells and HSC/MPP hematopoietic stem cells and multipotent progenitors.",
        ),
        (
            "EB50 averages encoder–decoder and Bayesian read-mixture estimates.",
            "EB50 averages encoder–decoder (ED) and Bayesian read-mixture (BRM) estimates.",
        ),
        (
            "After standardization on 15 training donors, the nearest group mean determined the prediction for the remaining donor.",
            "We standardized features using the mean and standard deviation (SD) of the 15 training donors, then assigned the remaining donor to the nearest group mean.",
        ),
    ],
    "Supp6": [
        (
            "Sequencing depth, cell fraction estimates and methylation reproducibility.",
            "Dependence of cell-fraction estimates and methylation profiles on read depth.",
        ),
        (
            "Filled symbols mark depths reached by all 16 donors.",
            "Filled symbols mark depths reached by all 16 donors. Shading behind 0.03× marks the shared benchmark depth.",
        ),
    ],
}
# Apply the same swatches in keys and plots. The PDF contains separate image
# objects for microscopy, which are never decoded or recolored by this step.
swatches = {
    "3572a5": "245e8e",
    "377e5c": "117161",
    "c5652a": "ba5526",
    "c74b50": "c34e43",
    "4a75b9": "3d6da8",
    "af4f80": "a03c71",
    "198a98": "067b85",
    "b79ad4": "b49ace",
    "c9ced5": "dae0e3",
    "f3f4f5": "f4f6f7",
    "176d86": "165e7e",
    "a43d20": "ad4425",
    "5e418b": "654085",
    "2260a0": "195e92",
    "06786f": "00796e",
    "c53d1b": "bc4827",
    "285e95": "265882",
    "5398be": "4b88aa",
    "3793a2": "227b86",
    "205780": "1c4a70",
    "7032a1": "633980",
    "1261aa": "195e92",
    "c05811": "b24923",
    "e4f0fa": "e6f1f4",
    "fbe6d6": "f8ebdf",
    "f0e9f6": "eee8f2",
    "dce1e6": "e0e5e8",
    "2876a8": "216997",
    "cf5d36": "bd5434",
    "8064a2": "745490",
    "b49a27": "9a7c19",
    "338265": "13745f",
    "b34f89": "9e4379",
    "8e979d": "7b888d",
}
color = re.compile(rb"(?<![\w.])([01](?:\.\d+)?)\s+([01](?:\.\d+)?)\s+([01](?:\.\d+)?)\s+(rg|RG)\b")


def tune(m):
    old = "".join("%02x" % round(255 * float(x)) for x in m.groups()[:3])
    if old not in swatches:
        return m[0]
    return b" ".join([("%.7f" % (x / 255)).encode() for x in bytes.fromhex(swatches[old])] + [m[4]])


def publish(key, info):
    orig = original_path(info["reference"])
    dest = OUT / info["reference"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    source = HERE / "analysis/art" / f"{key}.pdf"
    if key == "Graphical_Abstract":
        with pdf.open(source) as doc:
            assert len(doc) == 1 and list(doc[0].rect) == info["size"]
        for ending in (".pdf", ".svg", "_legend.txt"):
            copyfile(source.with_name(source.stem + ending), dest.with_name(dest.stem + ending))
        return
    legend = orig.with_name(orig.stem + "_legend.txt").read_text()
    for old, new in changes[key]:
        assert old in legend, old
        legend = legend.replace(old, new)
    dest.with_name(dest.stem + "_legend.txt").write_text(legend)
    if key in ORIGINAL_ART:
        assert hashfile(orig) == info["data"]
        copyfile(orig, dest)
        print("Original artwork", key, flush=True)
        return
    with pdf.open(source) as doc:
        page = doc[0]
        assert list(page.rect) == info["size"] and len(doc) == 1
        for obj in page.get_contents():
            raw = doc.xref_stream(obj)
            doc.update_stream(obj, color.sub(tune, raw))
        doc.save(dest, garbage=4, deflate=True)
    print("Proof", key, flush=True)


def export(key, info):
    dest = OUT / info["reference"]
    panels = dest.parent / "subpanels"
    if info["panels"]:
        panels.mkdir(exist_ok=True)
    if key in ORIGINAL_ART:
        original = original_path(info["reference"])
        assert hashfile(dest) == hashfile(original) == info["data"]
        copyfile(original.with_suffix(".png"), dest.with_suffix(".png"))
        for part in info["panels"]:
            for ext in (".pdf", ".png"):
                filename = part["stem"] + ext
                copyfile(original.parent / "subpanels" / filename, panels / filename)
        return
    with pdf.open(dest) as doc:
        page = doc[0]
        with Image.open((original_path(info["reference"])).with_suffix(".png")) as im:
            w, h = im.size
        scale = pdf.Matrix((w - 0.02) / page.rect.width, (h - 0.02) / page.rect.height)
        pix = page.get_pixmap(matrix=scale, alpha=False)
        assert (pix.width, pix.height) == (w, h)
        dpi = round(w / page.rect.width * 72)
        pix.set_dpi(dpi, dpi)
        pix.save(dest.with_suffix(".png"))
        del pix
        for part in info["panels"]:
            target = panels / (part["stem"] + ".pdf")
            pixels = save_panel(doc, 0, [pdf.Rect(*b) for b in part["source_boxes_pt"]], target)
            assert pixels == part["pixels"], (part["stem"], pixels, part["pixels"])
            with pdf.open(target) as panel:
                assert list(panel[0].rect) == part["box"]
        print(key, w, h, len(info["panels"]), flush=True)


if __name__ == "__main__":
    pages = json.loads(PLAN.read_text())["pages"]
    mode = sys.argv[1]
    for k in sys.argv[2:] or pages:
        if mode in ("pdf", "all"):
            publish(k, pages[k])
        if mode in ("png", "all"):
            export(k, pages[k])
