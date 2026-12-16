"""Measure visual conventions in figure pages of the training split, without copying plots."""

from layout import HERE
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import re
import statistics
import pymupdf as pdf
import numpy as np


def survey(code):
    figures = []
    with pdf.open(HERE / "pdf" / (code + ".pdf")) as d:
        for page in d:
            txt = page.get_text()
            if not re.search(r"(?:^|\n)\s*Fig(?:ure)?\.?\s*\d+[\.: | \t\n]", txt, re.I):
                continue
            text = page.get_text("dict", flags=pdf.TEXTFLAGS_DICT & ~pdf.TEXT_PRESERVE_IMAGES)
            labels = []
            fonts = []
            for b in text["blocks"]:
                for line in b.get("lines", []):
                    for sp in line["spans"]:
                        if 4 < sp["size"] < 10 and 1 < len(sp["text"].strip()) <= 28:
                            labels.append(round(sp["size"], 1))
                            fonts.append(sp["font"].split("+")[-1])
            bitmap = page.get_pixmap(matrix=pdf.Matrix(1, 1), alpha=False)
            pix = np.frombuffer(bitmap.samples, dtype=np.uint8).reshape(-1, 3).astype(np.int16)
            white = (pix.min(1) > 245).mean()
            color = pix[pix.max(1) - pix.min(1) > 46].astype(float)
            r, g, b = color.T
            colors = {
                "blue": int(((b > r) & (b > g)).sum()),
                "red": int(((r > g) & (r > b)).sum()),
                "green": int(((g > r) & (g > b)).sum()),
            }
            figures.append(
                dict(
                    pmcid=code,
                    page=page.number + 1,
                    white=round(float(white), 5),
                    chromatic=round(len(color) / len(pix), 5),
                    small_text_pt=statistics.median(labels) if labels else "",
                    common_font=Counter(fonts).most_common(1)[0][0] if fonts else "",
                    **colors,
                )
            )
    return figures


if __name__ == "__main__":
    rows = [r for r in csv.DictReader(open(HERE / "analysis/splits.csv")) if r["split"] == "train"]
    with ProcessPoolExecutor(4) as ex:
        a = [z for block in ex.map(survey, [r["pmcid"] for r in rows]) for z in block]
    with (HERE / "analysis/page_features.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(a[0]))
        w.writeheader()
        w.writerows(a)
    print(len(a), "pages", len(set(r["pmcid"] for r in a)), "articles")
    print(
        "Medians on pages with a caption",
        {
            k: statistics.median([r[k] for r in a if r[k] != ""])
            for k in ("white", "chromatic", "small_text_pt")
        },
    )
    print(Counter(a["common_font"] for a in a).most_common(10))
    print("chromatic pixels by dominant channel", {k: sum(r[k] for r in a) for k in ("blue", "red", "green")})
