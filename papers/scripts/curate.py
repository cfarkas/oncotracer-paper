"""Freeze the screened article list and pair PDFs with their NLM XML for caption extraction."""

import csv
import re
import html
import hashlib
from concurrent.futures import ThreadPoolExecutor
from collect import ROOT, get, collect, save_one
import pymupdf as pdf
from xml.etree import ElementTree as ET

# Remove RNA, cell-free DNA, nonhuman models and tangential uses of nanopores.
EXCLUDE = "10950754 8861093 13083984 13021139 13256496 11814907 13430503 12561525 12455207 13456616 12969311 11126487 7791882 7229812 12644668 10874402 13115066 11208496 12375842".split()
PREFER = "10600004 6060790 10315586 11026496 11049299 10332104 9899392 8425010 9543790 10508420 11241886 6219520 8229099 12724277 11775468 9016969 5832318 10453223 8584993 9110299 11892112 12512093".split()
DOC = ROOT / "analysis"


def fetch_xml(row):
    k = row["pmcid"]
    dest = DOC / "xml" / (k + ".xml")
    if not dest.exists():
        url = row["metadata"].replace(".json", ".xml")
        raw = get(url).content
        tree = ET.fromstring(raw)
        assert row["doi"].lower() in [
            e.text.lower().strip() for e in tree.findall(".//article-meta/article-id") if e.text
        ]
        dest.write_bytes(raw)
    return k


def main():
    file = ROOT / "catalog.csv"
    (DOC / "xml").mkdir(parents=True, exist_ok=True)
    pool = {r["pmcid"]: r for r in collect()}
    rows = list(csv.DictReader(file.open()))
    rows = [a for a in rows if a["pmcid"][3:] not in EXCLUDE]
    with ThreadPoolExecutor(5) as ex:
        ids = {r["pmcid"] for r in rows}
        if len(rows) < 120:
            for r in ex.map(save_one, [pool["PMC" + n] for n in PREFER if "PMC" + n not in ids]):
                if r is not None and len(rows) < 120:
                    with pdf.open(ROOT / r["file"]) as doc:
                        if len(doc) < 4 or sum(len(p.get_text()) for p in doc) < 6500:
                            continue
                        r["pages"] = len(doc)
                        rows.append(r)
        assert len(rows) >= 100
        for r in rows:
            r["title"] = re.sub("<[^>]+>", "", html.unescape(r["title"]))
            assert r["sha256"] == hashlib.sha256((ROOT / r["file"]).read_bytes()).hexdigest()
        for col in ["doi", "pmcid", "sha256"]:
            assert len(set(a[col] for a in rows)) == len(rows)
        with file.open("w") as f:
            w = csv.DictWriter(f, fieldnames=rows[0].keys())
            w.writeheader()
            w.writerows(rows)
        print("Screened articles", len(rows), flush=True)
        for i, k in enumerate(ex.map(fetch_xml, rows)):
            if i % 20 == 19:
                print(i + 1, "paired", flush=True)
        valid = {r["pmcid"] for r in rows}
        for path in (ROOT / "pdf").glob("PMC*.pdf"):
            if path.stem not in valid and path.stem in pool:
                path.unlink()


if __name__ == "__main__":
    main()
