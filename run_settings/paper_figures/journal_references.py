"""Resolve author–year citations once per journal, in actual order of first mention."""

import json
from pathlib import Path
import re

# Metadata was checked against Crossref and the public GEO series records on 13 December 2026.
SOURCES = json.loads(
    (Path(__file__).parent / "manuscript_sources/publication_metadata.json").read_text()
)
ALIASES = {
    "Tian C et al.": "Tian15",
    "Tian Y et al.": "Tian26",
    "Tian et al.": "Tian23",
    "Castro-Mondragon et al.": "Jaspar22",
    "Gneiting and Raftery": "Gneiting07",
    "Roberts and Mullighan": "Roberts20",
    "McNemar": "McNemar47",
    "scvi-tools": "MethylVI",
}
WEB = {
    "Oxford Nanopore Technologies 2026a": "Dorado",
    "Oxford Nanopore Technologies 2026b": "ONTprotocol",
    "Oxford Nanopore Technologies 2026c": "ONTdata",
    "scvi-tools 2026": "MethylVI",
}
NAMES = {}
for key, entry in SOURCES.items():
    if entry["type"] == "article":
        author = entry["authors"][0].rsplit(" ", 1)[0] + " et al."
        author = next((s for s, k in ALIASES.items() if k == key), author)
        year = str(entry["year"]) + (key[-1] if key.startswith("Assi") else "")
        NAMES[author + " " + year] = key
NAMES.update(WEB)


def citation_text(key, nar):
    record = SOURCES[key]
    kind = record["type"]
    if kind == "website":
        return f"{record['title']} {record['url']}. Accessed {record['accessed']}."
    if kind == "software":
        return f"{record['title']}. GitHub. {record['year']}. {record['url']}."
    limit = 3 if nar else 6
    names = record["authors"]
    authors = ", ".join(names[:limit]) + (", et al" if len(names) > limit else "")
    body = f"{authors}. {record['title']}. {record['journal']}."
    if record["journal"] in ("medRxiv", "bioRxiv"):
        body += " Preprint."
    if kind == "data":
        body += " Dataset."
    body += f" {record['year']}"
    if record.get("volume"):
        space = " " if nar else ""
        body += ";" + space + str(record["volume"])
        if record.get("pages"):
            body += ":" + space + record["pages"].replace("-", "–")
    url = "https://doi.org/" + record["doi"] if "doi" in record else record["url"]
    return f"{body}. {url}"


class References:
    def __init__(self, nar):
        self.nar = nar
        self.keys = []

    def cite(self, *keys):
        numbers = []
        for key in keys:
            if key not in SOURCES:
                raise KeyError(key)
            if key not in self.keys:
                self.keys.append(key)
            numbers.append(self.keys.index(key) + 1)
        return "[" + ", ".join(str(n) for n in sorted(set(numbers))) + "]"

    def convert(self, text):
        """Leave dates, percentages, assay versions and existing figure numbers intact."""
        # Distinguish a coauthor's supplementary file from our own Additional file 2.
        text = text.replace(
            "Nordlund et al. 2013, Additional file 2", "Nordlund et al. 2013, their supplementary file 2"
        )
        text = text.replace("Assi et al. 2019a,b", "Assi et al. 2019a, Assi et al. 2019b")
        for name, key in NAMES.items():
            who, year = name.rsplit(" ", 1)
            if key in WEB.values() and self.nar:
                text = text.replace(name, SOURCES[key]["url"])
            else:
                text = text.replace(f"{who} ({year})", who + " {" + key + "}")
                text = text.replace(name, "{" + key + "}")
        # Genomic datasets are cited as records, separately from their analyses.
        text = re.sub(r"\b(?:ENCSR[A-Z0-9]+|GSE\d+)\b", lambda m: m[0] + " {" + m[0] + "}", text)
        text = re.sub(r"\((\{[\w.]+\}(?:, \{[\w.]+\})*)\)", r"\1", text)
        text = text.replace("} {", "}, {")
        text = re.sub(
            r"\{[\w.]+\}(?:, \{[\w.]+\})*", lambda m: self.cite(*re.findall(r"\{([\w.]+)\}", m[0])), text
        )
        if re.search(r"\bet al\. \(?(?:19|20)\d\d|\{[A-Za-z0-9]+}", text):
            raise ValueError("Unresolved citation in " + text[:140])
        return text

    def entries(self):
        return [citation_text(key, self.nar) for key in self.keys]
