"""Search the public literature and study registries. Save queries and accession-level hits."""

import csv
import json
from pathlib import Path
from time import sleep
from datetime import date
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

OUT = Path(__file__).resolve().parents[1] / "registry"
BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
ONT = "(nanopore[tiab] OR MinION[tiab] OR PromethION[tiab])"
MOD = "(methylat*[tiab] OR methylom*[tiab] OR 5hmC[tiab] OR 5mC[tiab])"
queries = {
    "blood": f'{ONT} AND {MOD} AND (leukemia[tiab] OR leukaemia[tiab] OR lymphoid[tiab] OR AML[tiab] OR "bone marrow"[tiab])',
    "cns": f'{ONT} AND {MOD} AND (CNS[tiab] OR glioma*[tiab] OR "brain tumor*"[tiab] OR "brain tumour*"[tiab] OR neuronal[tiab])',
    "lowpass": f'{ONT} AND {MOD} AND ("low pass"[tiab] OR "low coverage"[tiab] OR shallow[tiab] OR sparse[tiab] OR "ultra-low"[tiab])',
    "composition": f'{ONT} AND {MOD} AND (deconvol*[tiab] OR "cell type composition"[tiab] OR "cell fractions"[tiab] OR "cell-type fractions"[tiab] OR "cell of origin"[tiab])',
    "motifs": f'{ONT} AND {MOD} AND (CTCF[tiab] OR "transcription factor*"[tiab] OR co-methylation[tiab] OR ZEB1[tiab] OR ZEB2[tiab])',
    "linked": '(CTCF[tiab] AND promoter*[tiab] AND methylation[tiab]) AND ("single molecule"[tiab] OR "long read*"[tiab] OR "co-methylation"[tiab])',
    "hydroxy": f"{ONT} AND (5hmC[tiab] OR hydroxymethyl*[tiab]) AND (brain[tiab] OR neuron*[tiab] OR blood[tiab] OR cancer[tiab])",
    "geo": "Homo sapiens[Organism] AND (nanopore OR MinION OR PromethION) AND (methylation OR methylome OR 5hmC OR 5mC) AND gse[Entry Type]",
    "geo_broad": "Homo sapiens[Organism] AND (nanopore OR MinION OR PromethION) AND (brain OR central nervous system OR leukemia OR leukaemia OR bone marrow OR blood) AND gse[Entry Type]",
}
session = requests.Session()
session.mount(
    "https://",
    HTTPAdapter(max_retries=Retry(total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])),
)


def query(endpoint, **kw):
    sleep(0.42)
    r = session.get(BASE + endpoint + ".fcgi", params=dict(**kw, retmode="json"), timeout=35)
    r.raise_for_status()
    return r.json()


def search():
    index = {}
    for name, q in queries.items():
        db = "gds" if name.startswith("geo") else "pubmed"
        path = OUT / (name + ".json")
        if not path.exists():
            hits = query("esearch", term=q, db=db, retmax=9999)["esearchresult"]
            assert len(hits["idlist"]) == int(hits["count"])
            path.write_text(
                json.dumps(dict(date=str(date.today()), db=db, query=q, ids=hits["idlist"]), indent=1)
            )
        ids = json.loads(path.read_text())["ids"]
        print(name, len(ids), flush=True)
        for uid in ids:
            index.setdefault((db, uid), []).append(name)
    rows = []
    for db in ["pubmed", "gds"]:
        uids = sorted(uid for key, uid in index if key == db)
        for i in range(0, len(uids), 80):
            selected = uids[i : i + 80]
            res = query("esummary", db=db, id=",".join(selected))["result"]
            for uid in selected:
                item = res[uid]
                rows.append(
                    [
                        db,
                        item.get("accession", uid),
                        item.get("pubdate", item.get("pdat", "")),
                        item.get("title", ""),
                        item.get("fulljournalname", ""),
                        item.get("elocationid", ""),
                        ",".join(index[(db, uid)]),
                        item.get("summary", "").replace("\n", " "),
                    ]
                )
        with (OUT / (db + ".tsv")).open("w") as f:
            w = csv.writer(f, delimiter="\t")
            w.writerow(
                ["database", "accession", "published", "title", "journal", "doi", "queries", "summary"]
            )
            w.writerows(r for r in rows if r[0] == db)
        print(db, len(uids), flush=True)


if __name__ == "__main__":
    search()
