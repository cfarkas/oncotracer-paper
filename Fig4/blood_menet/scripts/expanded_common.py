"""Versioned I/O for the expanded blood-reference experiment."""
from pathlib import Path
import csv, datetime, hashlib, json, sqlite3

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT.parent
BASE = ROOT / "blood_menet/expanded_20261121"

def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()

def stamp(path):
    path = Path(path).resolve()
    return dict(path=str(path), bytes=path.stat().st_size, sha256=sha(path))

def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)

def read_tsv(path):
    with Path(path).open() as handle:
        return list(csv.DictReader(handle, delimiter="\t"))

def write_tsv(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields or list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

def catalog():
    connection = sqlite3.connect(f"file:{ROOT / 'blood_menet/collection.sqlite'}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    return connection

def characteristics(row):
    result = {}
    for item in json.loads(row["annotations"]).get("characteristics_ch1", []):
        key, separator, value = item.partition(":")
        if separator:
            result[key.strip().lower()] = value.strip()
    return result

def update_status(stage, **values):
    write_json(BASE / "status.json", dict(updated_at=now(), stage=stage, **values))

FARLIK = {
    "Bcell": ("B cell", ""), "CD4": ("CD4 T cell", ""),
    "CD8": ("CD8 T cell", ""), "Mono": ("Monocyte", "Monocyte"),
    "NK": ("NK cell", "NK cell"), "Neut": ("Granulocyte", "Neutrophil"),
    "MK": ("Megakaryocyte", "Megakaryocyte"),
    "HSC": ("Progenitor", "HSC/MPP"), "MPP": ("Progenitor", "HSC/MPP"),
    "CMP": ("Progenitor", "Myeloid progenitor"), "GMP": ("Progenitor", "Myeloid progenitor"),
    "MEP": ("Progenitor", "Myeloid progenitor"),
    **{k: ("Progenitor", "Lymphoid progenitor") for k in ("CLP", "MLP0", "MLP1", "MLP2", "MLP3")},
}
SALAS = {
    "Baso": ("Granulocyte", "Basophil"), "EOS": ("Granulocyte", "Eosinophil"),
    "Bmem": ("B cell", "Memory B cell"), "Bn": ("B cell", "Naive B cell"),
    "CD4mem": ("CD4 T cell", "Memory CD4 T cell"),
    "CD4nv": ("CD4 T cell", "Naive CD4 T cell"),
    "Tem": ("CD8 T cell", "Memory CD8 T cell"),
    "Tn": ("CD8 T cell", "Naive CD8 T cell"),
    "Treg": ("CD4 T cell", "Regulatory T cell"),
    "Mono": ("Monocyte", "Monocyte"), "NKpan": ("NK cell", "NK cell"),
    "Neut": ("Granulocyte", "Neutrophil"),
}
LOYFER = {
    "Erythrocyte progenitors": ("Erythroid progenitor", "Erythroid progenitor"),
    "T helper(CD4+) cells": ("CD4 T cell", ""),
    "T cytotoxic (CD8+) cells": ("CD8 T cell", ""),
    "T central memory CD4": ("CD4 T cell", "Memory CD4 T cell"),
    "T effector memory CD4": ("CD4 T cell", "Memory CD4 T cell"),
    "T effector cell CD8": ("CD8 T cell", "Memory CD8 T cell"),
    "T effector memory CD8": ("CD8 T cell", "Memory CD8 T cell"),
    "Naive T cells CD4": ("CD4 T cell", "Naive CD4 T cell"),
    "Naive T cells CD8": ("CD8 T cell", "Naive CD8 T cell"),
    "NK": ("NK cell", "NK cell"), "Monocytes": ("Monocyte", "Monocyte"),
    "Granulocytes": ("Granulocyte", ""), "B cells": ("B cell", ""),
    "Memory B cells": ("B cell", "Memory B cell"),
}
