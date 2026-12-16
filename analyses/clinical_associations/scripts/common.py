"""All biological replicates enter analyses as coded specimens or registry cases."""

import os, sys
from pathlib import Path
import pandas as pd
import numpy as np

HOME = Path(__file__).resolve().parents[1]
PAPER = HOME.parents[1]
EXT = HOME.parent / "external_methylomes"
SOURCE = PAPER / "Fig5/source_data"
DEST = Path(os.environ.get("CLINICAL_RESULTS_DIR", HOME / "results"))
DEST.mkdir(exist_ok=True, parents=True)
WORK = Path(os.environ["EXTERNAL_BUILD_DIR"]) / "work"
sys.path[:0] = [str(PAPER / "Fig5/scripts"), str(EXT / "scripts")]


def write(a, key):
    a.to_csv(DEST / f"{key}.tsv", index=False, sep="\t", float_format="%.12g")
    return a


def local(key):
    return pd.read_table(SOURCE / (key + ".tsv"))


def result(key):
    return pd.read_table(DEST / (key + ".tsv"))
