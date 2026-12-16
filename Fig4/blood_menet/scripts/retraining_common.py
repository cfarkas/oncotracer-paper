"""Isolated rerun; preserve the November 21 experiment."""
import importlib.util
import os
from pathlib import Path
from refined_common import *
FROZEN = BASE
BASE = Path(os.environ.get("FIG4_RETRAINING_ROOT", str(ROOT / "blood_menet/retrained_20261123"))).resolve()

def module(filename, name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result

def status(stage, **kwargs):
    write_json(BASE / "status.json", dict(updated_at=now(), stage=stage, **kwargs))

def initialize():
    for directory in ["inputs", "cache", "provenance", "source_data", "logs", "models"]:
        (BASE / directory).mkdir(parents=True, exist_ok=True)

def verify_original():
    for name in ["references.json", "patient_reads.json"]:
        receipt = json.loads((FROZEN / "provenance" / name).read_text())
        for item in receipt["outputs"]: verify(item)
        if name == "patient_reads.json":
            if not (receipt["interior_native_count_parity"] and receipt["boundary_harmonized_feature_parity"]):
                raise ValueError("Original native-call parity is required")
    return [stamp(FROZEN / "provenance" / name) for name in ["references.json", "patient_reads.json"]]
