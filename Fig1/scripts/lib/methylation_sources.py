"""Read explicitly selected methylation results without changing native evidence."""
import importlib.util
from pathlib import Path
from paper_data import PAPER, DATA


def sources():
    helper=PAPER/'Fig4/scripts/publication_sources.py'
    if not helper.exists():
        return dict(fig1_methylation_status=DATA/'methylation_status.tsv',
                    fig1_class_scores=DATA/'methylation_class_scores.tsv',
                    fig1_methylome_calls=DATA/'ont_methylome_calls.tsv'),dict(selected=False,selection_files=[])
    spec=importlib.util.spec_from_file_location('paper_methylation_sources',helper)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module.resolve_sources(PAPER)
