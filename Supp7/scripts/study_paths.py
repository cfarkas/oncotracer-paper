"""Figure paths and GRCh38 intervals shared by calculation and offline rendering."""
from pathlib import Path

FIG = Path(__file__).resolve().parents[1]
RAW8 = FIG / 'raw_data'
WORK = FIG / 'work'
OUT8 = FIG / 'source_data'
STRIDE = 300_000_000

MAPS = {'GM12878': 'GM12878_Rao_2014.txt', 'Cortex': 'Cortex_DLPFC_Schmitt2016.txt',
        'Spleen': 'Spleen_Schmitt2016.txt', 'Hippocampus': 'Hippocampus_Schmitt2016.txt',
        'Insulation': 'gm4dn.bed'}
LOCI = {'RUNX1': ('GM12878', 'gm1.json', 21, 33_600_000, 36_400_000),
        'PDGFRA': ('Cortex', 'cx1.json', 4, 52_900_000, 55_700_000)}
