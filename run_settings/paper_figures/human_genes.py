"""HGNC display symbols. The source identifiers remain intact in the analytical files."""
from copy import deepcopy
import re

# RefGene's original LOC names are NCBI Gene IDs. Map by ID, not string similarity.
LOCI = {"LOC101930370": "GALNT7-DT", "LOC730100": "NRXN1-DT"}
FACTOR_NAMES = {"Ebf2": "EBF2", "Hnf1A": "HNF1A", "Lef1": "LEF1"}
# Applied only to gene/locus mentions in the current manuscript. Transcription
# factors in the context of binding, classifier labels and protein stains stay roman.
GENES = set("EBF1 HOXA9 HOXA10 DNMT1 DNMT3B AIF1 ARL15 HNF1B HOXB9 HOXC13 HOXB5 HOXB6 MBP ZBTB5 NADK KCNN3 CRLF3 DPP6 SPHKAP RGS7BP TAOK3 UEVLD PDGFRA GALNT7-DT NRXN1-DT".split())
GENE = re.compile(r"(?<![\w-])(?:"+"|".join(sorted(GENES))+r")(?![\w-])")


def symbol(original):
    return LOCI.get(original, original)


def format_symbols(document):
    """Italicize gene names in Word without touching references, fields or existing emphasis."""
    from docx.text.run import Run
    for paragraph in document.paragraphs:
        if paragraph.text.strip() in {"References", "Supplemental references"}:
            break
        for run in list(paragraph.runs):
            hits = list(GENE.finditer(run.text))
            if not hits:
                continue
            raw = run.text
            last = 0
            for m in hits:
                for part, is_gene in ((raw[last:m.start()], False), (m.group(), True)):
                    if not part:
                        continue
                    r=deepcopy(run._r)
                    run._r.addprevious(r)
                    styled=Run(r, paragraph)
                    styled.text=part
                    if is_gene:
                        styled.italic=True
                last=m.end()
            run.text=raw[last:]
