"""Check the human gene symbols printed in the figures and editable manuscripts."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import publication_figures as platesrc
import re
from xml.etree import ElementTree
from zipfile import ZipFile

import pymupdf as pdf
from human_genes import GENES, GENE, LOCI, FACTOR_NAMES

ROOT = Path(__file__).resolve().parents[2]
CHECKS = ROOT / 'run_settings/paper_code_review'
EXTRACT = CHECKS / 'hgnc_symbols.tsv'
SOURCE = 'https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt'
WORD = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
TOKEN = re.compile(r'\b[A-Z][A-Z0-9-]+\b')


def manuscript(path):
    with ZipFile(path) as doc:
        tree = ElementTree.fromstring(doc.read('word/document.xml'))
    found = set()
    for p in tree.iter(WORD+'p'):
        text = ''.join(t.text or '' for t in p.iter(WORD+'t'))
        if text in ('References', 'Supplemental references'):
            break  # Preserve exact article titles in citations.
        assert not any(token in text for token in (*LOCI, *FACTOR_NAMES, 'Iba1')), text[:110]
        for run in p.iter(WORD+'r'):
            words = ''.join(t.text or '' for t in run.iter(WORD+'t'))
            for name in GENE.findall(words):
                assert run.find(WORD+'rPr/'+WORD+'i') is not None, (path, name)
                found.add(name)
    return sorted(found)


def figures(approved):
    result = {}
    for prefix, stem in (('Fig', 'Figure'), ('Supp', 'Supplementary_Figure')):
        for n in (platesrc.MAIN if prefix == "Fig" else range(1, 8)):
            label = prefix + str(n)
            with pdf.open(platesrc.folder(label) / f'{stem}_{n}.pdf') as document:
                page = document[0]
                genes = set()
                factors = set()
                for block in page.get_text('dict', flags=0)['blocks']:
                    for line in block['lines']:
                        for span in line['spans']:
                            text = span['text']
                            assert not any(alias in text for alias in (*LOCI, *FACTOR_NAMES, 'Iba1')), text
                            tokens = set(TOKEN.findall(text))
                            if span['flags'] & 2:
                                genes.update(tokens)
                            elif label in ('Fig5', 'Fig6', 'Fig7', 'Fig8'):
                                factors.update(tokens.intersection(approved))
                assert genes <= approved, (label, genes - approved)
                result[label] = dict(gene_labels=sorted(genes), factor_or_marker_labels=sorted(factors))
    with (ROOT/'Supplementary_Tables/Supp_Table7.csv').open(encoding='utf-8-sig') as file:
        pairs = [row['gene_pair_hgnc'].split(' / ') for row in csv.DictReader(file)]
    assert len(pairs) == 14
    assert {g for pair in pairs for g in pair} == set(result['Supp1']['gene_labels'])
    assert set(result['Supp1']['gene_labels']) <= set(result['Fig2']['gene_labels'])
    with (ROOT/'Fig6/source_data/marker_effects.tsv').open() as file:
        loci = {r['gene'] for r in csv.DictReader(file, delimiter='\t')}
    assert loci == set(result['Fig6']['gene_labels'])
    assert not {'MBP','ZBTB5'}.intersection(result['Fig5']['factor_or_marker_labels'])
    loci = {r["nearest_TSS"] for r in platesrc.rows("annotated_blocks") if r["segmental_duplication"] == "False"}
    assert loci == set(result["Fig7"]["gene_labels"])
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hgnc', type=Path, help='Full HGNC TSV to refresh the small offline extract')
    parser.add_argument('--master-only', action='store_true')
    args=parser.parse_args()
    with (args.hgnc or EXTRACT).open() as f:
        names = {r['symbol']:r for r in csv.DictReader(f, delimiter='\t') if r['status']=='Approved'}
    for old, new in LOCI.items():
        assert names[new]['entrez_id'] == old.removeprefix('LOC')
    result = figures(set(names))
    selected = set(GENES) | {'ZEB1','ZEB2','AIF1','GFAP','ANPEP','NRF1','RARA','SPI1','NR3C1'}
    for item in result.values():
        selected.update(item['gene_labels'], item['factor_or_marker_labels'])
    assert selected <= names.keys(), selected-names.keys()
    files = [ROOT / 'OncoTracer_Bioinformatics.docx']
    if not args.master_only:
        files.extend([ROOT / j / ('OncoTracer_'+j+'.docx') for j in ('Genome_Research','Genome_Biology')])
        files.append(ROOT/'Genome_Research/Supplemental_Text.docx')
    proofs = {p.name: manuscript(p) for p in files}
    if args.hgnc:
        fields = ['hgnc_id','symbol','status','entrez_id','name']
        with EXTRACT.open('w') as f:
            w=csv.DictWriter(f, delimiter='\t', fieldnames=fields, extrasaction='ignore')
            w.writeheader()
            w.writerows(names[g] for g in sorted(selected))
        meta = dict(url=SOURCE, sha256=hashlib.sha256(args.hgnc.read_bytes()).hexdigest(),
                    approved_records=len(names), mapped_loci=LOCI)
        (CHECKS/'hgnc_release.json').write_text(json.dumps(meta,indent=2)+'\n')
    (CHECKS/'symbol_review.json').write_text(json.dumps(dict(figures=result, manuscripts=proofs),indent=2)+'\n')
    print(len(selected),'approved HGNC symbols,',len(result),'figures,',len(proofs),'manuscripts checked.')


if __name__ == '__main__':
    main()
