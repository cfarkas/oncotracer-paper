"""Check the final reading copies and their concordance with the analysis tables."""
import csv
from collections import Counter
from math import isclose
from statistics import median, quantiles
from hashlib import sha256
import json
from pathlib import Path
import re
from zipfile import ZipFile

import pymupdf as pdf

PAPER = Path(__file__).resolve().parents[2]
AUDIT = PAPER / "run_settings/paper_code_review"
DOSSIERS = PAPER / "dossiers"
JOURNALS = ("Genome_Biology", "Genome_Research", "Bioinformatics")


def page_checks(path):
    with pdf.open(path) as doc:
        assert len(doc) >= 7
        return [sha256(doc[i].get_pixmap(matrix=pdf.Matrix(1.3, 1.3)).samples).hexdigest()
                for i in range(len(doc)-7, len(doc))]


def table(n):
    with (PAPER / f"Supplementary_Tables/Supp_Table{n}.csv").open(encoding='utf-8-sig') as f:
        yield from csv.DictReader(f)


def check_results():
    histology = [r for r in table(3) if r['section']=='histology_tests' and r['q_r']]
    assert len(histology) == 78
    hit, = [r for r in histology if float(r['q_r']) < .05]
    assert (hit['exposure'],hit['feature']) == ('primary_accepted_events','nuclear_color_pct')
    assert round(float(hit['r']),2)==.77 and round(float(hit['q_r']),3)==.023
    motif, = [r for r in table(5) if r['section']=='replication' and r['mark']=='pooled']
    assert (motif['tested'],motif['local'],motif['supported']) == ('754','648','630')
    # Check the published rows against every eligible raw antibody region by ID.
    def region(r):
        return tuple(r[k] for k in ("sample","series","field","nucleus_id","marker"))
    with (PAPER/"Fig6/source_data/stain_nuclei.tsv").open() as f:
        source = [r for r in csv.DictReader(f,delimiter="\t") if r["status"]=="included"]
    eligible = {region(r):r for r in source if float(r["marker_clipped_fraction"])==0}
    rows = [r for r in table(6) if r['section'].startswith('stain_')]
    measurements = [r for r in rows if r['section']=='stain_nuclei']
    assert len(source)==1322 and len(measurements)==len(eligible)==1021
    assert set(map(region,measurements))==set(eligible)
    sizes = Counter(k[:-1] for k in eligible)
    assert sizes.total()==1021 and sum(n==2 for n in sizes.values())==417
    for r in measurements:
        assert float(r["marker_clipped_fraction"])==0
        assert (r["complete_pair"]=="True") == (sizes[region(r)[:-1]]==2)
        raw=eligible[region(r)]
        for col in ("mean_marker","background_marker"):
            assert isclose(float(raw[col]),float(r[col]))
    marrow= [r for r in table(6) if r["section"]=="marrow_nuclei"]
    with (PAPER/"Fig6/source_data/marrow_objects.tsv").open() as f:
        valid_marrow = {region(r): r for r in csv.DictReader(f,delimiter="\t") if r["status"]=="included"
                        and r["marker"]!="Actin" and (r["marker"]!="ZEB2" or r["series"]=="CD20-ZEB2")}
    assert len(marrow)==len(valid_marrow) and set(map(region,marrow))==set(valid_marrow)
    for obs in marrow:
        entry=valid_marrow[region(obs)]
        assert entry["marker_clipped"]==entry["dapi_clipped"]=="False"
        assert obs["detector"] == entry["detector"]
        if obs["series"] == "CD3-Ki67":
            assert obs["detector"] == {"Ki-67":"green", "CD3":"red"}[obs["marker"]]
        assert isclose(float(obs["corrected_mfi"]),float(entry["corrected_mfi"]))
    summaries = [r for r in table(6) if r["section"]=="marrow_signals"]
    assert len(summaries) == 6
    assert {(r["series"], r["marker"]) for r in summaries} == {(r["series"],r["marker"]) for r in marrow}
    for stat in summaries:
        v=[r for r in marrow if r["series"]==stat["series"] and r["marker"]==stat["marker"]]
        assert len(v)==int(float(stat["n"]))
        assert sum(float(r["mean_marker"])>float(r["cutoff_p99"]) for r in v)==int(float(stat["above_count"]))
        count=sum(r["image_positive"]=="True" for r in v)
        assert count==int(float(stat["positive_count"])) and isclose(float(stat["positive_pct"]),100*count/len(v))
    splits = [r for r in table(6) if r["section"]=="marrow_intensity"]
    assert len(splits)==6 and set(r["marker"] for r in splits)=={"CD20","CD3","ZEB1","ZEB2","MYC","Ki-67"}
    for stat in splits:
        marker_rows = [r for r in marrow if r["series"]==stat["series"] and r["marker"]==stat["marker"]]
        assert len(marker_rows)==int(float(stat["n"]))
        for r in marker_rows:
            above = float(r["corrected_mfi"])>=float(stat["threshold_mfi"])
            assert r["intensity_group"]==("High" if above else "Low")
        for label in ("high","low"):
            count = sum(r["intensity_group"].lower()==label for r in marker_rows)
            assert count==int(float(stat[label+"_n"]))
            assert isclose(100*count/len(marker_rows),float(stat[label+"_pct"]),rel_tol=1e-6)
    fields = {}
    for row in measurements:
        key = tuple(row[k] for k in ("sample","series","field","marker","roi"))
        fields.setdefault(key, []).append(row)
    assert len(fields) == 8
    for group in fields.values():
        reference = median(float(r["corrected_mfi"]) for r in group)
        assert reference > 0 and isclose(median(float(r["relative_mfi"]) for r in group), 1.)
        for r in group:
            assert isclose(float(r["field_median_mfi"]),reference)
            assert isclose(float(r["relative_mfi"]),float(r["corrected_mfi"])/reference)
    for row in measurements:
        assert isclose(float(row['corrected_mfi']),float(row['mean_marker'])-float(row['background_marker']),abs_tol=1e-7)
    pairs = [r for r in rows if r['section']=='stain_pairs']
    assert len(pairs) == 6
    for row in pairs:
        group = [r for r in measurements if (r['series'],r['marker'])==(row['series'],row['marker'])]
        cuts = quantiles([float(r["corrected_mfi"]) for r in group],n=20,method="inclusive")
        for percentile in (5,25,75,95):
            assert isclose(cuts[percentile//5-1],float(row[f"q{percentile:02d}_mfi"]))
        assert len(group)==int(row["nuclei"])
        assert isclose(median(float(r["corrected_mfi"]) for r in group),float(row["median_mfi"]))
    paired = [r for r in rows if r['section']=='stain_associations']
    assert len(paired)==4
    assert {(r['series'],r['field']):(int(r['nuclei']),round(float(r['spearman_rho']),2)) for r in paired} == {
        ('ZEB1-Iba1','1'):(70,.49), ('Iba1','1'):(16,.66),
        ('Iba1','2'):(114,.37), ('GFAP','1'):(217,.03),
    }


def check_reading_copy(path):
    with pdf.open(path) as doc:
        words = ' '.join(' '.join(page.get_text().split()) for page in doc)
    assert not re.search(r'\bSupplement(?:ary|al) Fig(?:ure)?\.? [89]\b',words)
    assert not re.search(r'\bSupplement(?:ary|al) Tables? (?:1[3-9]|[23][0-9])\b', words)
    with (PAPER / "Fig6/source_data/marrow_intensity.tsv").open() as f:
        records = list(csv.DictReader(f, delimiter="\t"))
    assert len(records)==6 and [r["series"] for r in records if r["marker"]=="ZEB2"]==["CD20-ZEB2"]
    for r in records:
        stat = f"{r['high_n']} of {r['n']} ({float(r['high_pct']):.1f}%)"
        assert stat in words, (path, r["marker"], stat)
    assert all(v not in words for v in ("415 H&E","erythroid-like","ResNet-18","228 of 766","10 of 17 (58.8%)","{ZEB2-MYC}","ZEB2 (MYC)"))
    assert 'relative to DAPI' not in words and 'Signal / DAPI' not in words
    for stale in (r"\n Supplement", "0.38 and 0.41","Open circles indicate antibody saturation","109, 247 and 305"):
        assert stale not in words, (path,stale)
    for term in ('GSE303678', '0.774', '8,374', 'MFI', '1,021', '417', '0.66', '0.37','0.03','0.49',  '0.77', '0.023', '630', '648', '64.3%', '70.5%', '78.7%', '73.5%', '78.3%', '84.2%', '0.219', '661', '77 and 97',
                 '256 and 262', 'hospital clinicians', 'pathologists', 'FFPE', 'Feinberg-Gorenshtein'):
        assert term in words, (path, term)


def main():
    combined = DOSSIERS/'OncoTracer_supplementary_figures.pdf'
    with pdf.open(combined) as doc:
        assert len(doc)==7
        assert [x[1] for x in doc.get_toc()]==[f'Supplementary Figure {i}' for i in range(1,8)]
        assert len(set(page_checks(combined)))==7
        assert "PDGFRA" in doc[-1].get_text()
        assert 'GSE184269' in doc[-2].get_text() and 'This Study' in doc[-2].get_text()
    baseline = page_checks(combined)
    paths = [PAPER/'Genome_Biology/Additional file 1.pdf', PAPER/'Genome_Research/Supplemental_Material.pdf']
    for target in JOURNALS:
        path = DOSSIERS/f'OncoTracer_{target}_review.pdf'
        check_reading_copy(path)
        paths.append(path)
    check_reading_copy(PAPER/'OncoTracer_Bioinformatics.pdf')
    for path in paths:
        assert page_checks(path)==baseline, path
    check_results()
    with ZipFile(DOSSIERS/'OncoTracer_Supplementary_Tables.xlsx') as z:
        assert z.testzip() is None
        assert len([s for s in z.namelist() if re.match('xl/worksheets/sheet[0-9]+.xml$',s)]) == 12
    result=dict(pages=baseline,verified_journal_pdfs=[str(p.relative_to(PAPER)) for p in paths],
                resolution_scale=1.3, evidence_checked=[3,5,6])
    (AUDIT/'supplement_appearance.json').write_text(json.dumps(result,indent=2)+'\n')
    print('All seven supplementary pages match across the three journal versions. Histology, motif replication, stain intensities and paired associations agree.')


if __name__ == '__main__':
    main()
