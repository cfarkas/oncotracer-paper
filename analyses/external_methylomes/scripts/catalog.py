"""Compile the reviewed leads. Search hits and studies passing each endpoint are different sets."""

from shared import HERE, pd, save
import json

records = [
    (
        "This Study",
        "Index cohort",
        "27 native libraries",
        "5–6, S5–S6",
        "16 blood or marrow donors for the local classifier and motif analysis. Fixed-depth curves require sufficient observations.",
        "",
    ),
    (
        "GSE184269",
        "Existing reference",
        "Reserved donors",
        "S6B",
        "Six donors supply the source profiles for synthetic mixtures. These are not new validation patients.",
        "",
    ),
    (
        "GSE339321",
        "Existing reference",
        "Sorted neuronal nuclei",
        "S6D",
        "Seven paired donors supply two sorted neuronal populations. Hold out both populations together.",
        "",
    ),
    (
        "GSE280090",
        "Reanalyzed",
        "Acute leukemia",
        "5H, 5J, S5G, S6F, Tables 5, 11 and 12",
        "39 profiles matched to Table S11. Of 38 blood or marrow samples, 12 ALL and 25 AML entered classification. The motif contrast used 11 B-ALL and 25 AML. No controls or read identities.",
        "",
    ),
    (
        "GSE237874",
        "Reanalyzed",
        "Adult glioma cohort",
        "S6G",
        "Five per-read 5mC files, four tumor tissues and one peripheral brain specimen. Use chromosome-level rates in CHM13. Probe BEDs are restricted.",
        "",
    ),
    (
        "ONT 2026.11",
        "Reanalyzed",
        "Native tumor DNA",
        "S6G, 6C, 6I",
        "tumour_methylation_profiling_2026.11. First complete batch per barcode in multiplex WGS REP1. Four barcodes, no assignment of barcode to histology.",
        "https://epi2me.nanoporetech.com/tumour_methylation_profiling_2026.11/",
    ),
    (
        "GSE304784",
        "Context",
        "Older adult peripheral blood mononuclear cells",
        "Table 27",
        "Five native 5mC profiles. Fractionated blood, frailty and assay differences preclude use as disease-matched controls.",
        "",
    ),
    (
        "ALMA v0.2.0",
        "Context",
        "Acute leukemia panel",
        "Table 27",
        "20 nanopore profiles at EPIC probes. Three pairs of columns share a numerical ID across specimen types. No per-molecule data or independent donor test.",
        "https://github.com/f-marchi/ALMA/releases/tag/v0.2.0",
    ),
    (
        "GSE209865",
        "File audit",
        "Brain tumor classification",
        "Table 27",
        "415 BED files contain 8,147,152 probe records and no read IDs. The report describes 382 tumor samples. File count cannot serve as patient count.",
        "",
    ),
    (
        "GSE213685",
        "Related",
        "AML diagnosis and relapse",
        "5",
        "Segmented methylation, three longitudinal cases. Sample IDs recur in GSE277455.",
        "",
    ),
    (
        "GSE277455",
        "Related",
        "AML diagnosis and relapse",
        "5",
        "Same AML2, UD5 and UD10 identifiers as GSE213685. Do not count these as six additional independent donors.",
        "",
    ),
    (
        "GSE279925",
        "Related",
        "AML and myelodysplasia",
        "5–6",
        "Public promoter summaries alone cannot reconstruct 200-bp motif windows or same-molecule pairs.",
        "",
    ),
    (
        "GSE255044",
        "Related",
        "Pediatric CNS aspirates",
        "S6",
        "Probe-level files for classification. No known two-neuron mixtures or read identities in the probe tables.",
        "",
    ),
    (
        "GSE280038",
        "Related",
        "Medulloblastoma",
        "5–6, S5–S6",
        "Frequency tables could support a different tumor analysis. They do not test the blood-lineage contrast or the molecular links.",
        "",
    ),
    (
        "GSE289137",
        "Related",
        "crossNN",
        "5–6, S5–S6",
        "Mixed platforms and array data. Different diagnostic targets and no known cell fractions.",
        "",
    ),
    (
        "GSE289246",
        "Related",
        "crossNN",
        "5–6, S5–S6",
        "Processed methylation data for tumor classification. A separate classification task from B-ALL versus AML.",
        "",
    ),
    (
        "GSE320108",
        "Related",
        "Multimodal tumor profiling",
        "5–6, S5–S6",
        "Processed tumor methylation tables. Different tumor classes from the blood comparison.",
        "",
    ),
    (
        "GSE338747",
        "Related",
        "Glioma case report",
        "S6",
        "One series entry with array data. No patient cohort for a transfer test.",
        "",
    ),
    (
        "GSE311226",
        "Related",
        "Metabolic disease and whole blood",
        "S6",
        "Longitudinal metabolic cohort. No verified genome-wide per-read dual-channel data for the prespecified comparison.",
        "",
    ),
    (
        "GSE270257",
        "Related",
        "Advanced cancer",
        "5",
        "Haplotype methylation profiles for solid tumors. No acute leukemia transfer target.",
        "",
    ),
    (
        "GSE203109",
        "Related",
        "Nanopore-DamID",
        "6",
        "Selective enrichment and a protein-interaction assay change the sampling mechanism.",
        "",
    ),
    (
        "PRJNA1524258",
        "Related",
        "Low-coverage B-ALL",
        "5–6, S5–S6",
        "The aligned example inspected did not provide verified MM/ML calls. A B-ALL-only cohort cannot test both leukemia classes.",
        "https://www.ncbi.nlm.nih.gov/bioproject/PRJNA1524258",
    ),
    ("GSE163846", "Excluded", "Circulating DNA", "None", "Cell-free DNA excluded throughout.", ""),
    (
        "GSE185307",
        "Excluded",
        "Cell-free DNA",
        "None",
        "No sample from this series enters any reported comparison here.",
        "",
    ),
    (
        "EGAD00001009663",
        "Controlled",
        "CNS tumors",
        "5–6, S5–S6",
        "Access-controlled data. No restricted records obtained.",
        "https://ega-archive.org/datasets/EGAD00001009663",
    ),
    (
        "EGAD50000003252",
        "Controlled",
        "Brain tumor data",
        "5–6, S5–S6",
        "Access-controlled data. No restricted records obtained.",
        "https://ega-archive.org/datasets/EGAD50000003252",
    ),
    (
        "EGAD00010002599",
        "Controlled",
        "Pediatric CNS tumors",
        "5–6, S5–S6",
        "Access-controlled data. No restricted records obtained.",
        "https://ega-archive.org/datasets/EGAD00010002599",
    ),
    (
        "EGAD50000001692",
        "Controlled",
        "AML",
        "5–6, S5–S6",
        "Access-controlled data. Whole-genome-amplified material cannot replace native control methylomes.",
        "https://ega-archive.org/datasets/EGAD50000001692",
    ),
]


def main():
    a = pd.DataFrame(records, columns=["study", "status", "material", "scope", "reason", "url"])
    for i, name in a.study.items():
        if name.startswith("GSE"):
            a.at[i, "url"] = "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=" + name
    assert a.study.is_unique
    save(a, "study_register")
    folder = HERE / "registry"
    counts = []
    for name in ["gds", "pubmed", "ena"]:
        table = pd.read_table(folder / (name + ".tsv"))
        counts.append((name, len(table)))
    europe = json.loads((folder / "europepmc.json").read_text())
    assert len(europe["resultList"]["result"]) == europe["hitCount"]
    counts.append(("Europe PMC", europe["hitCount"]))
    print(counts)


if __name__ == "__main__":
    main()
