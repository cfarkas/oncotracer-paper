# OncoTracer paper

[![OncoTracer](https://img.shields.io/github/v/release/cfarkas/oncotracer)](https://github.com/cfarkas/oncotracer/releases) [![Documentation](https://img.shields.io/badge/docs-read%20the%20guide-blue)](https://cfarkas.github.io/oncotracer/cohort/)

**Figure 4** estimates the share of DNA from each reference cell type. **Figure 8** compares what the reads show at transcription factor sites with what the estimated cell mixture predicts. The **residual** is the measured difference between sites and nearby DNA minus that prediction. [Try the calculation](https://cfarkas.github.io/oncotracer/cohort/#measured-expected-and-residual).

[Try the example](#quick-start) · [Run your samples](#run-your-samples) · [Repeat Figure 8 with public data](#repeat-figure-8-with-public-data) · [Find a figure](#find-a-figure)

## Quick start

You need **Linux, Python 3.10–3.13 and Git**. The example runs on a CPU.

```bash
git clone https://github.com/cfarkas/oncotracer-paper.git
cd oncotracer-paper
bash example.sh
```

The first run installs OncoTracer in a local environment and downloads the [131 MB reference](https://doi.org/10.5281/zenodo.25469261) for noncommercial research. The example simulates six blood samples rich in B cells and six rich in monocytes.

To compare the simulated and estimated leading cell types for each sample, run [`bash commands.txt`](commands.txt) in place of `bash example.sh`.

### View the results

Open `demo/results/`.

* **`Blood17_fractions_1.pdf`** shows the estimated fraction of DNA from each cell type.
* **`factor_heatmap_1_1.pdf`** shows methylation differences before and after accounting for cell composition.
* **`factor_tests.tsv`** lists the effects and their statistical significance.

## Run your samples

Use the [Nanopore cell types guide](https://cfarkas.github.io/oncotracer/cohort/) to [prepare a sample table](https://cfarkas.github.io/oncotracer/cohort/#prepare-the-sample-table). Each row points to one library with [a modified BAM](https://cfarkas.github.io/oncotracer/cohort/#make-a-modified-bam) or [CpG counts](https://cfarkas.github.io/oncotracer/cohort/#make-cpg-counts). After the quick start, run these commands from `oncotracer-paper`.

```bash
source .example-env/bin/activate
oncotracer cohort --samples samples.tsv --outdir cohort --contrast ALL AML
```

Replace `ALL` and `AML` with the two blood or marrow groups in your table. Here they stand for acute lymphoblastic leukemia and acute myeloid leukemia. For cell estimates alone, omit `--contrast ALL AML`. Open `cohort/results/` to [read the results](https://cfarkas.github.io/oncotracer/cohort/#read-the-results).

## Repeat Figure 8 with public data

This optional run compares 11 B-cell acute lymphoblastic leukemias and 25 acute myeloid leukemias from [GSE280090](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE280090). You need `curl`, `g++`, zlib development headers and 25 GB of free space.

```bash
bash example.sh --public
```

Open `GSE280090/figure8/` for the graphs and statistics. Of 147 factors, 24 differed before accounting for cell composition and 11 differed after adjustment. Eight appeared in both sets.

For EBF1, the measured B-ALL minus AML difference was −3.78 percentage points. The cell mixtures predicted −2.05, leaving a residual difference of −1.73. [Panel D](Fig8/composition/marker_cpg.py) shows measured CpG modification at the markers for 17 blood cell types in 16 study samples.

[Panel E](Fig8/composition/subtype.py) uses the 17 percentages shown by the dot colors to distinguish acute lymphoblastic leukemia (ALL) from acute myeloid leukemia (AML). We trained the network on public leukemia profiles. It classified 34 of 36 public profiles in five-fold cross-validation and all nine study cases correctly. [Panel F](Fig8/composition/explain_subtype.py) shows how each marker set contributed to the network score. Panel G tests each marker set on its own. Panel H compares five classifiers in both cohorts. We designed the test after seeing the study labels. This small retrospective comparison cannot tell whether a person has leukemia.

The public example above covers A–C. For D–H, see the [study workflow](run_settings/README.md#use-the-study-data) and [scoring instructions](run_settings/README.md#score-a-marker-table).

## Find a figure

| Main figure | Supplementary figure |
| --- | --- |
| [1. Copy number and tumor classification](Fig1/make_figure1.sh) | [1. DNA rearrangements](Supp1/make_supp1.sh) |
| [2. Genetic variants](Fig2/make_figure2.sh) | [2. Coverage and variant evidence](Supp2/make_supp2.sh) |
| [3. Lymphoma histology and variants](Fig3/make_figure3.sh) | [3. Training and model selection](Supp3/make_supp3.sh) |
| [4. Blood and brain cell composition](Fig4/make_figure4.sh) | [4. Cell detection accuracy](Supp4/make_supp4.sh) |
| [5. Methylation at transcription factor sites](Fig5/make_figure5.sh) | [5. Classification by data type](Supp5/make_supp5.sh) |
| [6. Tumor profiles and microscopy](Fig6/run_analysis.sh) | [6. Sequencing depth](Supp6/make_supp6.sh) |
| [7. Methylation patterns on individual reads](Fig7/run_analysis.sh) | [7. Chromatin domains](Supp7/make_supp7.sh) |
| [8. Leukemia methylation and cell composition](Fig8/make_figure8.sh) | [Graphical abstract](run_settings/paper_figures/graphical_abstract.py) |

## Reproduce the study

The complete figures require controlled study data. Patient records and reads are kept outside this repository.

[Study commands](run_settings/README.md) · [Check the scripts](verify.py) · [OncoTracer software](https://github.com/cfarkas/oncotracer)
