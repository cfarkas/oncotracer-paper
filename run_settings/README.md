# Study commands

[Run the simulated example](../README.md#quick-start) if you are new to OncoTracer. It uses a public reference and requires no patient records.

## Check a download

From the repository folder, run `python3 verify.py`. This checks file contents and syntax. It takes a few seconds and reads no patient data.

## Check the public results

Run `bash example.sh --public` from the repository folder. This downloads about 14 GB once. The script checks each download, reads the diagnoses and specimen types from the authors’ Table S11 and maps the CpG positions to GRCh38.

The paper compared 147 factors measured in both cohorts. The [input list](../analyses/external_methylomes/figure8_inputs.json) keeps these same factors. The command tests measured and residual methylation for each one, with 294 tests in total. A factor appears in the heatmap if either test passed a 5% false discovery rate. These comparisons describe groups. They cannot diagnose an individual patient.

## Read Figure 8

Subtract modification in nearby DNA from modification at the factor sites. Do this once using the reads (**measured**) and again using the fitted mixture of normal cell types (**expected**). The difference between those two answers is the **residual**.

| Panel | How to read it |
| --- | --- |
| A | The EBF1 example uses the same covered regions for both calculations. |
| B | The top strips mark diagnosis and study. A pale square is near the mean for that factor in that study. |
| C | The values here are uncentered. Zero means the reads agree with the prediction. |
| D | Each row groups CpGs by a reference cell type. The color shows mean modification. Larger dots indicate more measured CpGs. Rings mark each sample’s three largest EB50 estimates. The table compares acute lymphoblastic and acute myeloid leukemia in each cohort and jointly. |
| E | Each bar shows the fraction of measured CpGs in different genomic features. The heatmap shows average modification within each feature. Public rows average the samples in each group. |

Each state contributes its estimated DNA fraction times its reference difference. Those contributions sum to the expected value. The residual stays at sample level. A large contribution can simply reflect a common cell type. [Change the mixture in the interactive guide](https://cfarkas.github.io/oncotracer/cohort/#measured-expected-and-residual).

## Use the study data

Run the commands below from the prepared study folder. This folder includes the approved sequencing files, clinical tables, images, reference data and analysis environments. The study team keeps these files separately.

To generate D and E, use the EB50 reference, the Figure 5 CpG calls and RefSeq annotation, the Figure 7 public count files and the results from A–C. The script checks the GRCh38 annotation files and downloads the [ENCODE candidate enhancer registry](https://screen.wenglab.org/downloads) if needed. The reference labels group the marker regions. They cannot identify which cell produced an individual read.

```bash
Fig4/env/bin/python Fig8/composition/marker_cpg.py
Fig4/env/bin/python Fig8/composition/genomic_context.py
Fig4/env/bin/python Fig8/composition/context_contrasts.py
bash Fig8/make_figure8.sh
```

Open `Fig8/Figure_8_CpGs.html` locally to inspect marker sites or explore the genomic features in each sample. The [checks](../Fig8/composition/check.py) verify the dots, rings, feature totals and leukemia comparisons. Keep this viewer and the site counts with the study data.

To redraw one figure, use its folder name. Omit the name to redraw all figures.

```bash
python3 run_settings/paper_figures/rebuild_paper.py --render-only Fig8
```

To repeat the measurements, follow the steps for the figure you need. Several figures use the same results.

| Figure | Inputs | Run from the study folder |
| --- | --- | --- |
| 1 | OncoTracer reports and reference scores | `bash Fig1/make_figure1.sh --verify-only` |
| 2 | Variant calls and read evidence | `bash Fig2/make_figure2.sh` |
| 3 | Tissue sections, pathology and variants | `bash Fig3/make_figure3.sh --all` |
| 4 | Nanopore methylation calls and cell references | `bash Fig4/make_figure4.sh --full` |
| 5 | Methylation, binding sites and blood measurements | `bash Fig5/make_figure5.sh --recompute` |
| 6 | Copy number, microscopy and cell cultures | `bash Fig6/run_analysis.sh` then `bash Fig6/make_figure6.sh` |
| 7 | Study reads and external datasets | `bash Fig7/run_analysis.sh` then `python3 Fig7/scripts/update_public.py complete` |
| 8 | Figures 4, 5 and 7 and [public leukemia profiles](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE280090) | `bash Fig8/make_figure8.sh --analyze` |

Figure 1 reuses verified runs. See [the pipeline guide](https://cfarkas.github.io/oncotracer/) for sequencing analysis. Figure 7 in the paper uses the complete public series. To repeat the combined Figure 4 and 8 analysis with OncoTracer 8, use `bash run_settings/v8_release/reproduce_cohort.sh` in an environment with [OncoTracer installed](https://cfarkas.github.io/oncotracer/cohort/).

## Supplementary figures

| Figure | Run from the study folder |
| --- | --- |
| S1 | `bash Supp1/make_supp1.sh` |
| S2 | `bash Supp2/make_supp2.sh` |
| S3 and S4 | `bash Supp3/make_supp3.sh --supplement-only` after Figure 4 |
| S5 | `bash Supp5/make_supp5.sh --recompute` |
| S6 | `bash Supp6/make_supp6.sh` after Figure 5 |
| S7 | Run `bash Supp7/make_supp7.sh` with each option in turn, `--domains`, `--external`, `--blood` and `--positions`. |

[Clinical associations](../analyses/clinical_associations/) · [Model calibration](../analyses/eb50_calibration/) · [External data](../analyses/external_methylomes/) · [Sequencing depth](../analyses/depth_benchmark/) · [Regulatory regions](../analyses/regulatory_context/)

## Read the example

The example changes the proportion of cell types while keeping their reference methylation fixed. Compare `demo/inputs/known_fractions.tsv` with `demo/results/fractions.tsv`. Estimation error can leave differences after adjustment. A residual alone cannot identify malignant cells or establish that a transcription factor bound to DNA.
