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
| E | Each sample gives the network 17 percentages, one for each dot color in its column. Curves track training and validation loss in the public data. The study plot shows one mean score per case and the range across five fits. |
| F | Red cells in the SHAP heatmap lower the ALL score and blue cells raise it. Bars rank the marker sets by their mean absolute contribution. |
| G | Each row tests one marker set on its own. The dots show balanced accuracy and macro F1 in each cohort. |
| H | Compare five classifiers side by side. The left table shows five-fold validation in GSE280090. The right table shows the nine study cases. |

Each state contributes its estimated DNA fraction times its reference difference. Those contributions sum to the expected value. The residual stays at sample level. A large contribution can simply reflect a common cell type. [Change the mixture in the interactive guide](https://cfarkas.github.io/oncotracer/cohort/#measured-expected-and-residual).

## Use the study data

Run the commands below from the prepared study folder. This folder includes the approved sequencing files, clinical tables, images, reference data and analysis environments. The study team keeps these files separately.

To generate D–H, use the EB50 reference, the Figure 5 CpG calls and read cache, RefSeq annotation, the Figure 7 public count files and the results from A–C. The script checks the GRCh38 annotation files and downloads the [ENCODE candidate enhancer registry](https://screen.wenglab.org/downloads) if needed. The reference labels group the marker regions. They cannot identify which cell produced an individual read.

```bash
Fig4/env/bin/python Fig8/composition/marker_cpg.py
Fig4/env/bin/python Fig8/composition/genomic_context.py
Fig4/env/bin/python Fig8/composition/context_contrasts.py
Fig4/env/bin/python Fig8/composition/linked_cpg.py
Fig4/env/bin/python Fig8/composition/subtype.py
Fig4/env/bin/python Fig8/composition/explain_subtype.py
Fig4/env/bin/python Fig8/composition/subtype_sensitivity.py
bash Fig8/make_figure8.sh
```

The [network](../Fig8/composition/subtype.py) trains on 25 AML and 11 B-lineage ALL profiles from GSE280090. We reserved each public profile once for validation, then fitted all 36 to score nine study cases. Each single-set model uses the same public folds. Balanced accuracy averages the two class recalls and macro F1 averages their F1 scores. The seven controls in panel D were outside the two-class test. The remaining tests compare missing CpGs and [same-read CpG pairs](../Fig8/composition/linked_cpg.py). Only the study reads preserve the pairs, so we evaluated them separately by holding out one study case at a time.

Open the Figure 8 workbook for predictions, training curves and the effect of omitting each marker set. The F SHAP sheet gives 17 signed contributions per case. Add them to the baseline once to recover the ALL score. These values describe the fitted model. They cannot establish which cells carry a mutation. The [checks](../Fig8/composition/check.py) verify the plotted values and score reconstruction. Keep the workbook, site counts and `Fig8/Figure_8_CpGs.html` with the study data.

## Score a marker table

After the study run, the public training fit is in `Fig8/work/subtype/network.npz`. The repository contains the code to make the weights. Use a tab-separated table with columns `sample`, `state` and `modified_pct`. Give all 17 EB50 marker sets for each known leukemia case. Use the mean modification percentage across measured CpGs on a 0–100 scale, as in D. With NumPy and pandas installed, run

```bash
python3 Fig8/composition/score_subtype.py markers.tsv > scores.tsv
```

Scores of 0.5 or above select ALL. Lower scores select AML. Scores do not measure clinical risk. This research classifier cannot distinguish leukemia from healthy blood.

## Redraw a figure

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

### Shared analyses

* **Figure 4 and S3–S4** use the same blood and brain estimates. Run Figure 4 once to build all three. The [blood models](../Fig4/blood_strategies/) estimate the fractions of 17 reference cell states. The [brain analysis](../Fig4/cns_fine/analyze.py) fits two brain atlases. The [mixture benchmark](../Fig4/constrained_benchmark/benchmark.py) checks each method against known proportions.
* **Figure 7** pools four sequencing runs from the same four public tumors. For the published version use `python3 Fig7/scripts/update_public.py complete`. To redraw it from the saved tables, run `FIG7_OUTPUT=Fig7/updates/complete bash Fig7/make_figure7.sh`.
* **Figure 8** uses the [cell fractions and marker sites](../Fig8/composition/) to estimate how much of the measured signal the cell mixture can explain. The [study command](../Fig8/make_figure8.sh) also runs the subtype comparison and writes the source workbook.

### Where the binding regions come from

Figures 7 and 8 use experimental ChIP-seq peaks from Cistrome DB distributed with [SCRIPro](https://doi.org/10.1093/bioinformatics/btae466). [The reference builder](../Fig7/scripts/atlas.py) excludes predicted motif tracks and keeps 1 kb windows supported by at least two tracks for the same factor. It removes windows used for cell fraction estimation.

[OncoTracer reference v1](https://doi.org/10.5281/zenodo.25469261) stores the resulting window assignments and flanks for 157 factors in the blood analysis. It contains neither the original tracks nor SCRIPro software. You can run the cohort analysis without installing SCRIPro. Rebuilding the reference from the original experiments requires the SCRIPro human reference.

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
