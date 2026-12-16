# OncoTracer study analyses

This private repository contains the analysis and figure code for the low-pass whole-genome sequencing study. The sequencing pipeline is maintained separately in [OncoTracer](https://github.com/cfarkas/oncotracer).

## Check the source

Use Python 3.12 and Bash. The first command checks every indexed file against its SHA-256 digest and parses the Python and shell programs. The second builds the projection utility with a C++17 compiler and HTSlib and tests it on synthetic alignments. The third checks archive selection on synthetic libraries. The fourth verifies FASTQ header replacement and checks receipt handling. It requires pigz. Set `HTSLIB_PREFIX` when the library and samtools use different prefixes.

```sh
python3 verify.py
python3 run_settings/data_release/test_projection.py
python3 run_settings/data_release/test_archive_review.py
python3 run_settings/data_release/test_pseudonyms.py
```

## Find an analysis

| Location | Analysis |
| --- | --- |
| Fig1 | Library selection, coverage, copy number and classifier scores |
| Fig2 and Fig3 | Variant evidence and histology |
| Fig4 | Methylation references, deconvolution, blood and CNS models |
| Fig5 and Fig6 | Regulatory regions, case studies and microscopy |
| Fig7 | Additional same-read methylation analysis, separate from the six-figure manuscript |
| Supp1 through Supp6 | Supplementary analyses and rendering. Supplementary Figure 4 shares code with Supplementary Figure 3. |
| analyses | Clinical comparisons, depth tests, calibration and external data |
| run_settings/paper_figures and papers/scripts | Figures, supplementary tables and journal layouts |
| run_settings/data_release | Local inventory, integrity checks and processed derivatives |

## Reproduction with restricted inputs

The [source index](sources.tsv) marks programs containing site-specific settings. The data custodian holds the opaque substitutions separately. A protected build restores these values and checks the resulting code against the original digests.

```sh
python3 verify.py --bindings "$PRIVATE_SETTINGS" --dest "$NEW_PRIVATE_BUILD"
```

Use a new directory outside this checkout. It contains restored code only. The analysis also requires the controlled inputs, reference atlases, model weights, software environments and original project layout. Copying the code alone cannot reproduce clinical results. The figure entry points run from the study root. Each `FigN/make_figureN.sh` uses the corresponding analysis inputs. Run `bash Fig5/make_figure5.sh --check` or `bash Fig6/make_figure6.sh --check` for the corresponding result checks. Consult the local study guide for individual rebuild options.

The snapshot excludes clinical intake, participant registries, transfer credentials, email tooling, archived run copies, third-party environments and generated data. Keep keys, identifiers, reads, results and all linkable metadata in controlled storage. No data release or secondary-use permission is granted here.

## Archive preparation

Run the archive scripts only from the protected study workspace. The library inventory links analytical alignments to original acquisition files. The review lists exclude cell-free material and distinguish paired FASTQs, nanopore FASTQs and the corresponding instrument signal. The scripts retain original files in place. The review lists use coded library and specimen aliases and remain on hold. Completing a checksum or a projection does not authorize release.

The full-study EGA draft uses the original inventory, including separate file roles for raw signals, failed reads and instrument BAMs. The smaller cellular analysis and full study have different scopes. The following programs run in the protected workspace.

| Program | Function |
| --- | --- |
| `pseudonyms.py` | Rebuild identifiers in flagged nanopore FASTQs and verify every sequence and quality string. These copies contain sensitive donor sequences. |
| `ega_metadata.py` | Check specimen and acquisition links and prepare local review worksheets. Uses openpyxl, PyArrow, jsonschema and PyYAML. |
| `ega_encrypt.py` | Encrypt original files locally using Crypt4GH and the verified EGA ingestion key. Pass `--check-only` to validate the key, inventory and a synthetic round trip. |
| `ega_check.py` | Check encrypted file receipts against the original inventory. |

The local scripts have no upload step. Follow the [EGA guide](https://ega-archive.org/submission/quickguide/) for current registration, encryption and dataset requirements.

## Processed reads

The projection program builds new, reference-only BAMs for local review. It retains primary autosomal alignments at mapping quality 20 or greater and excludes unmapped, secondary, duplicate, QC-failed and supplementary records. The projected sequence starts at the alignment's left coordinate and spans the count of aligned bases. It contains no donor base calls. Gaps are collapsed and original qualities, strand, pairing, names and auxiliary fields are removed. Use the separate 100 kb table for coverage at the original positions. ONT methylation tracks summarize classifications in 1 kb bins with at least five confident calls.

These products preserve potentially identifying coverage or epigenetic information. They are processed derivatives, unsuitable for calling variants or representing raw reads. They remain subject to review. See [NCBI SRA guidance](https://www.ncbi.nlm.nih.gov/sra/docs/submitdbgap/) and the [EGA submission guide](https://ega-archive.org/submission/quickguide/).
