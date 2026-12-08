# Compartmentalized immune checkpoints separating Epstein-Barr virus from multiple sclerosis

Amir Asiaee<sup>1,2,*</sup>, Simon A. Mallal<sup>3,4,*</sup>, Belinda Kaskow<sup>5,6,7</sup>, Elizabeth J. Phillips<sup>3,4</sup>, and Allan G. Kermode<sup>5,6,7</sup>

<sup>1</sup>Department of Biostatistics, Vanderbilt University Medical Center, Nashville, TN, USA (`amir.asiaeetaheri@vumc.org`)  
<sup>2</sup>Department of Biomedical Informatics, Vanderbilt University Medical Center, Nashville, TN, USA  
<sup>3</sup>Department of Medicine, Division of Infectious Diseases, and Center for Drug Safety and Immunology, Vanderbilt University Medical Center, Nashville, TN, USA (`s.mallal@vanderbilt.edu`)  
<sup>4</sup>Institute for Immunology and Infectious Diseases, Murdoch University, Perth, Western Australia, Australia  
<sup>5</sup>Perron Institute for Neurological and Translational Science, Nedlands, Western Australia, Australia  
<sup>6</sup>Personalised Medicine Centre, Murdoch University, Perth, Western Australia, Australia  
<sup>7</sup>Medical School, School of Biomedical Sciences, The University of Western Australia, Perth, Western Australia, Australia

[Open the collaborator index](notebooks/00_index.html) to explore the data without installing software. The five numbered reports trace individual records, explain denominators and show the code that produces the estimates. Each HTML report embeds its images and styling. Keep the directory tree together for links between reports and figures.

## Reproduce the analysis

From this directory, create the environment and run the chain.

```bash
conda env create -f environment.yml
conda activate ms-compartments
./run_all.sh
```

`make all` runs the same sequence. `make check-data`, `make rmd` and `make test` run the individual stages. The runner limits numerical libraries to one thread, disables Python bytecode and runs pytest with its cache disabled. To use an existing Python environment, install `requirements.txt`, provide R with rmarkdown, knitr, reticulate, ggplot2 and jsonlite, and make Pandoc available to rmarkdown. Set `RETICULATE_PYTHON` to that environment's Python if needed. The supplied figures are the eight manuscript PDFs. Their checksums are recorded in `figures/sha256.json`.

| Run order | Question | Output under `results/derived/` |
|---|---|---|
| [01](notebooks/01_data_exploration_and_qc.html) | What do rows represent and where are measurements missing? | `step01_qc_summary.tsv` |
| [02](notebooks/02_peripheral_bcell_licensing_eda.html) | How do B-cell expression and prediction change by platform, clinical state and subset? | `step02_bcell_contrasts.tsv` |
| [03](notebooks/03_blood_to_csf_tcell_and_niche_eda.html) | Which T-cell and myeloid differences survive depth and denominator checks? | `step03_csf_niche_contrasts.tsv` |
| [04](notebooks/04_tcr_splitread_crossfit_and_hla_bounds.html) | How much receptor enrichment persists with held-out blood and with different EBV stimuli? | `step04_tcr_contrasts.tsv` |
| [05](notebooks/05_hla_serology_and_verification.html) | How do class-specific allele associations vary by antibody and allele deletion? | `step05_verification_receipt.json` |
| [00](notebooks/00_index.html) | How do the five biological questions fit together? | Reads the final receipt |

The default locations are `data/`, `results/` and `figures/`. The runner resolves relative overrides from your working directory. Set `MSC_DATA_DIR`, `MSC_RESULTS_DIR`, or `MSC_FIG_DIR` to redirect them. The shorter aliases `DATA_DIR`, `RESULTS_DIR` and `FIG_DIR` also work. For one notebook, run `Rscript scripts/render.R notebooks/01_data_exploration_and_qc.Rmd` from this directory. Later notebooks require their predecessors' outputs.

## Inputs and checks

Seven compact tables contain the study measurements and frozen reference ledger. Report 01 gives their schemas, missing-field counts and example records. The donor, library, allele and reciprocal-split measurements are sufficient to rerun inference offline. The starting points include normalized RNA features, anonymous donor-local clone counts, published allele summary effects and keyed split counts. The two moderated single-gene controls reuse the deposited genome-wide variance calibration. The held-out prediction analysis starts with the supplied out-of-fold scores and checks its null distribution by refitting.

The final check matches all 853 frozen ledger rows by test ID and compares effects, intervals, p-values and sample sizes. The receipt records full-precision values for the 25 highlighted results and separate estimates and intervals for each cohort in the two anatomical conjunctions. It also checks the 18 depth-adjusted niche estimates, their intervals and their p-values. The absolute tolerance is 0.0001, with zero relative tolerance. Seventeen descriptive rows have no p-value, and three library-level diagnostics are outside the donor/allele testing family. The pooled Benjamini–Hochberg adjustment takes the remaining 833 recomputed p-values. Of those, 136 have an adjusted value strictly below 0.05. Many tests share donors, stimuli or alleles, so the hit count includes related comparisons. Original-family adjustments retain their historical test families. The FinnGen working nested-F test and family-jackknife interval use different uncertainty assumptions. Report 05 displays both. Open [the receipt](results/derived/step05_verification_receipt.json) for full-precision values.

### Two Table 2 footnotes

For ten re-called Münster CD8 pairs, the donor measurements give +0.660 with a 95% interval of [0.501, 0.818]. Footnote a and the Results text print [0.557, 0.763]. For CD4 in the same ten donors, the interval is [0.228, 0.419] around +0.324. The Results text prints [0.253, 0.394]. The CD8 p-value of 0.000488 in footnote a describes the twelve UCSF MS/CIS pairs. The case-only test has no corresponding row for its printed pooled q-value of 0.00560 in the released ledger. The two-cohort conjunction uses 16 UCSF pairs and six Münster author-QC pairs (p = 0.03125, pooled q = 0.104125).

The rarefied CD4 changes of +0.0323 Gini and +5.44 percentage points in expanded-cell share are paired CSF-minus-blood shifts in 13 people with MS/CIS. Report 03 shows the 13-case versus five-control comparison alongside them. In the subset linked to expression data, the 11-case versus four-control Gini difference is +0.0178 [−0.0274, +0.0631]. The difference in expanded share is +3.20 percentage points [−3.13, +9.53]. Footnote b prints [0.0080, 0.0566] for Gini and [1.56, 9.33] percentage points for expanded share in this comparison. [Donor-level comparisons](notebooks/03_blood_to_csf_tcell_and_niche_eda.html)

## Public source files

```bash
python3 -B scripts/00_download_public_data.py --data-dir ./data --check-only
python3 -B scripts/00_download_public_data.py --download-raw
```

The second command lists 43 GEO, Zenodo and FinnGen objects, their sizes and URLs. To fetch them, choose a large external volume and run the following command with its destination set. Each completed download is checksum-verified before being installed. The raw-source collection can be much larger than this deposit.

```bash
AUTO_DOWNLOAD_PUBLIC_DATA=1 python3 -B scripts/00_download_public_data.py --download-raw --raw-dir "${MSC_RAW_DIR:?Set MSC_RAW_DIR to a large external volume}"
```

The catalog records the pinned public objects from the acquisition audit. The input manifest records upstream file or script hashes for each table. The compact TCR analysis starts after read partitioning, receptor calling and the reference search. Report 04 recomputes the donor contrasts and checks the restrictions of the five published matches. Additional study accessions and the relationship between assays are in the [dataset dictionary](notebooks/00_index.html). The MIT license covers the analysis software. Source datasets retain their providers' terms.

