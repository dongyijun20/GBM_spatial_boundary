# GBM spatial boundary · snRNA annotation and HD40 N6

The `annotation` branch contains the [snRNA-seq annotation workflow](#single-nucleus-annotation), the export of its three-level training reference and the Visium HD workflow. For HD cells, start with the steps below.

**N6 assigns each native 2 µm bin to the nearest nuclear region strictly within 6 µm.** The release uses StarDist-B at a fixed score threshold of 0.40 and reruns annotation on the resulting raw counts. The version string is `HD40_N6_v1_StarDistB_P040_N6_QC50`.

This workflow links tissue images to gene expression in glioblastoma (GBM). It builds a cell-by-gene count matrix from a registered H&E image and raw 2 µm Visium HD bins, then annotates cells using a labeled single-nucleus RNA sequencing (snRNA-seq) reference. If you already have a compatible count matrix, start at [step 3](#3-annotate-cells).

| Step | Program | Output |
| --- | --- | --- |
| 1. Segment nuclei | [segmentation.py](scripts/segmentation.py) | Nuclear polygons, detection scores and IDs in the original image |
| 2. Assign RNA and filter cells | [counts.py](scripts/counts.py) | Sparse UMI counts with matching cell and gene tables |
| 3. Annotate cells | [annotation.py](scripts/annotation.py) and [annotation_rules.py](scripts/annotation_rules.py) | Three levels of labels, score margins and a recommended reporting level |
| 4. Recalculate evidence | [evidence.py](scripts/evidence.py) | Chromosome-arm scores, paired classifier flags and H&E vessel checks at the new RNA centroids |
| 5. Refine myeloid subtypes | [myeloid.py](scripts/myeloid.py) | Predictions for 12 myeloid subtypes and leave-one-donor-out checks |
| 6. Export the paired comparison | [release.py](scripts/release.py) | Main annotations in matrix order and a separate sensitivity table |

This repository covers nuclear segmentation, raw counts and cell annotation with frozen N6 and My12c references. Packaging the full H5AD, the destriped sensitivity layer and downstream spatial models are outside this code release. Supply your own images, counts, reference nuclei and independent validation evidence as needed. The repository excludes patient data, trained cohort models and historical calibration tables. Predictions depend on the reference and calibration you use. Validate them independently before reporting results.

Nuclear polygons describe the extent of each nucleus. They do not define cell membranes. The label `Malignant` denotes an expression-based malignant cell call. It cannot establish clonal identity on its own.

## Install and test

Run the commands from the repository root. Use separate Python 3.11 environments for segmentation and RNA analysis to keep the PyTorch and NumPy dependencies compatible. The two environments exchange files. The tests use synthetic inputs and require no images or pretrained weights.

**Segmentation environment** (step 1)

```bash
python3.11 -m venv .venv/seg
.venv/seg/bin/python -m pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cpu
.venv/seg/bin/python -m pip install -r requirements-segmentation.txt
.venv/seg/bin/python -m unittest discover -s tests -p 'test_segmentation.py' -v
```

**RNA environment** (snRNA and steps 2–6)

```bash
python3.11 -m venv .venv/rna
.venv/rna/bin/python -m pip install -r requirements-annotation.txt
.venv/rna/bin/python -m unittest discover -s tests -p 'test_[acemr]*.py' -v
.venv/rna/bin/python -m unittest discover -s tests -p 'test_snrna*.py' -v
```

Choose a new output path for each run. If you start at step 3, create the parent directory for the output file first. The scripts stop if the target file or directory already exists.

## Single-nucleus annotation

Run this section to rebuild the per-nucleus labels used for the HD reference. If you already have reviewed v29 labels, skip to [exporting the training reference](#export-the-training-reference).

The scripts replay the study's decisions from private checkpoints. They require existing atlas fits, prior labels, evidence tables and reviewed masks. They do not generate these inputs from FASTQ files. Re-estimate those inputs and review the candidate regions independently for any new cohort. The release contains no trained weights, expression matrices or nucleus IDs.

### Rebuild the labels

Use the RNA environment above. Set `root` to the private checkpoint directory and supply a fresh output directory. The optional `--predict` path also requires `anndata` (tested with 0.12.19).

```bash
set -e
py=.venv/rna/bin/python
root=inputs/checkpoints
mkdir -p outputs/nuclei
"$py" scripts/snrna_baseline.py --inputs "$root" --output outputs/nuclei/baseline.tsv
"$py" scripts/snrna.py --inputs "$root" --baseline outputs/nuclei/baseline.tsv \
  --invalid-scrublet "${FAILED_LIBRARY:?set the failed library ID}" --output outputs/nuclei/v29.tsv
```

Set `FAILED_LIBRARY` to the private sample key with the invalid Scrublet threshold before running the second command. Omit the option when all thresholds are valid. The exception suppresses only that library's binary Scrublet call. Joint high scores still exclude a nucleus.

| Stage | Method | Private inputs relative to `root` |
| --- | --- | --- |
| Baseline | [snrna_baseline.py](scripts/snrna_baseline.py) combines raw and SoupX logistic regression votes, joint mappings, marker evidence and prior calls. Malignant state selection precedes subtype selection. | `snrna_opc_v4/reference/hierarchy.tsv`, `snrna_paired_v15/release/metadata.tsv`, `snrna_recheck_v17/restore/tables/` and the `branches`, `cnv`, `joint` and `states` checkpoints under `snrna_release_v18/` |
| Oligodendrocyte review | [snrna_oligo.py](scripts/snrna_oligo.py) tests lineage agreement and the donor-held-out RNA and scVI neighbourhoods. | `snrna_diagnosis_v19/lineage/evidence.tsv.gz` and the `oligo`, `scVI` and `RNA` tables under `snrna_adjudication_v21/` |
| Strict QC | [snrna.py](scripts/snrna.py) filters low counts, mitochondrial outliers, low complexity and doublets within each library. | `snrna_release_v18/branches/input/cells.tsv.gz` and `snrna_release_v18/release/hierarchy.tsv` |
| Lineage review | [snrna_rules.py](scripts/snrna_rules.py) evaluates concordant RNA and chromosome-arm evidence, then checks selected astrocyte and OPC candidates with matched controls. | `snrna_strict_v23/{cnv,astro,opc,qc}/` and `snrna_relaxed_v24/{extract,validation}/` |
| Final labels | Apply the reviewed v27 island exclusion by `cell_id`, then standardize the broad name to `Malignant`. | `snrna_review_v27/extract/position/mapped.tsv` or a private `--exclude` TSV with a unique `cell_id` column |

Add `--predict` to the baseline command to recompute logistic regression and module scores from each library's raw and SoupX singlet H5ADs. This uses the frozen `snrna_atlas_v9` model and feature order, the library folders under `snrna_qc_v1` or `snrna_paired_v15`, and the target and control sets under `snrna_release_v18/states/branches/scores`. Without this flag the script reads the corresponding precomputed votes and scores. To start after oligodendrocyte review, replace `--baseline` and its argument with `--reviewed "$root/snrna_adjudication_v21/release/metadata.tsv"`.

The final TSV has one row per retained `cell_id`, with `patient`, `sample`, `site`, `n_umi_soupx` and the three per-nucleus labels `cell_type`, `gbmspace_coarse` and `cell_subtype`. Use those three labels for analysis. The atlas display groups `figure_class` and `figure_type` can differ from a nucleus's own identity.

### Export the training reference

[snrna_reference.py](scripts/snrna_reference.py) joins v29 labels to the v23 SoupX CSR matrix by nucleus ID. It checks full-gene UMI totals before extracting the ordered gene panel. Supply a TSV with `gene_id` and `gene_symbol` (or `ensembl` and `gene`). Include the held-out markers in this file. Step 3 removes them during fitting.

```bash
"$py" scripts/snrna_reference.py --metadata outputs/nuclei/v29.tsv \
  --h5ad "$root/snrna_strict_v23/snRNA_v23.h5ad" \
  --panel inputs/panel.tsv --output outputs/nuclei/reference
```

The directory contains `counts.npz`, `cells.tsv` and `genes.tsv` for an independent fit with `annotation.py --reference outputs/nuclei/reference`. Use training rows only. To hold out donors, subset the metadata before export. Each exported row has `house=1`. The frozen N6 workflow also used an external atlas and calibrated models, which require the separate inputs in step 3.

## 1. Segment nuclei

Extract `weights_best.h5` from the [StarDist 2D_versatile_he model archive](https://github.com/stardist/stardist-models/releases/download/v0.1/python_2D_versatile_he.zip) into `inputs/`. Use a full-resolution, three-channel `uint8` RGB TIFF in its original orientation. Run once per capture area.

```bash
.venv/seg/bin/python scripts/segmentation.py --image inputs/he.tif \
  --weights inputs/weights_best.h5 --output outputs/nuclei.npz
```

The script verifies the SHA-256 checksum of the weights and runs inference on the CPU with PyTorch. It scales intensities using the 5th and 90th percentiles pooled over all pixels and channels, without clipping. Each tile has a 1,024 × 1,024 pixel core and a 128-pixel margin. The script applies non-maximum suppression (threshold 0.30) within and across tiles to candidates scoring above 0.10. It assigns IDs in image order before retaining only scores **strictly greater than 0.40**.

The NPZ file contains `xy` (32 polygon vertices per nucleus), `point` (detection anchor), `prob` (score) and `nucleus_id` (one-based ID within a capture, with possible gaps). Coordinates are in original image pixels, in (x, y) order.

## 2. Assign RNA and filter cells

Prepare two tab-separated tables with headers. The filenames, pixel size and frame dimensions below are examples. Use the actual pixel calibration and coordinates from your image registration.

**`inputs/captures.tsv`** has one row per capture area in the intended order of the combined matrix. Paths are relative to the directory containing this table.

```tsv
capture	um_per_pixel	nuclei	matrix	feature_slice	positions	frames
demo	0.5	../outputs/nuclei.npz	square_002um_raw_feature_bc_matrix.h5	feature_slice.h5	square_002um_tissue_positions.parquet	frames.tsv
```

**`frames.tsv`** has one row per tissue strip in a capture. Specify rectangles in full-resolution image pixels. Include the left and top edges and exclude the right and bottom edges. Use the same de-identified `patient_id` for all strips from one donor. For a whole image, supply one frame covering the image.

```tsv
strip	patient_id	specimen	use_paired_reference	left	top	right	bottom
field-a	donor-a	sample-a	0	0	0	22000	22000
```

```bash
.venv/rna/bin/python scripts/counts.py --captures inputs/captures.tsv --output outputs/query
```

The raw HDF5 matrix must cover the complete square 2 µm grid in row-major order, including empty bins. Barcodes follow the pattern `s_002um_00000_00000-1`. The script checks barcodes against array coordinates, reads full-resolution positions from the Parquet file and uses the `masks/filtered` tissue mask in `feature_slice.h5`. Use the same gene order and frame metadata columns across captures.

Set `use_paired_reference` to 1 for a matched model or 0 for the pooled model on each strip. If this column is absent, the workflow uses the matched model whenever available. Keep the same donor ID even when two strips use different reference routes. Include `specimen` for the complete step 6 export.

Each tissue bin contributes to the closest nuclear region if its center is **strictly less than 6 µm** from that region. Several nuclei can be within range. The closest outline wins, with strict interiors taking priority over boundaries. The script discards bins inside multiple nuclei and ties where the two best squared distances differ by less than 1e−10 µm². Assignment spans the entire capture, so nuclei outside a frame still compete for bins. The script then selects nuclei whose polygon centroids fall within a frame. Each retained cell must pass three filters.

- At least 50 UMIs
- At least 30 detected genes
- At most 20% of UMIs from genes with symbols starting with `MT-`

The output directory `outputs/query/` contains the three files used in step 3. In `cells.tsv`, `nucleus_x_px` and `nucleus_y_px` locate the polygon centroid in the image. `centroid_x_um` and `centroid_y_um` give the mean position of all assigned bin centers, including zero-count bins, in the capture grid. Each capture has its own coordinate system. Rows are sorted by strip within each capture, preserving the original nucleus order within each strip. Combine versions using both the version and `cell_uid` because counts can change for the same nucleus. Allow memory for one full sparse capture matrix and the accumulated cell-level results.

## 3. Annotate cells

Prepare the query in the following layout. Use a single stable `patient_id` per donor for model selection and whole-donor holdout.

| File | Contents |
| --- | --- |
| `counts.npz` | A SciPy CSR matrix of nonnegative integer UMI counts, with cells in rows and genes in columns |
| `cells.tsv` | One row per matrix row, with a unique `cell_uid` |
| `genes.tsv` | One row per matrix column, with a unique `gene_id` and its `gene_symbol` |

### Replay frozen references

The delivery used a fixed 3,142-gene panel. The script aligns gene IDs, takes square roots of raw counts, normalizes each row to unit L2 norm and multiplies by 8. Cells with fewer than five detected model genes receive `Unclassified`. Changing bin assignment changes the query, while the reference coefficients stay fixed.

Prepare `references/joint/models.tsv` with the columns `role`, `patient_id`, `file` and `personal_weight`.

- Supply one `pooled`, one `v29` and one `space` row with blank donor and weight fields.
- Supply `personal`, `omit` and `v29_personal` rows per matched donor. Put the frozen mixing weight on the `personal` row. Exclude the entire donor from the `omit` model.
- Place the named NPZs in the same directory. Use [save_model](scripts/annotation.py) to export a trusted fitted hierarchy with its ordered feature IDs, training donors, node labels, class counts, coefficients and intercepts. Apply the frozen platform shift to the conditional v29 intercepts before export. The loader checks feature order and donor inclusion and reads only array data.

Run the commands for steps 3–6 in the same Bash session. Start with unrevised calls.

```bash
set -e
py=.venv/rna/bin/python
query=outputs/query
joint=references/joint
"$py" scripts/annotation.py --query "$query" --frozen "$joint" --output outputs/initial.tsv
```

## 4. Recalculate evidence and revise calls

Use the initial `stable_broad` calls to calibrate arm scores within each strip by depth and spatial fold. Reproject vessel evidence at the new RNA centroids. Recompute these inputs whenever the assignment or paired reference route changes.

| File in `references/evidence/` | Contents |
| --- | --- |
| `genes.tsv.gz`, `standard.tsv` | Held-out `gene_ids` and `arm`, plus per-arm `mu`, `loc` and `sd` |
| `template.tsv`, `validation.tsv` | One template row per `patient` with an ordered column per arm, plus a separate `patient` and `auc` table |
| `masks.tsv` | One `strip` and relative NPZ `path` per strip. Each file contains the µm-to-pixel transform `matrix` and `offset`, crop origin `lo`, pixel size `um`, binary masks `primary_mask` and `secondary_mask`, and edge arrays `near` and `secondary` on the fourfold downsampled image |
| `pairs.npz` or `paired.tsv` | The four binary classifiers per donor use `patient`, `pair`, `coef`, `intercept`, `hi`, `lo`, `ok` and `genes`. Alternatively provide `cell_uid` and the seven [paired flags](scripts/evidence.py) for every directly classified, paired cell |

```bash
"$py" scripts/evidence.py --query "$query" --initial outputs/initial.tsv \
  --frozen "$joint" --reference references/evidence --output outputs/evidence.tsv
"$py" scripts/annotation.py --query "$query" --frozen "$joint" \
  --evidence outputs/evidence.tsv --checks references/checks.tsv --output outputs/calls.tsv
```

The frozen models recompute both independent label sets. Pass one evidence row per `cell_uid` and preserve the `reference_used_paired` field. Use `primary_lt_half_raw=0` for raw counts.

- `--checks references/checks.tsv` requires `--evidence`. Provide one row per `level` and `label`, using the three hierarchy column names as levels. Supply `n_in`, `donors_in`, `f1_in`, `n_space`, `donors_space` and `f1_space` from held-out nuclei matched for depth. A class passes a source check with at least 50 nuclei, at least three donors and F1 ≥ 0.50. The workflow requires checks at all three levels in the study cohort for subtype reporting. Nonmalignant calls also require public reference checks, and malignant cell calls require a donor match.

To enable label revision, supply `cnv_status` together with every binary column in [`FLAGS`](scripts/annotation_rules.py). These fields capture external chromosome-arm evidence, paired classifier calls and H&E vessel masks. The query must include all seven genes in `MARKERS`. Expression calls with `cnv_status` set to `ok` require a matched donor. If measurements are missing, omit the entire revision block. Filling missing measurements with zeros would treat them as negative findings.

### Interpret the output

Join predictions to the query by `cell_uid`. **Without independent evidence, every cell stays at `review`**, even after myeloid refinement. The output keeps provisional predictions so that cells with limited evidence remain in the denominator when estimating cell fractions.

| `recommended_resolution` | How to use the call |
| --- | --- |
| `review` | Inspect the prediction before reporting a label. |
| `broad` | Report the broad cell class only. |
| `subtype` | Use the supported label in `reportable_subtype`. |

`mal_score` is the model score for the malignant cell class before any label revision. It is blank when the model cannot score that class against an alternative.

## 5. Refine myeloid subtypes

```bash
myeloid=(--query "$query" --frozen references/myeloid \
  --programs references/program_genes.tsv --hierarchy references/subtypes.tsv)
"$py" scripts/myeloid.py "${myeloid[@]}" --calls outputs/calls.tsv --output outputs/main.tsv
```

The N6 workflow keeps broad calls fixed and updates only `Myeloid` cells. Use the original platform offsets, depth-matched checks and whole-donor holdout models.

- `references/myeloid/linear.npz` and each `omit/<fold>/linear.npz` contain `genes`, `classes`, `coef`, `intercept` and `offset`. Include a `manifest.json` per fold with the `omitted` donor and `verified_training` set to true.
- `eligibility.tsv` has one row per `label` and `source` (inhouse and space), with `n`, `donors` and `f1`.
- `program_genes.tsv` uses `score`, `ensembl` and `used` for IFN, Inflammatory, Proliferation and Angiogenesis. Scores use all raw UMIs as the denominator. `subtypes.tsv` provides `cell_subtype` and `space_reference_n`. Supply both tables for step 6.

`my12_shift` is the corrected prediction. A named subtype enters `reportable_subtype` only when the broad class is supported, at least 25 model genes are detected, the corrected margin is at least 0.10, and the call agrees with both the uncorrected prediction (`my12_raw`) and the corrected donor-held-out prediction (`my12_omit_shift`). The subtype must also pass depth-matched validation in both reference sources. `Ambiguous (TAMs)` remains a separate reference category.

## 6. Export the main and paired sensitivity tables

Use the same query with `--force-paired` to evaluate strips that originally used pooled inference despite having a matched reference. Keep the evidence for each route separate. The export checks cell IDs, matrix row order and unchanged calls outside the sensitivity subset.

```bash
"$py" scripts/annotation.py --query "$query" --frozen "$joint" --force-paired \
  --output outputs/paired_initial.tsv
"$py" scripts/evidence.py --query "$query" --initial outputs/paired_initial.tsv \
  --frozen "$joint" --reference references/evidence --output outputs/paired_evidence.tsv
"$py" scripts/annotation.py --query "$query" --frozen "$joint" --force-paired \
  --evidence outputs/paired_evidence.tsv --checks references/checks.tsv --output outputs/paired_calls.tsv
"$py" scripts/myeloid.py "${myeloid[@]}" --calls outputs/paired_calls.tsv --output outputs/paired.tsv
"$py" scripts/release.py --primary outputs/main.tsv --paired outputs/paired.tsv \
  --paired-prefix p8_paired_ --output outputs/release
```

The main table `02_Annotations.tsv` retains the original calls. Four diagnostic columns show the paired joint predictions before My12c refinement. The example preserves the historical header prefix. The 83-column `02b_paired.tsv` includes the refined paired results, the prior `paired_joint_subtype` and the original `primary_*` values. These are alternate predictions for the same cells.

## Optional training on a new reference

Use `--reference` instead of `--frozen` for a new fit. A new model can yield different predictions. The reference directory uses the same three files as the query.

The reference defines the gene panel and its order. The query may include additional genes, but every panel ID must have a matching symbol. Supply only training nuclei in the reference. Keep validation nuclei separate.

In the reference, add five columns to `cells.tsv`.

| Column | Meaning |
| --- | --- |
| `patient_id` | A consistent donor identifier. Use distinct IDs for unrelated donors across all sources. |
| `house` | Reference source, coded as 1 for the study cohort or 0 for a public reference |
| `cell_type` | Broad cell class |
| `gbmspace_coarse` | Intermediate label with a single parent class |
| `cell_subtype` | Subtype with a single intermediate parent |

Include `patient_id` in the query for donor matching or myeloid refinement. Each matched donor needs at least one other donor in the training reference. To blend the pooled and donor-specific predictions, add `personal_weight` to query `cells.tsv` or to the frame tables in step 2. Use one independently validated value between 0 and 1 per donor. The default is 0. A nonzero weight requires a match in the study cohort.

```bash
.venv/rna/bin/python scripts/annotation.py --query outputs/query \
  --reference references/joint --output outputs/calls.tsv
```

Training combines the original reference counts with binomially downsampled counts at depths drawn from the query panel. The classifier excludes 16 review markers, takes square roots, normalizes each row to unit L2 norm and multiplies it by 8. Training weights account for class, reference source and donor. Cells with fewer than five detected model genes receive `Unclassified`.

For a new fit, independent evidence must also supply `v29_cell_type`, `v29_cell_subtype`, `space_cell_type`, `space_cell_subtype` and `primary_lt_half_raw` for consensus.

### Fitting a separate myeloid reference

```bash
.venv/rna/bin/python scripts/myeloid.py --query outputs/query --calls outputs/calls.tsv \
  --reference references/myeloid --output outputs/final.tsv
```

My12c keeps broad classes fixed and updates subtypes only for `Myeloid` cells. Use the same model gene panel and raw reference counts from both sources. The reference must contain exactly 12 myeloid subtypes, including `Ambiguous (TAMs)`. All 12 must remain trainable after holding out each donor. The query needs myeloid cells from at least two HD donors.

By default, My12c estimates a platform offset from the supplied HD and study-cohort snRNA-seq counts. It downsamples the snRNA-seq counts with a retention probability of 0.20 for calibration. It pools strips within each donor, then averages donor means with equal weight. A donor mean requires at least 50 myeloid cells on that platform. Only HD cells with at least 25 detected model genes contribute to the calibration means. Both platforms must retain a qualifying mean after each HD donor is held out.

To reuse a previous calibration, add `--calibration inputs/means.tsv`. Supply one row per platform and donor, with `platform` (`HD` or `snRNA`), `patient_id`, `n` and one transformed mean per model gene, using gene IDs as column names.

## Public data notes

The [public data notes](NOTES_VisiumHD_GBM_public_data.md) and [archived search records](sources/) document earlier dataset searches. The workflow runs directly from this repository without a local submodule.
