# GBM spatial boundary

This workflow links tissue images to gene expression in glioblastoma (GBM). It builds a cell-by-gene count matrix from a registered H&E image and raw 2 µm Visium HD bins, then annotates cells using a labeled single-nucleus RNA sequencing (snRNA-seq) reference. If you already have a compatible count matrix, start at [step 3](#3-annotate-cells).

| Step | Program | Output |
| --- | --- | --- |
| 1. Segment nuclei | [segmentation.py](scripts/segmentation.py) | Nuclear polygons, detection scores and IDs in the original image |
| 2. Assign RNA and filter cells | [counts.py](scripts/counts.py) | Sparse UMI counts with matching cell and gene tables |
| 3. Annotate cells | [annotation.py](scripts/annotation.py) and [annotation_rules.py](scripts/annotation_rules.py) | Three levels of labels, score margins and a recommended reporting level |
| 4. Refine myeloid subtypes (optional) | [myeloid.py](scripts/myeloid.py) | Predictions for 12 myeloid subtypes and leave-one-donor-out checks |

This repository implements the HD40 U2 workflow and My12c refinement. Supply your own images, counts, reference nuclei and independent validation evidence as needed. The repository excludes patient data, trained cohort models and historical calibration tables. Predictions depend on the reference and calibration you use. Validate them independently before reporting results.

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

**RNA environment** (steps 2–4)

```bash
python3.11 -m venv .venv/rna
.venv/rna/bin/python -m pip install -r requirements-annotation.txt
.venv/rna/bin/python -m unittest discover -s tests -p 'test_[acm]*.py' -v
```

Choose a new output path for each run. If you start at step 3, create the parent directory for the output file first. The scripts stop if the target file or directory already exists.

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

**`inputs/captures.tsv`** has one row per capture area. Paths are relative to the directory containing this table.

```tsv
capture	um_per_pixel	nuclei	matrix	feature_slice	positions	frames
demo	0.5	../outputs/nuclei.npz	square_002um_raw_feature_bc_matrix.h5	feature_slice.h5	square_002um_tissue_positions.parquet	frames.tsv
```

**`frames.tsv`** has one row per tissue strip in a capture. Specify rectangles in full-resolution image pixels. Include the left and top edges and exclude the right and bottom edges. Use the same de-identified `patient_id` for all strips from one donor. For a whole image, supply one frame covering the image.

```tsv
strip	patient_id	left	top	right	bottom
field-a	donor-a	0	0	22000	22000
```

```bash
.venv/rna/bin/python scripts/counts.py --captures inputs/captures.tsv --output outputs/query
```

The raw HDF5 matrix must cover the complete square 2 µm grid in row-major order, including empty bins. Barcodes follow the pattern `s_002um_00000_00000-1`. The script checks barcodes against array coordinates, reads full-resolution positions from the Parquet file and uses the `masks/filtered` tissue mask in `feature_slice.h5`. Use the same gene order and frame metadata columns across captures.

A tissue bin contributes counts only if its center lies **less than 2 µm from exactly one nuclear polygon**. Bins inside a polygon have distance zero. Bins with multiple candidates remain unassigned. Assignment spans the entire capture, so nuclei outside a frame still compete for bins. The script then selects nuclei whose polygon centroids fall within a frame. Each retained cell must pass three filters.

- At least 50 UMIs
- At least 30 detected genes
- At most 20% of UMIs from genes with symbols starting with `MT-`

The output directory `outputs/query/` contains the three files used in step 3. In `cells.tsv`, `nucleus_x_px` and `nucleus_y_px` locate the polygon centroid in the image. `centroid_x_um` and `centroid_y_um` give the mean position of all assigned bin centers, including zero-count bins, in the capture grid. Each capture has its own coordinate system. Allow memory for one full sparse capture matrix and the accumulated cell-level results.

## 3. Annotate cells

Use the same file layout for the query and reference directories.

| File | Contents |
| --- | --- |
| `counts.npz` | A SciPy CSR matrix of nonnegative integer UMI counts, with cells in rows and genes in columns |
| `cells.tsv` | One row per matrix row, with a unique `cell_uid` |
| `genes.tsv` | One row per matrix column, with a unique `gene_id` and its `gene_symbol` |

The reference defines the gene panel and its order. The query may include additional genes, but every panel ID must have a matching symbol. Supply only training nuclei in the reference. Keep validation nuclei separate.

In the reference, add five columns to `cells.tsv`.

| Column | Meaning |
| --- | --- |
| `patient_id` | A consistent donor identifier. Use distinct IDs for unrelated donors across all sources. |
| `house` | Reference source, coded as 1 for the study cohort or 0 for a public reference |
| `cell_type` | Broad cell class |
| `gbmspace_coarse` | Intermediate label with a single parent class |
| `cell_subtype` | Subtype with a single intermediate parent |

Include `patient_id` in the query for donor matching or step 4. Each matched donor needs at least one other donor in the training reference. To blend the pooled and donor-specific predictions, add `personal_weight` to query `cells.tsv` or to the frame tables in step 2. Use one independently validated value between 0 and 1 per donor. The default is 0. A nonzero weight requires a match in the study cohort.

```bash
.venv/rna/bin/python scripts/annotation.py --query outputs/query \
  --reference references/joint --output outputs/calls.tsv
```

Training combines the original reference counts with binomially downsampled counts at depths drawn from the query panel. The classifier excludes 16 review markers, takes square roots, normalizes each row to unit L2 norm and multiplies it by 8. Training weights account for class, reference source and donor. Cells with fewer than five detected model genes receive `Unclassified`.

### Interpret the output

Join predictions to the query by `cell_uid`. **Without independent evidence, every cell stays at `review`**, even after step 4. The output keeps provisional predictions so that cells with limited evidence remain in the denominator when estimating cell fractions.

| `recommended_resolution` | How to use the call |
| --- | --- |
| `review` | Inspect the prediction before reporting a label. |
| `broad` | Report the broad cell class only. |
| `subtype` | Use the supported label in `reportable_subtype`. |

`mal_score` is the model score for the malignant cell class before any label revision. It is blank when the model cannot score that class against an alternative.

### Supply independent evidence (optional)

Add the following options to the step 3 command and choose a new output filename. If you run step 4, pass that filename to `--calls`.

- `--evidence inputs/evidence.tsv` requires exactly one row per query `cell_uid`. Include two independent sets of predictions (`v29_cell_type`, `v29_cell_subtype`, `space_cell_type`, `space_cell_subtype`) and `primary_lt_half_raw`. Set this flag to 1 if the primary count is less than half the raw count, or 0 otherwise. Use 0 when the primary input is the raw count.
- `--checks inputs/checks.tsv` requires `--evidence`. Provide one row per `level` and `label`, using the three hierarchy column names as levels. Supply `n_in`, `donors_in`, `f1_in`, `n_space`, `donors_space` and `f1_space` from held-out nuclei matched for depth. A class passes a source check with at least 50 nuclei, at least three donors and F1 ≥ 0.50. Step 3 requires checks at all three levels in the study cohort for subtype reporting. Nonmalignant calls also require public reference checks, and malignant cell calls require a donor match.

To enable label revision, supply `cnv_status` together with every binary column in [`FLAGS`](scripts/annotation_rules.py). These fields capture external chromosome-arm evidence, paired classifier calls and H&E vessel masks. The query must include all seven genes in `MARKERS`. Expression calls with `cnv_status` set to `ok` require a matched donor. If measurements are missing, omit the entire revision block. Filling missing measurements with zeros would treat them as negative findings.

## 4. Refine myeloid subtypes (optional)

```bash
.venv/rna/bin/python scripts/myeloid.py --query outputs/query --calls outputs/calls.tsv \
  --reference references/myeloid --output outputs/final.tsv
```

My12c keeps broad classes fixed and updates subtypes only for `Myeloid` cells. Use the same model gene panel and raw reference counts from both sources. The reference must contain exactly 12 myeloid subtypes, including `Ambiguous (TAMs)`. All 12 must remain trainable after holding out each donor. The query needs myeloid cells from at least two HD donors.

By default, My12c estimates a platform offset from the supplied HD and study-cohort snRNA-seq counts. It downsamples the snRNA-seq counts with a retention probability of 0.20 for calibration. It pools strips within each donor, then averages donor means with equal weight. A donor mean requires at least 50 myeloid cells on that platform. Only HD cells with at least 25 detected model genes contribute to the calibration means. Both platforms must retain a qualifying mean after each HD donor is held out.

To reuse a previous calibration, add `--calibration inputs/means.tsv`. Supply one row per platform and donor, with `platform` (`HD` or `snRNA`), `patient_id`, `n` and one transformed mean per model gene, using gene IDs as column names.

`my12_shift` is the corrected prediction. A named subtype enters `reportable_subtype` only when the broad class is supported, at least 25 model genes are detected, the corrected margin is at least 0.10, and the call agrees with both the uncorrected prediction (`my12_raw`) and the corrected donor-held-out prediction (`my12_omit_shift`). The subtype must also pass depth-matched validation in both reference sources. `Ambiguous (TAMs)` remains a separate reference category.

## Public data notes

The [public data notes](NOTES_VisiumHD_GBM_public_data.md) and [archived search records](sources/) document earlier dataset searches. The workflow runs directly from this repository without a local submodule.
