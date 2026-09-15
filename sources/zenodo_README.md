# Processed single-cell and spatial transcriptomics Seurat objects

This Zenodo record contains analysis-ready Seurat v5 objects generated for a study of glioblastoma and its microenvironment in a murine model using single-cell and spatial transcriptomics.

The objects provided here were used for downstream analyses and figure generation in the accompanying manuscript.

---

## Contents

### Single-cell RNA-seq (10x Genomics Flex)

- `seurat_flex_raw_v1.0.rds`  
  Seurat object containing single-cell RNA-seq data generated using the 10x Genomics Flex platform. 92,737 cells from 16 samples.

- `seurat_flex_filtered_v1.0.rds`  
  Seurat object containing processed and filtered single-cell RNA-seq data generated using the 10x Genomics Flex platform. 64,804 cells from 16 samples. Post qc filtering, sample downsampling to balance sample groups, and per-cell downsampling of UMIs to mitigate differences in sequencing depth. 


- `sessionInfo_seurat_flex_v1.0.txt`  
  R session information corresponding to the Flex Seurat object.

---

### Spatial transcriptomics (10x Visium v1)

- `seurat_visium_v1_v1.0.rds`  
  Seurat object containing processed 10x Genomics Visium v1 spatial transcriptomics data.

- `sessionInfo_seurat_visium_v1_v1.0.txt`  
  R session information corresponding to the Visium v1 Seurat object.

---

### Spatial transcriptomics (10x Visium HD)

The Visium HD data are provided as separate Seurat objects for healthy brain and tumor tissue, and for different binning resolutions.

#### Healthy tissue
- `seurat_visium-hd-healthy-16um_v1.0.rds`  
- `seurat_visium-hd-healthy-8um_v1.0.rds`

#### Tumor tissue
- `seurat_visium-hd-tumor-16um_v1.0.rds`  
- `seurat_visium-hd-tumor-8um_v1.0.rds`

These objects contain spatially resolved gene expression data and metadata used for spatial analyses and visualization.

---

## Software requirements

- R (4.4.0)
- Seurat (v5)

Objects can be loaded in R using:

```r
seurat.object <- readRDS("seurat_flex_filtered_v1.0.rds")
```