# Public Visium HD datasets for glioblastoma

These notes summarize a dataset search from September 15, 2026, corrected on November 22, 2026. The archived search records in [sources/](sources/) reflect the earlier search.

## Human GBM on Visium HD

[GSE290724](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE290724) contains two peritumoral samples from **one donor**. [Wu et al.](https://doi.org/10.1016/j.devcel.2025.04.022) describe the sampling in Figure 2D. Treat the two samples as observations from the same patient in any donor-level analysis.

The GEO records for [sample A](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM8820300) and [sample B](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM8820301) provide processed count matrices, barcodes and feature lists. The deposit lacks the registered H&E images, tissue masks and full Space Ranger outputs required for [steps 1 and 2](README.md). The matrices alone cannot reproduce the image-based workflow.

## Mouse GBM on Visium HD

### E-MTAB-16420 (mouse RCAS GBM)

[Lindgren et al.](https://doi.org/10.64898/2025.12.18.695184) profiled two 3 µm FFPE mouse brain sections. `HB_1089` came from a healthy female mouse and `TP_1083` from a male mouse with a primary RCAS/Nestin-Tv-a tumor. [E-MTAB-16420](https://www.ebi.ac.uk/biostudies/arrayexpress/studies/E-MTAB-16420) became public on March 29, 2026.

The study used Visium HD with CytAssist, the Mouse Transcriptome Probe Set v2.0 (mm10-2020-A), custom human PDGFB/RFP probes, a NovaSeq X sequencer and Space Ranger 4.0.1.

| [Processed files at BioStudies](https://ftp.ebi.ac.uk/biostudies/fire/E-MTAB-/420/E-MTAB-16420/Files/) | Approximate size |
| --- | --- |
| `HB_1089_outs_full.tar.gz` | 17.6 GB |
| `TP_1083_outs_full.tar.gz` | 12.3 GB |
| `metadata-spatial-*.tar.gz` | 0.61 GB each |
| `references-spaceranger.tar.gz` (custom reference) | 10.3 GB |

[ENA project ERP186828](https://www.ebi.ac.uk/ena/browser/view/ERP186828) lists FASTQ files for the healthy sample (`ERR16047924` and `ERR16047925`) and the tumor sample (`ERR16047923` and `ERR16047926`). One example is the [3.57 GB read 1 file for ERR16047924](https://ftp.sra.ebi.ac.uk/vol1/run/ERR160/ERR16047924/1089_Normal_MouseBrain_1_1_S1_L001_R1_001.fastq.gz). The related accession E-MTAB-16421 uses conventional Visium v1.

### Processed mouse data on Zenodo

[Zenodo 17922854](https://doi.org/10.5281/zenodo.17922854) provides Seurat v5 objects for healthy and tumor tissue at 8 µm and 16 µm under CC BY 4.0. The record lists no 2 µm object.

## Other reports of human Visium HD

- The [Ehime University case report](https://pubmed.ncbi.nlm.nih.gov/41810324/) describes a single FFPE GBM case ([full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC12971178/)). The search found no associated GEO or ArrayExpress accession.
- A 10x Genomics blog post describes the Bayraktar group's use of Visium HD in human FFPE GBM. The public GBM-Space release (E-MTAB-17164) uses conventional Visium.

## Visium HD examples in other tissues and diseases

- 10x Genomics examples include fresh-frozen and FFPE mouse brain, human colon and colorectal cancer. The [mouse brain archive](https://cf.10xgenomics.com/samples/spatial-exp/3.0.0/Visium_HD_Mouse_Brain/Visium_HD_Mouse_Brain_binned_outputs.tar.gz) is about 4.62 GB.
- GEO series GSE342738 and GSE337131 cover human amygdala and caudate tissue, respectively. The latter is a Huntington’s disease study.

## Other spatial datasets for human glioma

| Accession | Study or material | Access |
| --- | --- | --- |
| GSE237183 | Greenwald et al., *Cell* (2024), PMID 38653236. Fresh-frozen Visium at 55 µm, 13 IDH-wildtype GBMs and 6 IDH-mutant tumors | Public archive (about 501 MB) and SRA |
| Zenodo 10.5281/zenodo.12624860 | Processed data from Greenwald et al. | Public |
| E-MTAB-17164 | GBM-Space, 12 IDH-wildtype cases and 97 Visium sections | Public processed data, 198 files at the time of the search |
| EGAD00001015527 | GBM-Space FASTQ and CRAM files (about 1.3 TB) | Controlled through EGA |
| GSE242352 | Visium CytAssist on FFPE glioma and GBM, PMID 40514380 | Public processed data (9.9 GB), no FASTQ in GEO |
| 10x CytAssist Human Brain Cancer / GBM FFPE 11 mm | Conventional Visium demonstration | Public |
| GSE281796 | Invasion study in *Nature Communications* (2026), PMID 41844611 | Public processed data |
| GSE318562 | Core-to-edge spatial profiling | Public |
| Dryad 10.5061/dryad.h70rxwdmj | Ravi et al., *Cancer Cell* (2022), PMID 35700707 | Public |
| GSE194329 | Ren et al., Visium profiling of diffuse midline glioma and GBM | Public |

Check the assay and diagnosis before combining datasets. The 10x Xenium GBM demonstrations use a separate platform. EGAD50000001767 is a controlled-access CytAssist dataset. GSE341225 covers IDH-mutant glioma.

## Choosing a dataset

For processed human Visium HD counts, see [GSE290724](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE290724). For a mouse study with Space Ranger outputs, see [E-MTAB-16420](https://www.ebi.ac.uk/biostudies/arrayexpress/studies/E-MTAB-16420). For human studies with multiple donors, the conventional Visium datasets above use a different spatial resolution.
