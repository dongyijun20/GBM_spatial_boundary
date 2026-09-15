# Public GBM Visium HD data (research notes)

Access date: 2026-09-15. Research only; no large downloads.

## Verdict

- **Human GBM Visium HD: none found** in GEO (0 GSE), ArrayExpress/BioStudies, Zenodo, 10x Datasets, CELLxGENE, figshare.
- **Mouse GBM Visium HD: yes, public** — E-MTAB-16420 + ENA ERP186828 FASTQ + Zenodo Seurat objects.

GEO `"Visium HD"[All Fields] AND gse[ETYP]` = 69 series; none are glioma/GBM.

## True Visium HD + GBM

### E-MTAB-16420 (mouse RCAS GBM)

- Title: Spatial transcriptomic profiling of healthy brain and RCAS-derived glioblastoma in a mouse model using 10x Genomics Visium HD
- Paper: Lindgren, Rosberg, …, Kristian Pietras, Alexander Pietras. bioRxiv 2025-12-22. DOI: 10.64898/2025.12.18.695184
- Samples: n=2 FFPE mouse brain. HB_1089 female healthy; TP_1083 male primary RCAS/Nestin-Tv-a tumor. 3 µm sections.
- Assay: Visium HD + CytAssist; Mouse Transcriptome Probe Set v2.0 (mm10-2020-A) + custom human PDGFB/RFP; Space Ranger 4.0.1; NovaSeq X.
- Public 2026-03-29. BioStudies isPublic=true.
- Processed (HEAD-confirmed, wget-able):
  - HB_1089_outs_full.tar.gz 17.6 GB
  - TP_1083_outs_full.tar.gz 12.3 GB
  - metadata-spatial-*.tar.gz ~0.61 GB each
  - references-spaceranger.tar.gz 10.3 GB (optional custom ref)
  - https://ftp.ebi.ac.uk/biostudies/fire/E-MTAB-/420/E-MTAB-16420/Files/
- FASTQ public on ENA ERP186828 (HEAD-confirmed):
  - ERR16047924/25 healthy; ERR16047923/26 tumor
  - Example: https://ftp.sra.ebi.ac.uk/vol1/run/ERR160/ERR16047924/1089_Normal_MouseBrain_1_1_S1_L001_R1_001.fastq.gz (3.57 GB)
- Related Visium **v1** (not HD): E-MTAB-16421

### Zenodo 10.5281/zenodo.17922854 (CC-BY-4.0)

Processed Seurat v5: visium-hd healthy/tumor at 8 µm and 16 µm (no 2 µm object listed). Open access.

## Human HD mentioned but not deposited

- Ehime University single FFPE GBM case in Acta Histochem Cytochem 2026 (PMID 41810324, PMC12971178). No GEO/ArrayExpress accession.
- 10x blog: Bayraktar group applied Visium HD to human FFPE GBM; public GBM-Space atlas is regular Visium (E-MTAB-17164), not HD.

## Closest public Visium HD (not GBM)

- 10x demo: mouse brain FF/FFPE; human colon/CRC. Example HEAD-OK: `https://cf.10xgenomics.com/samples/spatial-exp/3.0.0/Visium_HD_Mouse_Brain/Visium_HD_Mouse_Brain_binned_outputs.tar.gz` (4.62 GB)
- GEO human brain HD (non-tumor): GSE342738 amygdala; GSE337131 caudate (Huntington).

## Major public **regular Visium** GBM (use instead for human)

| Accession | Paper / note | Access |
|---|---|---|
| GSE237183 | Greenwald et al. Cell 2024 PMID 38653236; 13 IDH-wt GBM + 6 IDH-mut; FF Visium 55 µm. RAW.tar ~501 MB + SRA | public |
| Zenodo 10.5281/zenodo.12624860 | same Cell 2024 processed | public |
| E-MTAB-17164 | GBM-Space, 12 IDH-wt, 97 Visium sections; 198 public files (2026-09-12) | processed public |
| EGAD00001015527 | GBM-Space FASTQ/CRAM ~1.3 TB | controlled EGA |
| GSE242352 | Visium CytAssist FFPE glioma/GBM; PMID 40514380; RAW.tar 9.9 GB | processed public, no FASTQ |
| 10x CytAssist Human Brain Cancer / GBM FFPE 11 mm | vendor demo, not HD | public |
| GSE281796 | Nat Commun 2026 invasion blueprint PMID 41844611 | public processed |
| GSE318562 | core-to-edge spatial (not HD) | public |
| Dryad 10.5061/dryad.h70rxwdmj | Ravi et al. Cancer Cell 2022 PMID 35700707 | public |
| GSE194329 | Ren et al. Visium of DMG+GBM (not Ravi) | public |

Do not confuse: 10x Xenium GBM demos; EGA EGAD50000001767 CytAssist (controlled); GSE341225 IDH-mut glioma not GBM.

## Suggested next step

If the project needs HD resolution now: download mouse E-MTAB-16420 (skip 10 GB reference unless re-aligning) + Zenodo 8/16 µm objects. For human tumor-margin biology: GSE237183 / GBM-Space Visium, not HD.
