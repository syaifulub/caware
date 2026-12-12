Inputs for run_real_data.py were built as follows (outcome labels merged only at the end):
- gse290722_cells.csv.gz: one row per pre-treatment cell (156,548): patient, cell_id, cell_type (= Major_Alias from
  Zenodo metadata.RDS), nCount_RNA (metadata; identical to the column sums of the GEO matrices), and raw counts of the
  20 pre-specified marker genes (extract_markers.py).
- gse290722_tcr.csv.gz: patient, clonotype (10x clonotype_id from the GEO *_Leukapheresis_tcr.csv.gz files).
- gse290722_labels.csv: patient, response (NR/R/LtR from the metadata; P30-P32 'Unknown' excluded).
- gse290722_types.json: CD8 T Cells->CD8, CD4 T Cells->CD4, NK Cells->NK, Monocytes->Mono, B Cells->B; all others Other.
