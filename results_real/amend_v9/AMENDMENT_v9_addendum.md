# Amendment v9, addendum (data structure and endpoint level), written before any expression matrix was opened

Facts established from the GEO series matrix, one hashtag file (Anna_CART_1) and the authors' public repository
(github.com/AmitLab/CAR_T, data_old/), without opening any expression matrix:
- Pre-treatment PBMC libraries (titled "pre-treatment PBMCs"): Anna_CART_1-3 and Library_0, 1, 2, 6, 8, 9, 10, 11, 14,
  hashtag-multiplexed; cell-to-patient assignment from the deposited *_cell2patient files. Libraries Anna_CART_4/5
  (healthy donors) and Anna_CART_6/7 (point-of-care product patients and Axi-22 to Axi-25, not titled pre-treatment,
  no outcome labels) are excluded.
- Outcome labels: data_old/cell_type_abundance_by_sample_group_normalized.LTR.csv (columns response_3m, LTR) with
  data_old/sample_names_ids.csv; 42 labelled patients (Axi-08 unlabelled). Only the label columns were read; the
  abundance columns of that file are not used.
- LTR is coded 1 (response at 3 months, no later relapse; 20 patients), 0.5 (response at 3 months, later relapse; 9)
  and 0 (no response at 3 months; 13), the same three categories as the development cohort (LtR, R, NR).

Decisions (fixed now):
- Endpoint level (1) of amendment v9 applies: y = 1 if LTR = 1, else 0 (20 vs 22). Secondary: response_3m.
- Tis-06 appears in two pre-treatment libraries (Anna_CART_3 and Library_0); the library with more cells assigned to
  Tis-06 in the cell2patient file is used (count only, no expression).
- No per-cell type annotation is deposited; the fixed marker rule (annotate_markers.py logic, as for GSE273170) is used.
- Cells: those assigned to a labelled patient in cell2patient; healthy donors and unassigned barcodes dropped.
- Axi-cel subgroup: patients whose ID starts with "Axi-".
