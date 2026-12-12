# Stage O-1 synthetic data fixture

Self-authored deterministic synthetic data with the PRISM 19Q4 / DepMap 19Q4
file schemas.  No PRISM or DepMap bytes are included or redistributed.  All
DepMap IDs (``ACH-9xxxxx``), Broad IDs (``BRD-K9xxxxxxx``), compound names and
cell-line names are synthetic placeholders; gene symbols are public
nomenclature.

The fixture deliberately contains the cases O-1 must audit:

* a matrix control barcode row (``CONTROL_POOL``) and an ``_FAILED_STR`` row;
* a cell-line-info row whose DepMap ID is missing and whose STR profiling
  failed, plus a valid DepMap ID that never appears in the matrix;
* a treatment control barcode (``CONTROL_DMSO``) and non-positive/missing doses
  (``0``, ``-1``, ``NA``);
* five replicate compound plates of the MTS010 redo versus the original HTS900
  screen for the same compound (whole-curve screen provenance is retained);
* two Broad batches of one chemical entity (median-collapsed, provenance
  recorded) and two different Broad cores that share one display name (the
  name-alias group is kept on one side of the drug split, never merged into a
  single compound record);
* one column whose column-name dose segment (``999``) deliberately differs from
  the ``dose`` field (``10.0``) to prove the dose is joined from the treatment
  table, never parsed from the column name;
* NA log2 fold changes, a cell line absent from CCLE_expression and a cell
  line with no mutation record (reported ``NO_RECORD``, never wild type).
