"""Curating real archive scans with machine-made labels (the pools) into training sets.

A pool is a folder of volumes of ALTO files an old pipeline wrote, beside a folder of their scans. Each page of a pool
is a row of one Lance table (:mod:`diffu_curate.table`) that the checks add their scores to: what its ALTO file alone
says (:mod:`diffu_curate.page_features`), and, measured on the scans the ground truth also holds, how wrong such labels
are (:mod:`diffu_curate.calibration`). Checks score pages; nothing is dropped until a training set is selected, so a
threshold is set, and reset, without scoring again. The steps that fill the scan table's columns are
:mod:`diffu_curate.columns`.
"""

import os

# Before numpy and pyarrow load. With the machine's memory full of file cache, a fresh large array backed by huge pages
# stalls in the kernel (CURATION E40, measured 18 Nov: a 154 MB part read in 61 s with the defaults, in 2 to 4 s with
# either of these).
os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")
os.environ.setdefault("ARROW_DEFAULT_MEMORY_POOL", "system")
