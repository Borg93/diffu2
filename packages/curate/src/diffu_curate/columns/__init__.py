"""The columns of the scan table (``runs/htr/curate/scans.lance``, a row a scan keyed by ``image``) and the steps that
fill them, each a ``diffu-curate columns`` command: a step reads what it needs, makes its columns and joins them with
:func:`diffu_curate.table.add_features`. A join runs alone on the table (``flock runs/htr/curate/scans.lock``).
:mod:`diffu_curate.columns.state` lists every column asked for and the step that makes it.
"""

from pathlib import Path

CURATE = Path("runs/htr/curate")  # the curation's folder, relative to the repository's root the steps run from
