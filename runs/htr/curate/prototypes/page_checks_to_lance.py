"""Shim: the step is ``diffu-curate columns page-checks`` (diffu_curate.columns.page_checks); kept at this path for
runs/htr/curate/columns_refresh.sh.

    flock runs/htr/curate/scans.lock uv run --with rapidfuzz python runs/htr/curate/prototypes/page_checks_to_lance.py
"""

from diffu_curate.columns import CURATE
from diffu_curate.columns.page_checks import join_page_checks

if __name__ == "__main__":
    join_page_checks(CURATE)
