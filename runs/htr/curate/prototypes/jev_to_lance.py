"""Shim: the step is ``diffu-curate columns jev`` (diffu_curate.columns.jev); kept at this path for
runs/htr/jev_band.sh.

    flock runs/htr/curate/scans.lock uv run python runs/htr/curate/prototypes/jev_to_lance.py
"""

from diffu_curate.columns import CURATE
from diffu_curate.columns.jev import join_jev

if __name__ == "__main__":
    join_jev(CURATE)
