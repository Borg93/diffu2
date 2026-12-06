"""Shim: the step is ``diffu-curate columns state`` (diffu_curate.columns.state); kept at this path for
runs/htr/curate/columns_refresh.sh.

    uv run python runs/htr/curate/prototypes/column_state.py
"""

from diffu_curate.columns import CURATE
from diffu_curate.columns.state import column_state

if __name__ == "__main__":
    for line in column_state(CURATE / "scans.lance"):
        print(line)
