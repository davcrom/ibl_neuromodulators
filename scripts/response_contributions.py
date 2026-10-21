"""
Response Contribution Grid

Every population's drop-one encoding results in one figure: a row per
target-NM, a column per ``config.RESPONSES`` window, each panel the window's
drop-one labels as ``scripts/response_encoding.py`` draws them per target —
a violin of per-recording ΔR² above the swap null, one dot per mouse, and the
pooled diamond over its interval, colored where its q is below alpha. Reads
the tables that script writes, so run its windows first. A second version
leaves out the violins: the pooled estimates over the mouse means they pool.

Output:
    figures/response-contributions.svg
    figures/response-contributions-pooled.svg

Usage (from the repository root):
    python -m scripts.response_contributions
"""
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use('Agg')  # batch figure generation; never open interactive windows
from matplotlib import pyplot as plt

from iblnm.config import (
    FIGURE_DPI, PROJECT_ROOT, RESPONSE_DROPPED_TERMS, RESPONSES_DIR,
    SESSIONS_FPATH, SESSIONS_H5_DIR,
)
from iblnm.data import PhotometrySessionGroup
from iblnm.io import _get_default_connection
from iblnm.vis import plot_contribution_grid
from scripts.response_encoding import read_result_frames, result_paths

# Two versions of the grid, keyed by whether the per-recording violins are
# drawn; the second is the pooled estimates over the mouse means alone.
OUT_FPATHS = {True: PROJECT_ROOT / 'figures/response-contributions.svg',
              False: PROJECT_ROOT / 'figures/response-contributions-pooled.svg'}
# Panel columns, left to right: the config.RESPONSES window each is read from.
WINDOWS = ('stimulus', 'feedback')
YLABEL = 'Unique contribution (ΔR² above swap null)'  # as vis.plot_unique_contribution


def encoding_columns(group: PhotometrySessionGroup) -> dict[str, tuple]:
    """The encoding grid's columns (``vis.plot_contribution_grid``), one per
    ``WINDOWS`` entry: its fits narrowed to ``group``'s recordings, its
    per-target table and its ``config.RESPONSE_DROPPED_TERMS`` labels."""
    return {f'{window.capitalize()} responses': (
        read_result_frames(group, {'ols': result_paths(
            RESPONSES_DIR / window)['ols']})['ols'],
        pd.read_csv(RESPONSES_DIR / window / 'ols_models_target.csv'),
        list(RESPONSE_DROPPED_TERMS[window]))
        for window in WINDOWS}


def save_grids(columns: dict[str, tuple], column_col: str, ylabel: str,
               fpaths: dict[bool, Path]) -> None:
    """Write the grid with and without violins, to ``fpaths[violins]``."""
    for violins, fpath in fpaths.items():
        fig = plot_contribution_grid(columns, column_col, ylabel,
                                     violins=violins)
        fig.savefig(fpath, dpi=FIGURE_DPI, bbox_inches='tight')
        plt.close(fig)
        print(f"Saved {fpath}")


def main() -> None:
    group = PhotometrySessionGroup.from_catalog(
        pd.read_parquet(SESSIONS_FPATH), one=_get_default_connection(),
        h5_dir=SESSIONS_H5_DIR)
    # The encoding analysis's scope (scripts/response_encoding.py)
    group.filter_sessions(session_types=('biased', 'ephys'))
    save_grids(encoding_columns(group), 'event', YLABEL, OUT_FPATHS)


if __name__ == '__main__':
    main()
