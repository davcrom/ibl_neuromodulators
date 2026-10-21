"""
Response Contribution Grids

Every population's drop-one results in one figure per analysis: a row per
target-NM, each panel one model's labels as its script draws them per target —
a violin of per-recording effect size above the swap null, one dot per mouse,
and the pooled diamond over its interval, colored where its q is below alpha.
The encoding grid has a column per ``config.RESPONSES`` window
(``scripts/response_encoding.py``), the behavior grid a column per fitted
``config.CAUSAL_OUTCOMES`` outcome (``scripts/response_behavior.py``). Reads
the tables those scripts write, so run them first. Each grid has a second
version without violins: the pooled estimates over the mouse means they pool.

Output:
    figures/response-contributions.svg
    figures/response-contributions-pooled.svg
    figures/behavior-contributions.svg
    figures/behavior-contributions-pooled.svg

Usage (from the repository root):
    python -m scripts.response_contributions
"""
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use('Agg')  # batch figure generation; never open interactive windows
from matplotlib import pyplot as plt

from iblnm.config import (
    CAUSAL_DROPPED_TERMS, CAUSAL_OUTCOMES, FIGURE_DPI, PROJECT_ROOT,
    RESPONSE_DROPPED_TERMS, RESPONSES_DIR, SESSIONS_FPATH, SESSIONS_H5_DIR,
)
from iblnm.data import PhotometrySessionGroup
from iblnm.io import _get_default_connection
from iblnm.vis import CAUSAL_OUTCOME_LABELS, plot_contribution_grid
from scripts.response_behavior import EFFECT_MEASURES, fits_path, target_path
from scripts.response_encoding import read_result_frames, result_paths

# Each grid in two versions, keyed by whether the per-recording violins are
# drawn; the second is the pooled estimates over the mouse means alone.
OUT_FPATHS = {
    'encoding': {
        True: PROJECT_ROOT / 'figures/response-contributions.svg',
        False: PROJECT_ROOT / 'figures/response-contributions-pooled.svg'},
    'behavior': {
        True: PROJECT_ROOT / 'figures/behavior-contributions.svg',
        False: PROJECT_ROOT / 'figures/behavior-contributions-pooled.svg'},
}
# Encoding panel columns, left to right: the config.RESPONSES window each is
# read from.
WINDOWS = ('stimulus', 'feedback')
YLABEL = 'Unique contribution (ΔR² above swap null)'  # as vis.plot_unique_contribution
# The behavior columns mix ΔR² and deviance explained; each title names its own.
BEHAVIOR_YLABEL = 'Unique contribution (above swap null)'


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


def behavior_column_spec(outcome: str) -> tuple[str, list[str]]:
    """One behavior outcome's column title and labels.

    The title names the outcome and what its fits' ``delta_r2`` holds —
    ΔR² for the least-squares outcomes, deviance explained for the logistic
    ones. The labels are the activity term each ``config.CAUSAL_DROPPED_TERMS``
    model tests, one per model, in model order; each model fits its own
    trials, so the slots are separate fits side by side.
    """
    _, engine, family = CAUSAL_OUTCOMES[outcome]
    return (f'{CAUSAL_OUTCOME_LABELS[outcome]}\n({EFFECT_MEASURES[engine]})',
            [label for table in CAUSAL_DROPPED_TERMS[family].values()
             for label in table])


def behavior_columns(group: PhotometrySessionGroup) -> dict[str, tuple]:
    """The behavior grid's columns (``vis.plot_contribution_grid``), one per
    ``config.CAUSAL_OUTCOMES`` entry that has been fitted: its fits narrowed
    to ``group``'s recordings, its per-target table and its labels. An
    outcome with no saved fits is left out, and named."""
    columns = {}
    for outcome in CAUSAL_OUTCOMES:
        if not fits_path(outcome).exists():
            print(f"No fits for {outcome}; run `python -m "
                  f"scripts.response_behavior {outcome} --reprocess`")
            continue
        title, labels = behavior_column_spec(outcome)
        columns[title] = (
            group.filter_to_recordings(pd.read_parquet(fits_path(outcome))),
            pd.read_csv(target_path(outcome)), labels)
    return columns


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
    # The scope of both analyses (scripts/response_encoding.py,
    # scripts/response_behavior.py)
    group.filter_sessions(session_types=('biased', 'ephys'))
    save_grids(encoding_columns(group), 'event', YLABEL,
               OUT_FPATHS['encoding'])
    save_grids(behavior_columns(group), 'outcome', BEHAVIOR_YLABEL,
               OUT_FPATHS['behavior'])


if __name__ == '__main__':
    main()
