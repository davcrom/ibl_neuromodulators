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
import matplotlib
import pandas as pd

matplotlib.use('Agg')  # batch figure generation; never open interactive windows
from matplotlib import pyplot as plt

from iblnm.config import (
    FIGURE_DPI, LABELFONTSIZE, PROJECT_ROOT, RESPONSE_DROPPED_TERMS,
    RESPONSES_DIR, SESSIONS_FPATH, SESSIONS_H5_DIR, TARGETNM2POSITION,
    TARGETNM_COLORS, TICKFONTSIZE,
)
from iblnm.data import PhotometrySessionGroup
from iblnm.io import _get_default_connection
from iblnm.vis import add_pvalue_headroom, draw_violin_panel
from scripts.response_encoding import read_result_frames, result_paths

# Two versions of the grid, keyed by whether the per-recording violins are
# drawn; the second is the pooled estimates over the mouse means alone.
OUT_FPATHS = {True: PROJECT_ROOT / 'figures/response-contributions.svg',
              False: PROJECT_ROOT / 'figures/response-contributions-pooled.svg'}
# Panel columns, left to right: the config.RESPONSES window each is read from.
WINDOWS = ('stimulus', 'feedback')
SLOT_WIDTH = 0.8  # inches per drop-one label
ROW_HEIGHT = 2.0  # inches per target-NM
YLABEL = 'Unique contribution (ΔR² above swap null)'  # as vis.plot_unique_contribution


def plot_grid(results: dict[str, pd.DataFrame],
              tables: dict[str, pd.DataFrame],
              violins: bool = True) -> plt.Figure:
    """The whole grid: one row per target-NM in ``results``, in
    ``TARGETNM2POSITION`` order; one column per ``WINDOWS`` entry, its
    ``config.RESPONSE_DROPPED_TERMS`` labels along x in table order, each
    panel drawn by ``vis.draw_violin_panel``. Columns are as wide as their
    label count, so every label's slot is the same width. Each panel takes
    its own y-scale: the windows are separate models, tested in separate
    families, and feedback's reward term would flatten the stimulus labels.

    Parameters
    ----------
    results : dict
        Window -> its merged per-recording OLS frame
        (``config.OLS_PERSESSION_COLUMNS``).
    tables : dict
        Window -> its per-target table (``ols_models_target.csv``).
    violins : bool
        Draw the per-recording violins; without them each panel is the pooled
        estimates over the mouse means they pool.
    """
    targets = sorted({target for window in WINDOWS
                      for target in results[window]['target_NM']},
                     key=TARGETNM2POSITION.get)
    terms = {window: list(RESPONSE_DROPPED_TERMS[window]) for window in WINDOWS}
    fig, axes = plt.subplots(
        len(targets), len(WINDOWS), squeeze=False,
        gridspec_kw={'width_ratios': [len(terms[w]) for w in WINDOWS]},
        figsize=(SLOT_WIDTH * sum(map(len, terms.values())),
                 ROW_HEIGHT * len(targets)),
        layout='constrained')
    for row, target_nm in zip(axes, targets):
        for ax, window in zip(row, WINDOWS):
            ols = results[window]
            draw_violin_panel(ax, ols[ols['target_NM'] == target_nm],
                              'delta_r2_above_null', terms[window],
                              group_col='predictor', pvalues=tables[window],
                              violins=violins)
            add_pvalue_headroom(ax)
            ax.set_xlim(-0.5, len(terms[window]) - 0.5)
            ax.set_xticks(range(len(terms[window])), terms[window],
                          rotation=30, ha='right', fontsize=TICKFONTSIZE)
        row[0].set_ylabel(target_nm, color=TARGETNM_COLORS[target_nm],
                          fontweight='bold')
    for ax, window in zip(axes[0], WINDOWS):
        ax.set_title(f'{window.capitalize()} responses',
                     fontsize=LABELFONTSIZE, fontweight='bold')
    fig.supylabel(YLABEL)
    return fig


def main() -> None:
    group = PhotometrySessionGroup.from_catalog(
        pd.read_parquet(SESSIONS_FPATH), one=_get_default_connection(),
        h5_dir=SESSIONS_H5_DIR)
    # The encoding analysis's scope (scripts/response_encoding.py)
    group.filter_sessions(session_types=('biased', 'ephys'))
    results = {window: read_result_frames(
        group, {'ols': result_paths(RESPONSES_DIR / window)['ols']})['ols']
        for window in WINDOWS}
    tables = {window: pd.read_csv(RESPONSES_DIR / window / 'ols_models_target.csv')
              for window in WINDOWS}
    for violins, fpath in OUT_FPATHS.items():
        fig = plot_grid(results, tables, violins=violins)
        fig.savefig(fpath, dpi=FIGURE_DPI, bbox_inches='tight')
        plt.close(fig)
        print(f"Saved {fpath}")


if __name__ == '__main__':
    main()
