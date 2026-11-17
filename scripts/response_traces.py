"""
Response Trace Grid

Every population's event-triggered averages in one figure: a row per
target-NM, its molecule and target schematics on the left, then stimulus
onset (rewarded trials), reward and omission, each split by contrast. The
traces are the ones `scripts/response_encoding.py` draws per population, from the same
stored trials with the same corrections and averaging, so run its `stimulus`
and `feedback` windows first.

Output:
    figures/response-traces.svg

Usage (from the repository root):
    python -m scripts.response_traces
"""
import matplotlib
import pandas as pd

matplotlib.use('Agg')  # batch figure generation; never open interactive windows
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

from iblnm.config import (
    AXES_SIZES, FIGURE_DPI, LABELFONTSIZE, LINE2GENOTYPE, PROJECT_ROOT, RESPONSES, RESPONSES_DIR,
    SESSIONS_FPATH, SESSIONS_H5_DIR, TARGETNM2POSITION, TARGETNM_COLORS,
    TICKFONTSIZE, TRACE_INSET_TARGETNMS,
)
from iblnm.data import PhotometrySessionGroup
from iblnm.io import _get_default_connection
from iblnm.vis import draw_trace_panel, set_plotsize
from scripts.response_encoding import (
    _cohort_recordings, condition_traces, read_result_frames, result_paths,
)

OUT_FPATH = PROJECT_ROOT / 'figures/response-traces.svg'
SCHEMATICS_DIR = PROJECT_ROOT / 'figures/schematics'
# Each row's two schematics: the molecule, named with it, by NM, and the
# recording site and its projections, by target-NM.
NM_ICONS = {'DA': 'dopamine.png', '5HT': 'serotonin.png',
            'NE': 'norepinepherine.png', 'ACh': 'acetylcholine.png'}
TARGET_ICONS = {'VTA-DA': 'VTA-DA.png', 'SNc-DA': 'SNc-DA.png',
                'DR-5HT': 'DR-5HT.png', 'LC-NE': 'LC-NE.png',
                'NBM-ACh': 'BF-ACh.png'}
ICON_GAP = 0.4  # between the two schematics, in schematic heights; room for
# their captions side by side
SCHEMATICS_WIDTH = 2.8  # the schematics column, in trace-panel widths

# Trace columns, left to right: the config.RESPONSES window each is cut from
# and the outcome of the trials it averages. Stimulus onset shows rewarded
# trials only.
COLUMNS = {'stimulus onset': ('stimulus', 1), 'reward': ('feedback', 1),
           'omission': ('feedback', -1)}
# Each column's icon in SCHEMATICS_DIR; omission is the reward drop's outline,
# dashed.
COLUMN_ICONS = {'stimulus onset': 'gabor.png', 'reward': 'reward.png',
                'omission': 'omission.png'}
# Column icons and headers, in top-row axes heights above the axes' bottom:
# the icons span ICON_BOX's, the feedback bar and the headers sit above them.
ICON_BOX = [0.3, 1.08, 0.4, 0.45]  # axes fractions: x0, y0, width, height
HEADER_BAR_Y = 1.62
HEADER_TEXT_Y = 1.66
YLABEL = r'$\Delta F/F$ (z)'  # as vis.plot_mean_response_traces


def cohort_labels(cohort: pd.DataFrame) -> dict[str, str]:
    """A row's captions, by where :func:`draw_schematics` puts them: the
    target-NM, each genotype its mice carry, one per line, and its sessions
    and mice, counted over ``cohort`` (its ``group.recordings`` rows) as
    ``scripts/response_encoding.py`` counts them."""
    return {'target': cohort['target_NM'].iloc[0],
            'genotype': '\n'.join(sorted({LINE2GENOTYPE[line]
                                          for line in cohort['line']})),
            'counts': f"{cohort['eid'].nunique()} sessions, "
                      f"{cohort['subject'].nunique()} mice"}


def column_cell(traces: dict[str, pd.DataFrame], target_nm: str,
                column: str) -> pd.DataFrame:
    """One panel's traces: the target's rows of the column's window, at the
    column's outcome (``COLUMNS``). ``traces`` maps each ``config.RESPONSES``
    window to its :func:`window_traces` frame."""
    window, feedback_type = COLUMNS[column]
    cells = traces[window]
    return cells[(cells['target_NM'] == target_nm)
                 & (cells['feedbackType'] == feedback_type)]


def window_traces(group: PhotometrySessionGroup, window: str) -> pd.DataFrame:
    """One ``config.RESPONSES`` window's averages for every population, as
    ``scripts/response_encoding.py → plot_trace_figures`` computes them: the trials
    that window's models fitted (its stored magnitude table), each cut masked
    at the window's masking events and baseline-subtracted, averaged by
    contrast and outcome over fibers, with each fiber's offset removed from
    the lines and the SEM (Cousineau-Morey). Reads the store."""
    magnitudes = read_result_frames(
        group, {'magnitudes': result_paths(RESPONSES_DIR / window)['magnitudes']}
    )['magnitudes']
    return condition_traces(_cohort_recordings(group, group.recordings),
                            magnitudes, RESPONSES[window]['masking_events'])


def draw_schematics(ax: plt.Axes, target_nm: str,
                    labels: dict[str, str]) -> None:
    """The row's molecule and target schematics side by side at one height,
    captioned in bold in the target's color (:func:`cohort_labels`): the
    genotype under the molecule, the target-NM over the target schematic and
    the counts under it, each centered on its schematic."""
    x = 0.0
    centers = []
    for fname in (NM_ICONS[target_nm.split('-')[-1]], TARGET_ICONS[target_nm]):
        image = plt.imread(SCHEMATICS_DIR / fname)
        width = image.shape[1] / image.shape[0]
        ax.imshow(image, extent=(x, x + width, 0, 1))
        centers.append(x + width / 2)
        x += width + ICON_GAP
    ax.set_xlim(0, x - ICON_GAP)
    ax.set_ylim(0, 1)
    ax.axis('off')
    molecule, target = centers
    text = {'ha': 'center', 'color': TARGETNM_COLORS[target_nm],
            'fontsize': TICKFONTSIZE, 'fontweight': 'bold'}
    ax.text(molecule, -0.04, labels['genotype'], va='top', **text)
    ax.text(target, 1.04, labels['target'], va='bottom', **text)
    ax.text(target, -0.04, labels['counts'], va='top', **text)


def draw_column_icon(ax: plt.Axes, column: str) -> None:
    """The column's icon (``COLUMN_ICONS``), centered above ``ax``."""
    icon_ax = ax.inset_axes(ICON_BOX)
    icon_ax.imshow(plt.imread(SCHEMATICS_DIR / COLUMN_ICONS[column]))
    icon_ax.axis('off')


def draw_column_headers(stimulus: plt.Axes, reward: plt.Axes,
                        omission: plt.Axes) -> None:
    """'Stimulus responses' over the stimulus column; 'Feedback responses'
    over a black bar spanning the reward and omission columns. Placed in
    figure coordinates from the top-row axes, so call it once they are laid
    out."""
    fig = stimulus.figure
    stim, rew, omi = (ax.get_position() for ax in (stimulus, reward, omission))
    height = stim.height
    text = {'ha': 'center', 'va': 'bottom', 'fontsize': LABELFONTSIZE,
            'fontweight': 'bold'}
    fig.text((stim.x0 + stim.x1) / 2, stim.y0 + HEADER_TEXT_Y * height,
             'Stimulus responses', **text)
    fig.text((rew.x0 + omi.x1) / 2, rew.y0 + HEADER_TEXT_Y * height,
             'Feedback responses', **text)
    bar_y = rew.y0 + HEADER_BAR_Y * height
    fig.add_artist(Line2D([rew.x0, omi.x1], [bar_y, bar_y], color='k',
                          linewidth=2, transform=fig.transFigure))


def plot_grid(traces: dict[str, pd.DataFrame],
              recordings: pd.DataFrame) -> plt.Figure:
    """The whole grid: one row per target-NM in ``recordings``, in
    ``TARGETNM2POSITION`` order; schematics, then one panel per ``COLUMNS``
    entry drawn as ``vis.plot_mean_response_traces`` draws it, insets for
    ``TRACE_INSET_TARGETNMS`` included; the contrast key right of each row.

    Parameters
    ----------
    traces : dict
        ``config.RESPONSES`` window -> :func:`window_traces` frame.
    recordings : pandas.DataFrame
        ``group.recordings``; captions are counted over it.
    """
    targets = sorted(recordings['target_NM'].unique(), key=TARGETNM2POSITION.get)
    fig, axes = plt.subplots(
        len(targets), 1 + len(COLUMNS), squeeze=False,
        gridspec_kw={'width_ratios': [SCHEMATICS_WIDTH] + [1] * len(COLUMNS),
                     'hspace': 0.6, 'wspace': 0.3})
    # The figure is sized around the trace panels; the schematics column
    # keeps its width ratio to them.
    set_plotsize(*AXES_SIZES['medium'], ax=axes[0, 1])
    for row, target_nm in zip(axes, targets):
        draw_schematics(row[0], target_nm, cohort_labels(
            recordings[recordings['target_NM'] == target_nm]))
        for ax, column in zip(row[1:], COLUMNS):
            cell = column_cell(traces, target_nm, column)
            draw_trace_panel(ax, cell, target_nm,
                             sorted(cell['contrast'].unique()),
                             inset=target_nm in TRACE_INSET_TARGETNMS)
        row[1].set_ylabel(YLABEL)
        row[-1].legend(title='Contrast', fontsize=TICKFONTSIZE,
                       title_fontsize=TICKFONTSIZE, loc='upper left',
                       bbox_to_anchor=(1.03, 1))
    for ax, column in zip(axes[0, 1:], COLUMNS):
        draw_column_icon(ax, column)
    draw_column_headers(*axes[0, 1:])
    for ax in axes[-1, 1:]:
        ax.set_xlabel('Time (s)')
    return fig


def main() -> None:
    group = PhotometrySessionGroup.from_catalog(
        pd.read_parquet(SESSIONS_FPATH), one=_get_default_connection(),
        h5_dir=SESSIONS_H5_DIR)
    # The encoding analysis's scope (scripts/response_encoding.py)
    group.filter_sessions(session_types=('biased', 'ephys'))
    traces = {window: window_traces(group, window)
              for window in {window for window, _ in COLUMNS.values()}}
    fig = plot_grid(traces, group.recordings)
    fig.savefig(OUT_FPATH, dpi=FIGURE_DPI, bbox_inches='tight')
    print(f"Saved {OUT_FPATH}")


if __name__ == '__main__':
    main()
