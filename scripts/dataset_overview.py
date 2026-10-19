"""
Dataset Overview

Follows every catalogued recording through the attrition flow of one
`filter_sessions` call and draws where each one leaves it.

Outputs, in figures/dataset_overview/:
    0_attrition.svg          Sankey: recordings through each flow step, the
                             survivors split by session group and pose quality
    {n}_{stage}.svg          one session matrix per flow stage, the starting
                             band faded and the stage's survivors solid
    target_overview.svg      surviving recordings per target, TARGETNMS_TO_ANALYZE
    mouse_overview.svg       mice per target over the same recordings
    valid_sessions.svg       the same recordings, one row per fiber, sessions
                             packed left with no gaps
and the unified error log at config.ERRORS_FPATH.

Matrices have one row per fiber. The Sankey and the stage matrices are colored
by `config.SESSION_GROUPS`; the barplots and the valid-session grid by
`config.TARGETNM_COLORS`, training faded and proficient opaque.

Usage:
    python scripts/dataset_overview.py
"""
import sys

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from iblnm.config import (
    ERRORS_FPATH, FIGURE_DPI, PHOTOMETRY_QC_THRESHOLDS, POSE_QC_THRESHOLDS,
    PROJECT_ROOT, SESSION_GROUPS, SESSIONS_FPATH, SESSIONS_H5_DIR,
    TARGETNM2POSITION, TARGETNM_COLORS, TARGETNMS_TO_ANALYZE, VALID_TARGETNMS,
)
from iblnm.data import PhotometrySessionGroup, _clears_thresholds
from iblnm.util import concat_logs, deduplicate_log, label_session_groups
from iblnm.vis import (
    fiber_label, mouse_overview_barplot, plot_attrition_flow,
    session_overview_matrix, set_plotsize, target_overview_barplot,
)

FIGURES_DIR = PROJECT_ROOT / 'figures/dataset_overview'

# Session types the `session_type` mask removes before the starting band
PRE_START_SESSION_TYPES = ('histology',)
# The rest of that mask's removals, one flow branch per entry, in flow order
SESSION_TYPE_STEPS = {
    'invalid session type': ('',),
    'habituation': ('habituation',),
    'passive': ('passive',),
    'other task': ('advanced', 'neuromodulator'),
}
POSE_LABELS = ('pose', 'no pose')
# Session group -> alpha in the target-colored figures; 0.5 matches the faded
# layer of `session_overview_matrix`
GROUP_ALPHA = {'training': 0.5, 'proficient': 1.0}
# Matrix height per fiber row, cm: room for one tick label each
MATRIX_ROW_CM = 0.4


def flow_stages(group: PhotometrySessionGroup) -> list[tuple[str, pd.DataFrame]]:
    """The recordings left at each stage of the group's last `filter_sessions`.

    The starting band is what survives the excluded-subject and target-NM
    masks and is not a `PRE_START_SESSION_TYPES` session. The `session_type`
    mask is split into one stage per `SESSION_TYPE_STEPS` entry; every later
    `filter_masks` column is a stage of its own.

    Returns
    -------
    list of (str, pandas.DataFrame)
        ``('start', band)``, then ``(step, survivors)`` per step in flow order.

    Raises
    ------
    ValueError
        If the `session_type` mask removed a session type no step names, so
        the branches would not account for it.
    """
    band = group.recordings_after('target_NM')
    band = band[~band['session_type'].isin(PRE_START_SESSION_TYPES)]
    stages = [('start', band)]
    for label, session_types in SESSION_TYPE_STEPS.items():
        band = band[~band['session_type'].isin(session_types)]
        stages.append((label, band))
    unbranched = set(band['session_type']) - set(
        group.recordings_after('session_type')['session_type'])
    if unbranched:
        raise ValueError(f"No flow step for session types {sorted(unbranched)}")
    masks = list(group.filter_masks.columns)
    stages += [(step, group.recordings_after(step))
               for step in masks[masks.index('session_type') + 1:]]
    return stages


def pose_splits(recordings: pd.DataFrame) -> dict[str, dict[str, int]]:
    """Recordings per `SESSION_GROUPS` group and pose quality.

    A recording has good pose when it clears `POSE_QC_THRESHOLDS`; one with
    no stored paw-wheel check has NaN there and counts as ``'no pose'``.
    """
    pose = np.where(_clears_thresholds(recordings, POSE_QC_THRESHOLDS),
                    *POSE_LABELS)
    counts = (pd.crosstab(recordings['session_group'].to_numpy(), pose)
              .reindex(index=list(SESSION_GROUPS), columns=list(POSE_LABELS),
                       fill_value=0))
    return {group: {label: int(n) for label, n in row.items()}
            for group, row in counts.iterrows()}


def flow_counts(group: PhotometrySessionGroup) -> tuple[int, list, dict]:
    """Sankey counts for the group's last `filter_sessions` call.

    Returns
    -------
    n_start : int
        Recordings in the starting band.
    steps : list of (str, int)
        Recordings each step removes, in flow order, zeros included.
    splits : dict
        ``{group: {pose_label: n}}`` over the surviving recordings.
    """
    labels, tables = zip(*flow_stages(group))
    sizes = [len(recordings) for recordings in tables]
    steps = [(label, before - after)
             for label, before, after in zip(labels[1:], sizes, sizes[1:])]
    return sizes[0], steps, pose_splits(group.recordings)


def pack_sessions(recordings: pd.DataFrame) -> tuple[pd.DataFrame, list]:
    """Lay each fiber's sessions side by side with no gaps between them.

    Returns
    -------
    packed : pandas.DataFrame
        ``recordings`` with ``packed_n``, the session's rank by
        ``start_time`` within its fiber, from 0.
    row_order : list of str
        `fiber_label` values grouped by target in `TARGETNM2POSITION` order,
        then by the subject's first session.
    """
    fiber = fiber_label(recordings)
    packed = recordings.assign(packed_n=recordings.groupby(fiber)['start_time']
                               .rank(method='first').astype(int) - 1)
    rows = recordings.assign(
        fiber=fiber,
        position=recordings['target_NM'].map(TARGETNM2POSITION),
        first_start=recordings.groupby('subject')['start_time'].transform('min'))
    row_order = list(rows.sort_values(['position', 'first_start', 'fiber'])
                     ['fiber'].unique())
    return packed, row_order


def size_matrix(ax: plt.Axes, recordings: pd.DataFrame) -> None:
    """Fix a session matrix's axes to `MATRIX_ROW_CM` per fiber row."""
    set_plotsize(w=48, h=MATRIX_ROW_CM * fiber_label(recordings).nunique(),
                 ax=ax)


def save(ax: plt.Axes, name: str) -> None:
    ax.get_figure().savefig(FIGURES_DIR / name, dpi=FIGURE_DPI,
                            bbox_inches='tight')
    plt.close('all')


def plot_flow(group: PhotometrySessionGroup) -> None:
    """The Sankey, then one session matrix per flow stage."""
    n_start, steps, splits = flow_counts(group)
    colors = {label: spec['color'] for label, spec in SESSION_GROUPS.items()}
    ax = plot_attrition_flow(n_start, steps, splits, colors)
    ax.set_title(f'Recording attrition ({len(group.recordings)} kept)')
    set_plotsize(w=48, h=24, ax=ax)
    save(ax, '0_attrition.svg')

    stages = flow_stages(group)
    background = stages[0][1]
    for n, (label, survivors) in enumerate(stages, start=1):
        ax = session_overview_matrix(background, survivors)
        ax.set_title(f'After {label} ({len(survivors)} recordings, '
                     f"{survivors['eid'].nunique()} sessions)")
        size_matrix(ax, background)
        save(ax, f"{n}_{label.replace(' ', '_')}.svg")


def plot_targets(recordings: pd.DataFrame) -> None:
    """Recordings and mice per target, then the packed grid of valid sessions."""
    counts = (f"{len(recordings)} recordings, "
              f"{recordings['eid'].nunique()} sessions")

    ax = target_overview_barplot(recordings, group_alpha=GROUP_ALPHA)
    ax.set_title(f'Recordings by target ({counts})')
    set_plotsize(w=24, h=12, ax=ax)
    save(ax, 'target_overview.svg')

    ax = mouse_overview_barplot(recordings, min_sessions=1,
                                group_alpha=GROUP_ALPHA)
    ax.set_title(f'Mice by target ({counts})')
    set_plotsize(w=24, h=12, ax=ax)
    save(ax, 'mouse_overview.svg')

    # Every group is drawn faded and the opaque groups again on top, so the
    # matrix's two layers reproduce GROUP_ALPHA
    packed, row_order = pack_sessions(recordings)
    opaque = packed[packed['session_group'].map(GROUP_ALPHA) == 1]
    ax = session_overview_matrix(
        packed, opaque, columns='packed_n', color_by='target_NM',
        split_color_map={target: TARGETNM_COLORS[target]
                         for target in TARGETNMS_TO_ANALYZE},
        row_order=row_order)
    ax.set_xlabel('Valid session')
    ax.set_title(f'Valid sessions ({counts})')
    size_matrix(ax, packed)
    save(ax, 'valid_sessions.svg')


def main() -> None:
    if not SESSIONS_FPATH.exists():
        sys.exit(f"Sessions file not found: {SESSIONS_FPATH}")
    plt.ioff()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    group = PhotometrySessionGroup.from_catalog(
        pd.read_parquet(SESSIONS_FPATH), one=None, h5_dir=SESSIONS_H5_DIR)
    # Label the scanned catalog in place: rebuilding the group from a labelled
    # table would scan the store a second time.
    group._catalog = label_session_groups(group._catalog, SESSION_GROUPS)
    # Read before filtering, while the group still spans every session
    scanned_errors = group.collect_errors()

    group.filter_sessions(targetnms=VALID_TARGETNMS,
                          photometry_qc=PHOTOMETRY_QC_THRESHOLDS,
                          exclude_eids=False, min_performance=False,
                          required_contrasts=False)
    plot_flow(group)
    recordings = group.recordings
    plot_targets(recordings[recordings['target_NM'].isin(TARGETNMS_TO_ANALYZE)])

    df_errors = deduplicate_log(concat_logs([scanned_errors, group.duplicate_log]))
    ERRORS_FPATH.parent.mkdir(parents=True, exist_ok=True)
    df_errors.to_parquet(ERRORS_FPATH)
    print(f"\nSaved {len(df_errors)} error entries to {ERRORS_FPATH}")
    print(f"Figures saved to {FIGURES_DIR}")


if __name__ == '__main__':
    main()
