"""
COSYNE 2027 Figure 1

The abstract's one composite figure (`abstracts/COSYNE2027/main.tex`), drawn
from the stored result tables, the session store and the existing drawers. No
model is refitted. Panels follow `abstracts/COSYNE2027/figure_requests.md`;
design in `specs/cosyne2027-figure.md`.

Output:
    abstracts/COSYNE2027/fig/figure1.{svg,pdf}
    abstracts/COSYNE2027/fig/icons/*.png   — icon crops, exported once

Usage (from the repository root):
    python -m scripts.cosyne2027_figure
"""
import subprocess
from collections.abc import Iterable, Iterator

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from iblnm.config import (
    BEHAVIOR_QC_BLOCKERS, DDM_HMM_K, PROJECT_ROOT, RESPONSES, RESPONSES_DIR,
    SESSIONS_FPATH, SESSIONS_H5_DIR, STIM_ONSET_EVENT, TARGETNM_COLORS,
    TARGETNM2POSITION,
)
from iblnm.data import PhotometrySessionGroup
from iblnm.io import _get_default_connection
from iblnm.vis import (
    _persession_target_grid, draw_state_chronometric, draw_state_encoding_panel,
    draw_state_psychometric,
)
from scripts.ddm_hmm_overview import (
    _state_curves, behavioral_frame, build_state_param_table,
    load_session_states,
)
from scripts.responses import (
    _cohort_recordings, condition_traces, read_result_frames, result_paths,
)

OUT_DIR = PROJECT_ROOT / 'abstracts/COSYNE2027/fig'
ICON_DIR = OUT_DIR / 'icons'
ICONS_SRC = PROJECT_ROOT / 'figures/icons'
DDM_HMM_VALUES_FPATH = PROJECT_ROOT / 'results/ddm-hmm/encoding_values.parquet'

FIGURE_WIDTH = 7.4  # inches, the abstract's text width
FONT_SIZE = 7

TARGETS = sorted(('VTA-DA', 'SNc-DA', 'DR-5HT', 'LC-NE', 'NBM-ACh'),
                 key=TARGETNM2POSITION.get)
CRE_LINES = {'VTA-DA': 'DAT-Cre', 'SNc-DA': 'DAT-Cre', 'DR-5HT': 'SERT-Cre',
             'LC-NE': 'DbH/TH-Cre', 'NBM-ACh': 'ChAT-Cre'}

# Icon crop -> (source SVG, Inkscape export selector). Brains are the
# per-population sagittal groups of targets.svg; the task cartoon is a page
# area of task.svg, whose cartoon is not one group.
ICON_EXPORTS = {
    'VTA-DA': ('targets.svg', ['--export-id=g162377-0', '--export-id-only']),
    'SNc-DA': ('targets.svg', ['--export-id=g162389-4', '--export-id-only']),
    'DR-5HT': ('targets.svg', ['--export-id=g162365-9', '--export-id-only']),
    'LC-NE': ('targets.svg', ['--export-id=g31163-9', '--export-id-only']),
    'NBM-ACh': ('targets.svg', ['--export-id=g31257-8', '--export-id-only']),
    'task': ('task.svg', ['--export-area=0:60:420:600']),
}
ICON_DPI = 600

# Panel B rows: (event, predictor, label); panel C rows: (outcome, predictor,
# label), model `joint`. Main effects the text discusses.
ENCODING_ROWS = [('stimOnTrigger_times', 'contrast', 'contrast'),
                 ('stimOnTrigger_times', 'side', 'stim. side'),
                 ('stimOnTrigger_times', 'log_reaction_time', 'reaction time'),
                 ('feedback_times', 'reward', 'reward')]
PREDICTION_ROWS = [('log_reaction_time', 'baseline', 'RT ~\nbaseline'),
                   ('log_reaction_time', 'stimulus_slope', 'RT ~\nearly slope'),
                   ('accuracy', 'baseline', 'accuracy ~\nbaseline')]
CAUSAL_DIR = PROJECT_ROOT / 'results/baseline'
UNIQUE_VARIANCE_LABEL = 'unique ΔR² above swap null'

# Engagement rank 1 (most engaged) to 3 (least), one ramp, kept apart from
# the population colors.
STATE_RANK_COLORS = ('#1a1a1a', '#7a7a7a', '#bdbdbd')
RANK_LABELS = ('engaged', 'intermediate', 'disengaged')

EXAMPLE_SUBJECT = 'ZFM-04022'  # VTA-DA

# Panel G rows: (measure, quantity, param, label), as encoding_stats.csv keys
# them; PC1 is the disengagement axis.
STATE_ROWS = [('baseline', 'magnitude', 'PC1', 'baseline ~ PC1'),
              ('stimulus', 'magnitude', 'PC1', 'stimulus ~ PC1'),
              ('feedback', 'magnitude', 'PC1', 'feedback ~ PC1'),
              ('stimulus', 'outcome', 'PC1', 'stim. outcome ~ PC1'),
              ('stimulus', 'contrast', 'PC1', 'stim. contrast ~ PC1'),
              ('stimulus', 'magnitude', 'k', 'stimulus ~ k'),
              ('feedback', 'side', 'contra_bias', 'fb. side ~ contra bias')]
STATE_ALPHA = 0.05

TRACE_TARGETS = ('VTA-DA', 'NBM-ACh')
TRACE_XLIM = (-0.5, 1.0)  # seconds from stimulus onset
DDM_HMM_STATS_FPATH = PROJECT_ROOT / 'results/ddm-hmm/encoding_stats.csv'


def engagement_ranks(values: pd.DataFrame) -> pd.DataFrame:
    """Rank each mouse's DDM states from most to least engaged.

    State labels are not aligned across mice, so states are compared by their
    position on PC1 (the disengagement axis: lower drift gain, higher bound,
    stronger bias) within the mouse. Rank 1 is the lowest PC1, the most
    engaged state.

    Parameters
    ----------
    values : pandas.DataFrame
        ``encoding_values.parquet`` rows (or any frame with ``mouse``,
        ``state`` and ``PC1``); a (mouse, state) may repeat.

    Returns
    -------
    pandas.DataFrame
        One row per (mouse, state): ``mouse``, ``state``, ``PC1``, ``rank``.
    """
    states = values[['mouse', 'state', 'PC1']].drop_duplicates(['mouse', 'state'])
    return states.assign(
        rank=states.groupby('mouse')['PC1'].rank(method='first').astype(int)
    ).reset_index(drop=True)


def state_colors(ranks: pd.DataFrame, mouse: str) -> dict[int, str]:
    """One mouse's state -> ``STATE_RANK_COLORS`` entry by engagement rank."""
    mouse_ranks = ranks[ranks['mouse'] == mouse]
    return {int(state): STATE_RANK_COLORS[rank - 1]
            for state, rank in zip(mouse_ranks['state'], mouse_ranks['rank'])}


def state_rho_matrix(stats: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Panel G's ρ and q-value grids, as ``encoding_stats.csv`` stores them.

    Returns
    -------
    rho, q : pandas.DataFrame
        Rows ``STATE_ROWS`` labels, columns ``TARGETS``.
    """
    keys = ['measure', 'quantity', 'param']
    labels = pd.DataFrame(STATE_ROWS, columns=[*keys, 'label'])
    cells = labels.merge(stats, on=keys)
    grids = [cells.pivot(index='label', columns='target_NM', values=value)
             .reindex(index=labels['label'], columns=TARGETS)
             for value in ('rho', 'q_value')]
    return grids[0], grids[1]


def masked_recordings(recordings: Iterable, masking_events: list[str]) -> Iterator:
    """Mask each recording's stored cut past ``masking_events``, leaving its
    baseline in place.

    ``responses.condition_traces`` either masks *and* baseline-subtracts or
    does neither. Panel F needs the pre-stimulus level kept (the text claims
    it is higher in disengaged states) while the later events stay out of the
    window, so the cut is masked here and then read with ``correct=False``.

    Parameters
    ----------
    recordings : iterable of (pandas.Series, PhotometrySession)
        As ``responses._cohort_recordings`` yields them.
    masking_events : list of str
        Trials-table columns past which samples are blanked.

    Yields
    ------
    (pandas.Series, PhotometrySession)
        The same pairs, the session's cut for the row's region replaced by its
        masked copy.
    """
    for rec, ps in recordings:
        region = rec['brain_region']
        ps.photometry_responses[region] = ps.mask_subsequent_events(
            ps.photometry_responses[region], masking_events)
        yield rec, ps


def label_engagement(trials: pd.DataFrame, ranks: pd.DataFrame) -> pd.DataFrame:
    """Keep trials in each mouse's most and least engaged state, labelled.

    Parameters
    ----------
    trials : pandas.DataFrame
        Per-trial rows carrying ``subject`` and the DDM ``state``.
    ranks : pandas.DataFrame
        :func:`engagement_ranks` output.

    Returns
    -------
    pandas.DataFrame
        ``trials`` rows in rank 1 or 3, plus ``engagement`` ('engaged' or
        'disengaged'); the intermediate state's trials are dropped.
    """
    extremes = {1: RANK_LABELS[0], len(RANK_LABELS): RANK_LABELS[-1]}
    labels = ranks.assign(engagement=ranks['rank'].map(extremes)).dropna(
        subset=['engagement']).rename(columns={'mouse': 'subject'})
    return trials.merge(labels[['subject', 'state', 'engagement']],
                        on=['subject', 'state'])


def dataset_counts(ols: pd.DataFrame) -> pd.DataFrame:
    """Mice and sessions per target-NM in a model's per-recording rows.

    Returns
    -------
    pandas.DataFrame
        ``target_NM``, ``mice``, ``sessions``, one row per target-NM.
    """
    return (ols.groupby('target_NM')
            .agg(mice=('subject', 'nunique'), sessions=('eid', 'nunique'))
            .reset_index())


def coefficient_signs(fits: pd.DataFrame) -> pd.DataFrame:
    """Direction of each causal effect: the sign of the median per-recording
    coefficient in the ``joint`` model.

    Unique variance is unsigned, so panel C marks direction separately: "+"
    where more activity predicts a larger outcome (slower reaction, more
    correct), "−" otherwise.

    Returns
    -------
    pandas.DataFrame
        ``target_NM``, ``outcome``, ``predictor``, ``sign``.
    """
    medians = (fits[fits['model'] == 'joint']
               .groupby(['target_NM', 'outcome', 'predictor'])['coef']
               .median().reset_index())
    return medians.assign(sign=np.where(medians['coef'] > 0, '+', '−'))[
        ['target_NM', 'outcome', 'predictor', 'sign']]


# =========================================================================
# I/O and layout
# =========================================================================

def export_icons() -> dict[str, np.ndarray]:
    """Crop each icon out of its SVG with Inkscape, once, and read them all.

    Returns
    -------
    dict of str to numpy.ndarray
        Icon name (``ICON_EXPORTS`` key) -> RGBA image.
    """
    ICON_DIR.mkdir(parents=True, exist_ok=True)
    for name, (svg, selector) in ICON_EXPORTS.items():
        png = ICON_DIR / f'{name}.png'
        if not png.exists():
            subprocess.run(['inkscape', str(ICONS_SRC / svg), *selector,
                            f'--export-dpi={ICON_DPI}', '-o', str(png)],
                           check=True, capture_output=True)
    return {name: plt.imread(ICON_DIR / f'{name}.png') for name in ICON_EXPORTS}


def layout() -> tuple[plt.Figure, dict]:
    """The figure and every panel's axes, keyed by panel letter.

    Row 1: A (task + five brains), B (four rows), C (three rows). Row 2: D
    (psychometric over chronometric), E, F (two populations), G, H. Each value
    is an array of axes, shaped as the panel's drawer expects.
    """
    fig = plt.figure(figsize=(FIGURE_WIDTH, 5.4), layout='constrained')
    top, bottom = fig.subfigures(2, 1, height_ratios=[1.15, 1])
    a, b, c = top.subfigures(1, 3, width_ratios=[3, 2.3, 2.1])
    d, e, f, g, h = bottom.subfigures(1, 5,
                                      width_ratios=[1.2, 1.2, 1.8, 2.3, 1.2])
    panels = {
        'A': a.subplot_mosaic([['task', *TARGETS[:2]], TARGETS[2:]]),
        'B': b.subplots(4, 1, sharex=True, squeeze=False),
        'C': c.subplots(3, 1, sharex=True, squeeze=False),
        'D': d.subplots(2, 1, squeeze=False),
        'E': e.subplots(1, 1, squeeze=False),
        'F': f.subplots(1, 2, sharey=True, squeeze=False),
        'G': g.subplots(1, 1, squeeze=False),
        'H': h.subplots(1, 1, squeeze=False),
    }
    for letter, subfig in zip('ABCDEFGH', (a, b, c, d, e, f, g, h)):
        subfig.text(0, 1, letter, fontweight='bold', fontsize=FONT_SIZE + 2,
                    ha='left', va='top')
    return fig, panels


def draw_panel_a(axes: dict, icons: dict, counts: pd.DataFrame) -> None:
    """Task cartoon and one brain per population, labelled with its Cre line
    and its mice and sessions in the population's color."""
    counts = counts.set_index('target_NM')
    for name, ax in axes.items():
        ax.imshow(icons[name])
        ax.set_axis_off()
        if name in counts.index:
            row = counts.loc[name]
            ax.text(0.5, -0.02, f"{name} · {CRE_LINES[name]}\n"
                    f"{row['mice']} mice · {row['sessions']} sessions",
                    color=TARGETNM_COLORS[name], fontsize=FONT_SIZE - 1,
                    ha='center', va='top', transform=ax.transAxes)


def _shrink_marks(ax: plt.Axes) -> None:
    """Scale the violin grid's marks, sized for a full-page figure, to the
    abstract's 7 pt figure (artists named by their ``gid``)."""
    for artist in ax.collections:
        match artist.get_gid():
            case 'pooled':
                artist.set_sizes([10])
                artist.set_linewidth(0.5)
            case 'mice':
                artist.set_sizes([4])
                artist.set_linewidth(0.5)
            case 'interval':
                artist.set_linewidth(1.2)


def draw_panel_d(axes: np.ndarray, curves: dict, colors: dict[int, str],
                 ranks: dict[int, int]) -> None:
    """Example mouse: psychometric over chronometric, states colored and
    named by engagement rank (``ranks``: state -> rank)."""
    psych_ax, chrono_ax = axes[:, 0]
    draw_state_psychometric(psych_ax, curves['psychometric'], state_colors=colors)
    draw_state_chronometric(chrono_ax, curves['chronometric'], state_colors=colors)
    chrono_ax.set_yscale('log')
    for points in psych_ax.collections:
        points.set_sizes([6])
    psych_ax.legend(handles=[
        Line2D([], [], color=colors[state], marker='o', markersize=3,
               linestyle='', label=RANK_LABELS[ranks[state] - 1])
        for state in sorted(ranks, key=ranks.get)],
        loc='lower right', frameon=False, handletextpad=0.2, borderaxespad=0)
    chrono_ax.legend(handles=chrono_ax.get_legend().legend_handles,
                     frameon=False, handlelength=1.5, borderaxespad=0)
    for line in chrono_ax.lines:
        line.set_markersize(2)
    psych_ax.set_xlabel('')
    psych_ax.set_title(EXAMPLE_SUBJECT)
    for ax in axes[:, 0]:
        ax.tick_params(labelsize=FONT_SIZE - 1)
        ax.xaxis.label.set_size(FONT_SIZE)
        ax.yaxis.label.set_size(FONT_SIZE)


def draw_panel_e(ax: plt.Axes, values: pd.DataFrame) -> None:
    """Every mouse's states in drift gain × bound, colored by PC1, a mouse's
    states joined in PC1 order."""
    states = (values.drop_duplicates(['mouse', 'state'])
              .sort_values(['mouse', 'PC1']))
    for _, mouse_states in states.groupby('mouse'):
        ax.plot(mouse_states['k'], mouse_states['B'], color='0.8',
                linewidth=0.5, zorder=1)
    limit = states['PC1'].abs().max()
    points = ax.scatter(states['k'], states['B'], c=states['PC1'], s=6,
                        cmap='coolwarm', vmin=-limit, vmax=limit, zorder=2)
    ax.figure.colorbar(points, ax=ax, label='PC1', shrink=0.8, aspect=30)
    ax.set_xlabel('drift gain k')
    ax.set_ylabel('bound B')


def draw_panel_g(ax: plt.Axes, rho: pd.DataFrame, q: pd.DataFrame) -> None:
    """ρ heatmap, cells with q < ``STATE_ALPHA`` outlined."""
    image = ax.imshow(rho.to_numpy(), cmap='RdBu_r', vmin=-1, vmax=1,
                      aspect='auto')
    for row, col in zip(*np.nonzero((q < STATE_ALPHA).to_numpy())):
        ax.add_patch(Rectangle((col - 0.5, row - 0.5), 1, 1, fill=False,
                               edgecolor='k', linewidth=1))
    ax.set_yticks(range(len(rho)), rho.index)
    # Region names only; the population is the tick color.
    ax.set_xticks(range(len(TARGETS)), [t.split('-')[0] for t in TARGETS],
                  rotation=90)
    for tick, target_nm in zip(ax.get_xticklabels(), TARGETS):
        tick.set_color(TARGETNM_COLORS[target_nm])
    ax.figure.colorbar(image, ax=ax, label='ρ', shrink=0.8, aspect=30,
                       ticks=[-1, 0, 1])


def draw_panel_h(ax: plt.Axes, values: pd.DataFrame,
                 ranks: pd.DataFrame) -> None:
    """VTA-DA stimulus contrast coding against PC1, one line per recording,
    states colored by engagement rank."""
    cell = values[(values['target_NM'] == 'VTA-DA')
                  & (values['measure'] == 'stimulus')
                  & (values['quantity'] == 'contrast')]
    rank = cell.merge(ranks[['mouse', 'state', 'rank']], on=['mouse', 'state'],
                      how='left')['rank'].set_axis(cell.index)
    draw_state_encoding_panel(
        ax, cell, 'PC1', TARGETNM_COLORS['VTA-DA'],
        dict.fromkeys(cell['recording'], 'o'),
        rank.map(lambda r: STATE_RANK_COLORS[r - 1]))
    ax.axhline(0, color='gray', linestyle='--', linewidth=0.5)
    ax.set_xlabel('PC1')
    ax.set_ylabel('VTA-DA contrast coding (SD)')


def draw_panel_f(axes: np.ndarray, traces: pd.DataFrame) -> None:
    """One axes per ``TRACE_TARGETS``: engaged and disengaged mean ± s.e.m."""
    colors = {RANK_LABELS[0]: STATE_RANK_COLORS[0],
              RANK_LABELS[-1]: STATE_RANK_COLORS[-1]}
    traces = traces[traces['time'].between(*TRACE_XLIM)]
    for ax, target_nm in zip(axes[0], TRACE_TARGETS):
        for engagement, color in colors.items():
            trace = traces[(traces['target_NM'] == target_nm)
                           & (traces['engagement'] == engagement)
                           ].sort_values('time')
            ax.fill_between(trace['time'], trace['mean'] - trace['sem'],
                            trace['mean'] + trace['sem'], color=color,
                            alpha=0.3, linewidth=0)
            ax.plot(trace['time'], trace['mean'], color=color, linewidth=1,
                    label=engagement)
        ax.axvline(0, color='gray', linestyle='--', linewidth=0.5)
        ax.set_xlim(TRACE_XLIM)
        ax.set_title(target_nm, color=TARGETNM_COLORS[target_nm])
    axes[0, 0].figure.supxlabel('time from stimulus (s)', fontsize=FONT_SIZE)
    axes[0, 0].set_ylabel('GCaMP (z)')
    axes[0, -1].legend(frameon=False, loc='upper right', handlelength=1,
                       borderaxespad=0)


def draw_violin_rows(axes: np.ndarray, fits: pd.DataFrame, table: pd.DataFrame,
                     rows: list[tuple[str, str, str]], column_col: str) -> None:
    """One ``vis._persession_target_grid`` row per (column value, predictor),
    populations side by side, each row on its own y-scale.

    Parameters
    ----------
    axes : numpy.ndarray
        ``(len(rows), 1)`` axes.
    fits : pandas.DataFrame
        Per-recording fits, carrying ``column_col``.
    table : pandas.DataFrame
        Per-target pooled table, keyed on ``target_NM``, ``column_col`` and
        ``predictor``.
    rows : list of tuple
        ``(column value, predictor, row label)``, top to bottom.
    column_col : str
        ``'event'`` for the response models, ``'outcome'`` for the causal ones.
    """
    for r, (column, predictor, label) in enumerate(rows):
        _persession_target_grid(
            fits, None, [(label, 'delta_r2_above_null', predictor)], '',
            group_col='target_NM', group_order=TARGETS,
            select={column_col: column}, pvalues=table, column_col=column_col,
            axes=axes[r:r + 1], annotate=False)
        ax = axes[r, 0]
        ax.set_title('')
        ax.set_ylabel(label, fontsize=FONT_SIZE)
        ax.tick_params(labelsize=FONT_SIZE - 1)
        _shrink_marks(ax)
        ax.label_outer()
    axes[0, 0].figure.suptitle(UNIQUE_VARIANCE_LABEL, fontsize=FONT_SIZE)


def draw_signs(axes: np.ndarray, signs: pd.DataFrame,
               rows: list[tuple[str, str, str]]) -> None:
    """Write each population's effect direction above its slot in panel C."""
    signs = signs.set_index(['outcome', 'predictor', 'target_NM'])['sign']
    for ax, (outcome, predictor, _) in zip(axes[:, 0], rows):
        for slot, target_nm in enumerate(TARGETS):
            ax.text(slot, 1.0, signs[(outcome, predictor, target_nm)],
                    transform=ax.get_xaxis_transform(), ha='center',
                    va='bottom', color=TARGETNM_COLORS[target_nm])


# =========================================================================
# Main
# =========================================================================

def analysis_group(one) -> PhotometrySessionGroup:
    """The responses analysis's scope (``scripts/responses.py → main``)."""
    group = PhotometrySessionGroup.from_catalog(
        pd.read_parquet(SESSIONS_FPATH), one=one, h5_dir=SESSIONS_H5_DIR)
    group.filter_sessions(session_types=('biased', 'ephys'))
    group.deduplicate()
    return group


def response_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stimulus and feedback OLS fits and per-target tables, concatenated."""
    windows = [RESPONSES_DIR / window for window in ('stimulus', 'feedback')]
    fits = pd.concat([pd.read_parquet(result_paths(d)['ols']) for d in windows])
    table = pd.concat([pd.read_csv(d / 'ols_models_target.csv') for d in windows])
    return fits, table


def causal_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Joint-model causal fits and per-target tables for panel C's outcomes."""
    outcomes = sorted({outcome for outcome, _, _ in PREDICTION_ROWS})
    fits = pd.concat([pd.read_parquet(CAUSAL_DIR / f'causal_models_{o}.parquet')
                      for o in outcomes])
    table = pd.concat([pd.read_csv(CAUSAL_DIR / f'causal_target_{o}.csv')
                       for o in outcomes])
    return (fits[fits['model'] == 'joint'], table[table['model'] == 'joint'])


def example_curves(one) -> dict:
    """``EXAMPLE_SUBJECT``'s per-state psychometric and chronometric frames,
    over every session its fit covers, scoped as
    ``scripts/ddm_hmm_overview.py``'s behavioral figure."""
    catalog = pd.read_parquet(SESSIONS_FPATH)
    group = PhotometrySessionGroup.from_catalog(
        catalog[catalog['subject'] == EXAMPLE_SUBJECT], one=one,
        h5_dir=SESSIONS_H5_DIR)
    group.filter_sessions(session_types=('biased', 'ephys'),
                          qc_blockers=BEHAVIOR_QC_BLOCKERS, photometry_qc=False)
    group.deduplicate()
    fits = [fit for fit in group.process(load_session_states, k=DDM_HMM_K)
            if fit is not None]
    frame = pd.concat([behavioral_frame(fit['trials'], fit['attrs'])[0]
                       for fit in fits], ignore_index=True)
    frame = frame.assign(rt=frame['response_times'] - frame[STIM_ONSET_EVENT])
    print(f'{EXAMPLE_SUBJECT}: {len(fits)} sessions, {len(frame)} trials')
    return _state_curves(frame, build_state_param_table(frame))


def state_traces(group: PhotometrySessionGroup,
                 ranks: pd.DataFrame) -> pd.DataFrame:
    """Stimulus-locked traces of ``TRACE_TARGETS`` in each mouse's most and
    least engaged state, mean ± s.e.m. over mice.

    Narrows ``group`` to the trace targets. The trials are those the stimulus
    model fitted (its stored magnitude table), each given its DDM state;
    traces are masked past feedback and not baseline-subtracted
    (:func:`masked_recordings`), averaged within mouse × state, then over mice.

    Returns
    -------
    pandas.DataFrame
        ``target_NM``, ``event``, ``engagement``, ``time``, ``mean``, ``sem``,
        ``n`` (mice).
    """
    group.filter_sessions(session_types=('biased', 'ephys'),
                          targetnms=list(TRACE_TARGETS))
    group.deduplicate()
    fits = [fit for fit in group.process(load_session_states, k=DDM_HMM_K)
            if fit is not None]
    states = pd.concat([behavioral_frame(fit['trials'], fit['attrs'])[0]
                        for fit in fits], ignore_index=True)
    magnitudes = read_result_frames(
        group, {'magnitudes': result_paths(RESPONSES_DIR / 'stimulus')['magnitudes']}
    )['magnitudes']
    trials = label_engagement(
        magnitudes.merge(states[['eid', 'trial', 'state']], on=['eid', 'trial']),
        ranks)
    masking = RESPONSES['stimulus']['masking_events']
    return condition_traces(
        masked_recordings(_cohort_recordings(group, group.recordings), masking),
        trials, masking, mode='subject', correct=False,
        group_cols=['target_NM', 'event', 'engagement', 'time'])


def load_store_data(one) -> dict:
    """Everything read from the session store: panel A's counts, D's curves
    and F's traces. The slow part of a run; the rest reads result tables."""
    group = analysis_group(one)
    stim_ols = pd.read_parquet(result_paths(RESPONSES_DIR / 'stimulus')['ols'])
    # Counted through the group, so a session counts only if the analysis
    # filters admit it; it must match the model's own table.
    counts = dataset_counts(group.filter_to_recordings(stim_ols))
    if not counts.equals(dataset_counts(stim_ols)):
        raise ValueError('Group scope disagrees with the stimulus model:\n'
                         f'{counts}\nvs\n{dataset_counts(stim_ols)}')
    print(counts.to_string(index=False))
    ranks = engagement_ranks(pd.read_parquet(DDM_HMM_VALUES_FPATH))
    return {'counts': counts, 'curves': example_curves(one),
            'traces': state_traces(group, ranks)}


def render(store: dict) -> plt.Figure:
    """Draw every panel; ``store`` is :func:`load_store_data`'s output."""
    plt.rcParams.update({'font.size': FONT_SIZE, 'axes.titlesize': FONT_SIZE,
                         'axes.labelsize': FONT_SIZE,
                         'xtick.labelsize': FONT_SIZE - 1,
                         'ytick.labelsize': FONT_SIZE - 1,
                         'legend.fontsize': FONT_SIZE - 1,
                         'svg.fonttype': 'none', 'pdf.fonttype': 42})
    fig, panels = layout()
    draw_panel_a(panels['A'], export_icons(), store['counts'])
    ols, ols_table = response_tables()
    draw_violin_rows(panels['B'], ols, ols_table, ENCODING_ROWS, 'event')
    causal, causal_table = causal_tables()
    draw_violin_rows(panels['C'], causal, causal_table, PREDICTION_ROWS,
                     'outcome')
    draw_signs(panels['C'], coefficient_signs(causal), PREDICTION_ROWS)
    values = pd.read_parquet(DDM_HMM_VALUES_FPATH)
    ranks = engagement_ranks(values)
    example = ranks[ranks['mouse'] == EXAMPLE_SUBJECT]
    draw_panel_d(panels['D'], store['curves'],
                 state_colors(ranks, EXAMPLE_SUBJECT),
                 dict(zip(example['state'], example['rank'])))
    draw_panel_e(panels['E'][0, 0], values)
    draw_panel_f(panels['F'], store['traces'])
    draw_panel_g(panels['G'][0, 0],
                 *state_rho_matrix(pd.read_csv(DDM_HMM_STATS_FPATH)))
    draw_panel_h(panels['H'][0, 0], values, ranks)
    return fig


def main() -> None:
    fig = render(load_store_data(_get_default_connection()))
    for ext in ('svg', 'pdf'):
        fig.savefig(OUT_DIR / f'figure1.{ext}')
    print(f'Saved {OUT_DIR}/figure1.{{svg,pdf}}')


if __name__ == '__main__':
    main()
