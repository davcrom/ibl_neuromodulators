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

from matplotlib.patches import Rectangle

from iblnm.config import (
    DDM_HMM_K, PROJECT_ROOT, RESPONSES, RESPONSES_DIR, SESSIONS_FPATH,
    SESSIONS_H5_DIR, TARGETNM_COLORS, TARGETNM2POSITION,
)
from iblnm.data import PhotometrySessionGroup
from iblnm.io import _get_default_connection
from iblnm.vis import _persession_target_grid, draw_state_encoding_panel
from scripts.ddm_hmm_overview import behavioral_frame, load_session_states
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

# Brain crop -> targets.svg group holding that population's sagittal section.
BRAIN_GROUPS = {'VTA-DA': 'g162377-0', 'SNc-DA': 'g162389-4',
                'DR-5HT': 'g162365-9', 'LC-NE': 'g31163-9',
                'NBM-ACh': 'g31257-8'}
CROP_DPI = 600

# DDM-HMM panels cropped from the published figure, as (x, y, width, height)
# in points from the page's top left, and the (width, height) in points of its
# own panel letter, blanked so the composite's letters are the only ones.
DDM_HMM_PDF = PROJECT_ROOT / 'figures/ddm-hmm-k3.pdf'
DDM_CROPS = {
    'C': ((219.8, 0.0, 298.6, 103.2), (11, 12)),    # its B: DDM traces per state
    'D': ((275.0, 119.0, 243.4, 125.8), (0, 0)),    # its D: posterior time course
    'E': ((0.0, 243.8, 273.6, 122.4), (11, 12)),    # its E: accuracy, RT by state
}

# Population grid columns: (panel, column, value, predictors, title). Panel A
# reads the response models, B the joint causal models; main effects the text
# discusses.
GRID_COLUMNS = [
    ('A', 'event', 'stimOnTrigger_times',
     ['contrast', 'side', 'log_reaction_time'], 'stimulus'),
    ('A', 'event', 'feedback_times', ['reward'], 'feedback'),
    ('B', 'outcome', 'log_reaction_time', ['baseline', 'stimulus_slope'],
     'reaction time'),
    ('B', 'outcome', 'accuracy', ['baseline'], 'accuracy'),
]
GRID_WIDTHS = [1.6, 3, 1, 2, 1]  # brain column, then one per predictor
PREDICTOR_LABELS = {'contrast': 'contrast', 'side': 'side',
                    'log_reaction_time': 'RT', 'reward': 'reward',
                    'baseline': 'baseline', 'stimulus_slope': 'slope'}
CAUSAL_DIR = PROJECT_ROOT / 'results/baseline'
UNIQUE_VARIANCE_LABEL = 'unique ΔR² above swap null'

# Engagement rank 1 (most engaged) to 3 (least), in the DDM-HMM figure's state
# colors, so its key reads for the whole figure.
STATE_RANK_COLORS = ('#0072b2', '#e69f00', '#009e73')
RANK_LABELS = ('engaged', 'intermediate', 'disengaged')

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

def export_crops() -> dict[str, np.ndarray]:
    """Crop the brains and the DDM-HMM panels once, then read them all.

    Brains come out of ``targets.svg`` by group (Inkscape); DDM-HMM panels out
    of ``ddm-hmm-k3.pdf`` by page region (pdftoppm), their own panel letter
    blanked to white.

    Returns
    -------
    dict of str to numpy.ndarray
        Target-NM or panel letter -> RGB(A) image.
    """
    ICON_DIR.mkdir(parents=True, exist_ok=True)
    for target_nm, group_id in BRAIN_GROUPS.items():
        png = ICON_DIR / f'{target_nm}.png'
        if not png.exists():
            subprocess.run(['inkscape', str(ICONS_SRC / 'targets.svg'),
                            f'--export-id={group_id}', '--export-id-only',
                            f'--export-dpi={CROP_DPI}', '-o', str(png)],
                           check=True, capture_output=True)
    for letter, (region, letter_box) in DDM_CROPS.items():
        png = ICON_DIR / f'ddm_hmm_{letter}.png'
        if not png.exists():
            _crop_pdf(region, letter_box, png)
    return ({t: plt.imread(ICON_DIR / f'{t}.png') for t in BRAIN_GROUPS}
            | {k: plt.imread(ICON_DIR / f'ddm_hmm_{k}.png') for k in DDM_CROPS})


def _crop_pdf(region: tuple, letter_box: tuple, png) -> None:
    """Rasterize one region of ``DDM_HMM_PDF`` (points) at ``CROP_DPI`` and
    blank the source's panel letter in its top-left ``letter_box`` (points)."""
    x, y, width, height = (round(v * CROP_DPI / 72) for v in region)
    subprocess.run(['pdftoppm', '-png', '-r', str(CROP_DPI), '-x', str(x),
                    '-y', str(y), '-W', str(width), '-H', str(height),
                    '-singlefile', str(DDM_HMM_PDF), str(png.with_suffix(''))],
                   check=True, capture_output=True)
    image = plt.imread(png)
    box_w, box_h = (round(v * CROP_DPI / 72) for v in letter_box)
    image[:box_h, :box_w] = 1.0
    plt.imsave(png, image)


def layout() -> tuple[plt.Figure, dict]:
    """The figure and every panel's axes.

    Row 1: the population grid (``'grid'``: five population rows × brain plus
    one column per ``GRID_COLUMNS`` entry) and the DDM-HMM crops C, D, E
    stacked. Row 2: F, G (two populations), H, I.
    """
    fig = plt.figure(figsize=(FIGURE_WIDTH, 5.1), layout='constrained')
    # Tight padding: constrained layout's defaults leave the population rows
    # and the stacked crops far apart.
    fig.get_layout_engine().set(h_pad=0.01, hspace=0.0, w_pad=0.02)
    top, bottom = fig.subfigures(2, 1, height_ratios=[3.3, 1.8])
    grid, ddm = top.subfigures(1, 2, width_ratios=[4.3, 3.1])
    f, g, h, i = bottom.subfigures(1, 4, width_ratios=[1.5, 2.4, 2.1, 1.5])
    crop_heights = [region[3] / region[2] for region, _ in DDM_CROPS.values()]
    panels = {
        'grid': grid.subplots(len(TARGETS), len(GRID_WIDTHS),
                              gridspec_kw={'width_ratios': GRID_WIDTHS}),
        **dict(zip(DDM_CROPS, ddm.subplots(
            len(DDM_CROPS), 1, gridspec_kw={'height_ratios': crop_heights}))),
        'F': f.subplots(1, 1, squeeze=False),
        'G': g.subplots(1, 2, sharey=True, squeeze=False),
        'H': h.subplots(1, 1, squeeze=False),
        'I': i.subplots(1, 1, squeeze=False),
    }
    for letter, subfig in zip('FGHI', (f, g, h, i)):
        subfig.text(0, 1, letter, fontweight='bold', fontsize=FONT_SIZE + 2,
                    ha='left', va='top')
    return fig, panels


def panel_letter(ax: plt.Axes, letter: str, x: float = -0.1) -> None:
    """Bold panel letter at the top left of ``ax``, outside the axes."""
    ax.text(x, 1.0, letter, transform=ax.transAxes, fontweight='bold',
            fontsize=FONT_SIZE + 2, ha='right', va='bottom')


def draw_brains(axes: np.ndarray, crops: dict, counts: pd.DataFrame) -> None:
    """One brain per population row, labelled vertically on its left with its
    Cre line and its mice and sessions in the population's color."""
    counts = counts.set_index('target_NM')
    for ax, target_nm in zip(axes, TARGETS):
        ax.imshow(crops[target_nm])
        ax.set_axis_off()
        row = counts.loc[target_nm]
        ax.text(0.0, 0.5, f"{target_nm}\n{CRE_LINES[target_nm]}\n"
                f"{row['mice']} mice\n{row['sessions']} sess.",
                color=TARGETNM_COLORS[target_nm], fontsize=FONT_SIZE - 1.5,
                rotation=90, ha='right', va='center', linespacing=1.0,
                transform=ax.transAxes)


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


def draw_state_space(ax: plt.Axes, values: pd.DataFrame) -> None:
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


def draw_state_heatmap(ax: plt.Axes, rho: pd.DataFrame, q: pd.DataFrame) -> None:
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


def draw_contrast_coding(ax: plt.Axes, values: pd.DataFrame,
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
    ax.set_ylabel('contrast coding (SD)')
    ax.set_title('VTA-DA', color=TARGETNM_COLORS['VTA-DA'])


def draw_state_traces(axes: np.ndarray, traces: pd.DataFrame) -> None:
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


def draw_grid_column(axes: np.ndarray, models: tuple[pd.DataFrame, pd.DataFrame],
                     column: tuple) -> None:
    """One ``GRID_COLUMNS`` entry down the population rows: per population, a
    ``vis._persession_target_grid`` of its predictors, on its own y-scale, so
    variables are compared within a population.

    Parameters
    ----------
    axes : numpy.ndarray
        One axes per ``TARGETS`` row.
    models : tuple of pandas.DataFrame
        Per-recording fits and the per-target pooled table they belong to.
    column : tuple
        ``(panel, column_col, value, predictors, title)``.
    """
    fits, table = models
    _, column_col, value, predictors, title = column
    for r, (ax, target_nm) in enumerate(zip(axes, TARGETS)):
        _persession_target_grid(
            fits, None, [(target_nm, 'delta_r2_above_null', None)], '',
            group_col='predictor', group_order=predictors,
            select={'target_NM': target_nm, column_col: value}, pvalues=table,
            column_col=column_col, axes=np.array([[ax]]), annotate=False)
        ax.set_title(title if r == 0 else '')
        ax.set_ylabel('')
        ax.tick_params(labelsize=FONT_SIZE - 1)
        ax.set_xticklabels([PREDICTOR_LABELS[p] for p in predictors]
                           if r == len(TARGETS) - 1 else [],
                           rotation=30, ha='right')
        _shrink_marks(ax)


def draw_signs(axes: np.ndarray, signs: pd.DataFrame, column: tuple) -> None:
    """Write each causal effect's direction above its slot, down one grid
    column."""
    signs = signs.set_index(['target_NM', 'outcome', 'predictor'])['sign']
    _, _, outcome, predictors, _ = column
    for ax, target_nm in zip(axes, TARGETS):
        for slot, predictor in enumerate(predictors):
            ax.text(slot, 1.0, signs[(target_nm, outcome, predictor)],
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
    """Joint-model causal fits and per-target tables for panel B's outcomes."""
    outcomes = [value for panel, _, value, _, _ in GRID_COLUMNS if panel == 'B']
    fits = pd.concat([pd.read_parquet(CAUSAL_DIR / f'causal_models_{o}.parquet')
                      for o in outcomes])
    table = pd.concat([pd.read_csv(CAUSAL_DIR / f'causal_target_{o}.csv')
                       for o in outcomes])
    return (fits[fits['model'] == 'joint'], table[table['model'] == 'joint'])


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
    """Everything read from the session store: the population counts and the
    state-split traces. The slow part of a run; the rest reads result tables
    and crops."""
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
    return {'counts': counts, 'traces': state_traces(group, ranks)}


def render(store: dict) -> plt.Figure:
    """Draw every panel; ``store`` is :func:`load_store_data`'s output."""
    plt.rcParams.update({'font.size': FONT_SIZE, 'axes.titlesize': FONT_SIZE,
                         'axes.labelsize': FONT_SIZE,
                         'xtick.labelsize': FONT_SIZE - 1,
                         'ytick.labelsize': FONT_SIZE - 1,
                         'legend.fontsize': FONT_SIZE - 1,
                         'svg.fonttype': 'none', 'pdf.fonttype': 42})
    fig, panels = layout()
    crops = export_crops()
    grid = panels['grid']
    draw_brains(grid[:, 0], crops, store['counts'])
    models = {'A': response_tables(), 'B': causal_tables()}
    for c, column in enumerate(GRID_COLUMNS, start=1):
        draw_grid_column(grid[:, c], models[column[0]], column)
        if column[0] == 'B':
            draw_signs(grid[:, c], coefficient_signs(models['B'][0]), column)
    panel_letter(grid[0, 1], 'A', x=-0.25)
    panel_letter(grid[0, 3], 'B', x=-0.25)
    grid[2, 1].set_ylabel(UNIQUE_VARIANCE_LABEL, fontsize=FONT_SIZE)
    for letter in DDM_CROPS:
        panels[letter].imshow(crops[letter])
        panels[letter].set_axis_off()
        panel_letter(panels[letter], letter, x=0.0)
    values = pd.read_parquet(DDM_HMM_VALUES_FPATH)
    ranks = engagement_ranks(values)
    draw_state_space(panels['F'][0, 0], values)
    draw_state_traces(panels['G'], store['traces'])
    draw_state_heatmap(panels['H'][0, 0],
                       *state_rho_matrix(pd.read_csv(DDM_HMM_STATS_FPATH)))
    draw_contrast_coding(panels['I'][0, 0], values, ranks)
    return fig


def main() -> None:
    fig = render(load_store_data(_get_default_connection()))
    for ext in ('svg', 'pdf'):
        fig.savefig(OUT_DIR / f'figure1.{ext}')
    print(f'Saved {OUT_DIR}/figure1.{{svg,pdf}}')


if __name__ == '__main__':
    main()
