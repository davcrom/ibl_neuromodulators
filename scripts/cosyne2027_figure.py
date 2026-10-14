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
import re
import subprocess
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Iterator
from typing import NamedTuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

from iblnm.config import (
    DDM_HMM_K, PROJECT_ROOT, RESPONSES, RESPONSES_DIR, SESSIONS_FPATH,
    SESSIONS_H5_DIR, TARGETNM_COLORS, TARGETNM2POSITION,
)
from iblnm.data import PhotometrySessionGroup
from iblnm.io import _get_default_connection
from iblnm.vis import (
    _persession_target_grid, _target_box, draw_state_encoding_panel,
)
from scripts.ddm_hmm_overview import behavioral_frame, load_session_states
from scripts.responses import (
    _cohort_recordings, condition_traces, read_result_frames, result_paths,
)

SVG_NS = 'http://www.w3.org/2000/svg'
ET.register_namespace('', SVG_NS)
ET.register_namespace('xlink', 'http://www.w3.org/1999/xlink')

OUT_DIR = PROJECT_ROOT / 'abstracts/COSYNE2027/fig'
VECTOR_DIR = OUT_DIR / 'vectors'  # SVG sources exported once
ICONS_SRC = PROJECT_ROOT / 'figures/icons'
DDM_HMM_VALUES_FPATH = PROJECT_ROOT / 'results/ddm-hmm/encoding_values.parquet'

FIGURE_WIDTH = 7.4  # inches, the abstract's text width
FONT_SIZE = 6  # about the DDM-HMM panels' text once scaled into the figure

TARGETS = sorted(('VTA-DA', 'SNc-DA', 'DR-5HT', 'LC-NE', 'NBM-ACh'),
                 key=TARGETNM2POSITION.get)
CRE_LINES = {'VTA-DA': 'DAT-Cre', 'SNc-DA': 'DAT-Cre', 'DR-5HT': 'SERT-Cre',
             'LC-NE': 'DbH/TH-Cre', 'NBM-ACh': 'ChAT-Cre'}

# Brain -> targets.svg group holding that population's sagittal section.
BRAIN_GROUPS = {'VTA-DA': 'g162377-0', 'SNc-DA': 'g162389-4',
                'DR-5HT': 'g162365-9', 'LC-NE': 'g31163-9',
                'NBM-ACh': 'g31257-8'}

# DDM-HMM panels shown from the published figure, as (x, y, width, height)
# in points from the page's top left, and the (width, height) in points of its
# own panel letter, blanked so the composite's letters are the only ones.
# Inkscape's SVG of the PDF is in px, 96 per inch.
DDM_HMM_PDF = PROJECT_ROOT / 'figures/ddm-hmm-k3.pdf'
PDF_SVG_SCALE = 96 / 72
DDM_CROPS = {
    'C': ((219.8, 0.0, 298.6, 103.2), (11, 12)),    # its B: DDM traces per state
    'D': ((275.0, 131.0, 243.4, 110.0), (0, 0)),    # its D: posterior time course
    'E': ((0.0, 246.0, 273.6, 114.0), (11, 12)),    # its E: accuracy, RT by state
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
# PC1 on the same scale: low (engaged) blue through yellow to high
# (disengaged) green.
ENGAGEMENT_CMAP = LinearSegmentedColormap.from_list('engagement',
                                                    STATE_RANK_COLORS)
RANK_LABELS = ('engaged', 'intermediate', 'disengaged')

# Panel G rows: (measure, quantity, param, label), as encoding_stats.csv keys
# them; PC1 is the disengagement axis.
STATE_ROWS = [('baseline', 'magnitude', 'PC1'),
              ('stimulus', 'magnitude', 'PC1'),
              ('feedback', 'magnitude', 'PC1'),
              ('stimulus', 'outcome', 'PC1'),
              ('stimulus', 'contrast', 'PC1'),
              ('stimulus', 'magnitude', 'k'),
              ('feedback', 'side', 'contra_bias')]
FACTOR_LABELS = {'magnitude': 'mean', 'outcome': 'outcome',
                 'contrast': 'contrast', 'side': 'side'}
PARAM_LABELS = {'PC1': 'PC1', 'k': 'k', 'contra_bias': 'contra\nbias'}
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
        Rows ``STATE_ROWS``, indexed by (measure, quantity, param); columns
        ``TARGETS``.
    """
    keys = ['measure', 'quantity', 'param']
    rows = pd.MultiIndex.from_tuples(STATE_ROWS, names=keys)
    rho, q = (stats.pivot_table(index=keys, columns='target_NM', values=value)
              .reindex(index=rows, columns=TARGETS)
              for value in ('rho', 'q_value'))
    return rho, q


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


class Placement(NamedTuple):
    """One vector source to splice into the figure's SVG.

    ``box`` is ``(x, y, width, height)`` in the figure's SVG units (points,
    from the top left); ``view_box`` the region of the source shown there, in
    the source's units, or ``None`` for the source's own viewBox; ``prefix``
    keeps the source's ids from colliding with the figure's or another
    source's; ``blank`` the ``(width, height)`` at the view's top left covered
    in white, to hide the source's own panel letter.
    """
    source: str
    box: tuple
    view_box: tuple | None = None
    prefix: str = 'src'
    blank: tuple | None = None


def _prefix_ids(svg: str, prefix: str) -> str:
    """Prefix every id in ``svg`` and every reference to one."""
    svg = re.sub(r'\bid="([^"]+)"', rf'id="{prefix}-\1"', svg)
    svg = re.sub(r'url\(#([^)]+)\)', rf'url(#{prefix}-\1)', svg)
    return re.sub(r'href="#([^"]+)"', rf'href="#{prefix}-\1"', svg)


def _numbers(values: tuple) -> str:
    return ' '.join(f'{v:g}' for v in values)


def _box_attrs(box: tuple) -> dict[str, str]:
    """``(x, y, width, height)`` as SVG attributes."""
    return dict(zip(('x', 'y', 'width', 'height'), _numbers(box).split()))


def embed_svg(host: str, placements: list[Placement]) -> str:
    """Splice each placement's source into ``host`` as a nested ``<svg>``.

    The nested element's viewBox maps the source region onto ``box``, keeping
    its aspect ratio and clipping to the box, so vector stays vector.

    Returns
    -------
    str
        The host SVG with one nested ``<svg>`` per placement, drawn beneath
        the host's own artists (so the host's background must be
        transparent), which keeps the host's panel letters visible.
    """
    root = ET.fromstring(host)
    for placement in placements:
        source = ET.fromstring(_prefix_ids(placement.source, placement.prefix))
        view_box = (_numbers(placement.view_box) if placement.view_box
                    else source.get('viewBox'))
        nested = ET.Element(f'{{{SVG_NS}}}svg', _box_attrs(
            placement.box) | {'viewBox': view_box})
        root.insert(0, nested)
        # An explicit clip to the view: Inkscape draws a nested <svg>'s
        # content outside its viewport.
        view = tuple(float(v) for v in view_box.split())
        clip_id = f'{placement.prefix}-view'
        ET.SubElement(ET.SubElement(nested, f'{{{SVG_NS}}}clipPath',
                                    {'id': clip_id}),
                      f'{{{SVG_NS}}}rect', _box_attrs(view))
        ET.SubElement(nested, f'{{{SVG_NS}}}g',
                      {'clip-path': f'url(#{clip_id})'}).extend(source)
        if placement.blank:
            ET.SubElement(nested, f'{{{SVG_NS}}}rect', _box_attrs(
                (*view[:2], *placement.blank)) | {'fill': 'white'})
    return ET.tostring(root, encoding='unicode')


def svg_box(ax: plt.Axes) -> tuple[float, float, float, float]:
    """``ax``'s extent as ``(x, y, width, height)`` in the points matplotlib
    writes its SVG in, from the figure's top left. Read after the figure has
    been laid out (drawn or saved)."""
    fig = ax.get_figure(root=True)
    extent = ax.get_window_extent()
    to_points = 72 / fig.dpi
    return (extent.x0 * to_points, (fig.bbox.height - extent.y1) * to_points,
            extent.width * to_points, extent.height * to_points)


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

def export_vectors() -> dict[str, str]:
    """Export the vector sources once with Inkscape, then read them.

    Each brain is its ``targets.svg`` group alone (unused definitions, among
    them the other brains' bitmaps, dropped); the DDM-HMM figure is its PDF
    page as SVG, cropped later by viewBox.

    Returns
    -------
    dict of str to str
        Target-NM, or ``'ddm_hmm'``, -> SVG text.
    """
    VECTOR_DIR.mkdir(parents=True, exist_ok=True)
    exports = {target_nm: [str(ICONS_SRC / 'targets.svg'),
                           f'--export-id={group_id}', '--export-id-only',
                           '--vacuum-defs']
               for target_nm, group_id in BRAIN_GROUPS.items()}
    exports['ddm_hmm'] = [str(DDM_HMM_PDF)]
    for name, args in exports.items():
        svg = VECTOR_DIR / f'{name}.svg'
        if not svg.exists():
            subprocess.run(['inkscape', *args, '--export-plain-svg', '-o',
                            str(svg)], check=True, capture_output=True)
    return {name: (VECTOR_DIR / f'{name}.svg').read_text() for name in exports}


def _view_box(svg: str) -> tuple[float, ...]:
    return tuple(float(v) for v in ET.fromstring(svg).get('viewBox').split())


def vector_slots(panels: dict, vectors: dict[str, str]) -> list[tuple]:
    """Reserve each vector source's axes, shaped to its aspect ratio.

    Returns
    -------
    list of tuple
        ``(axes, Placement without its box)``, the box filled in by
        :func:`place_vectors` once the figure is laid out.
    """
    slots = []
    for ax, target_nm in zip(panels['grid'][:, 0], TARGETS):
        slots.append((ax, Placement(vectors[target_nm], (), prefix=target_nm)))
    for letter, (region, letter_box) in DDM_CROPS.items():
        slots.append((panels[letter], Placement(
            vectors['ddm_hmm'], (),
            view_box=tuple(v * PDF_SVG_SCALE for v in region),
            prefix=f'ddm{letter}',
            blank=tuple(v * PDF_SVG_SCALE for v in letter_box))))
    for ax, placement in slots:
        width, height = (placement.view_box or _view_box(placement.source))[2:]
        ax.set_box_aspect(height / width)
        ax.set_axis_off()
    return slots


def place_vectors(svg: str, slots: list[tuple]) -> str:
    """Splice every slot's source into the saved figure SVG at its axes."""
    return embed_svg(svg, [placement._replace(box=svg_box(ax))
                           for ax, placement in slots])


def layout() -> tuple[plt.Figure, dict]:
    """The figure and every panel's axes.

    Row 1: the population grid (``'grid'``: five population rows × brain plus
    one column per ``GRID_COLUMNS`` entry) and the DDM-HMM crops C, D, E
    stacked. Row 2: F state space, G ρ heatmap, H traces (two populations,
    stacked), I contrast coding — the summary before its examples.
    """
    # Transparent, because the vector sources are spliced in beneath it.
    fig = plt.figure(figsize=(FIGURE_WIDTH, 5.1), layout='constrained',
                     facecolor='none')
    # Tight padding: constrained layout's defaults leave the population rows
    # and the stacked crops far apart.
    fig.get_layout_engine().set(h_pad=0.01, hspace=0.0, w_pad=0.02)
    top, bottom = fig.subfigures(2, 1, height_ratios=[3.3, 1.8])
    grid, ddm = top.subfigures(1, 2, width_ratios=[4.3, 3.1])
    f, g, h, i = bottom.subfigures(1, 4, width_ratios=[2.0, 2.6, 1.4, 1.5])
    crop_heights = [region[3] / region[2] for region, _ in DDM_CROPS.values()]
    panels = {
        'grid': grid.subplots(len(TARGETS), len(GRID_WIDTHS),
                              gridspec_kw={'width_ratios': GRID_WIDTHS}),
        **dict(zip(DDM_CROPS, ddm.subplots(
            len(DDM_CROPS), 1, gridspec_kw={'height_ratios': crop_heights}))),
        'F': f.subplots(1, 1, squeeze=False),
        'G': g.subplots(2, 1, squeeze=False, gridspec_kw={'height_ratios': [
            sum(param == 'PC1' for *_, param in STATE_ROWS),
            sum(param != 'PC1' for *_, param in STATE_ROWS)]}),
        'H': h.subplots(2, 1, sharex=True, squeeze=False),
        'I': i.subplots(1, 1, squeeze=False),
    }
    for letter, subfig in zip('FGHI', (f, g, h, i)):
        subfig.text(0, 1, letter, fontweight='bold', fontsize=FONT_SIZE + 2,
                    ha='left', va='top')
    return fig, panels


def panel_letter(ax: plt.Axes, letter: str, x: float = -0.1,
                 inside: bool = False) -> None:
    """Bold panel letter at the top left of ``ax``: above it, or ``inside``
    its top-left corner (the DDM-HMM panels, where the source's own letter
    was blanked), which takes no layout space."""
    ax.text(x, 1.0, letter, transform=ax.transAxes, fontweight='bold',
            fontsize=FONT_SIZE + 2, ha='left' if inside else 'right',
            va='top' if inside else 'bottom', in_layout=not inside)


def label_brains(axes: np.ndarray, counts: pd.DataFrame) -> None:
    """Label each population row's brain slot vertically on its left with its
    Cre line and its mice and sessions in the population's color."""
    counts = counts.set_index('target_NM')
    for ax, target_nm in zip(axes, TARGETS):
        row = counts.loc[target_nm]
        ax.text(0.0, 0.5, f"{target_nm}\n{CRE_LINES[target_nm]}\n"
                f"{row['mice']} mice, {row['sessions']} sess.",
                color=TARGETNM_COLORS[target_nm], fontsize=FONT_SIZE - 1.5,
                rotation=90, ha='right', va='center', linespacing=1.0,
                multialignment='center',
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
                        cmap=ENGAGEMENT_CMAP, vmin=-limit, vmax=limit,
                        zorder=2)
    colorbar = ax.figure.colorbar(points, ax=ax, shrink=0.8, aspect=30)
    colorbar.ax.set_title('PC1')
    ax.set_xlabel('drift gain k')
    ax.set_ylabel('bound B')


def draw_state_heatmap(axes: np.ndarray, rho: pd.DataFrame,
                       q: pd.DataFrame) -> None:
    """ρ heatmaps, PC1 rows above the single-parameter rows, cells with
    q < ``STATE_ALPHA`` outlined. Each row is labelled ``factor\\n@event`` on
    the left and by its parameter on the right."""
    is_pc1 = rho.index.get_level_values('param') == 'PC1'
    for ax, rows in zip(axes[:, 0], (is_pc1, ~is_pc1)):
        image = ax.imshow(rho[rows].to_numpy(), cmap='RdBu_r', vmin=-1,
                          vmax=1, aspect='auto')
        # Inset outlines, so each shows on all four sides against its
        # neighbours and the axes edge.
        for row, col in zip(*np.nonzero((q[rows] < STATE_ALPHA).to_numpy())):
            ax.add_patch(Rectangle((col - 0.44, row - 0.44), 0.88, 0.88,
                                   fill=False, edgecolor='k', linewidth=1.6))
        keys = rho[rows].index
        ax.set_yticks(range(len(keys)), [
            f'{FACTOR_LABELS[quantity]}\n@ {measure}'
            for measure, quantity, _ in keys], multialignment='center')
        # One parameter for the whole grid is its y-label; several, one per row.
        params = ax.secondary_yaxis('right')
        labels = [PARAM_LABELS[param] for *_, param in keys]
        if len(set(labels)) == 1:
            params.set_yticks([])
            params.set_ylabel(labels[0])
        else:
            params.set_yticks(range(len(keys)), labels, rotation=90,
                              va='center', multialignment='center')
            params.tick_params(length=0)
        ax.set_xticks([])
    # Region names only; the population is the tick color.
    axes[-1, 0].set_xticks(range(len(TARGETS)),
                           [t.split('-')[0] for t in TARGETS], rotation=90)
    for tick, target_nm in zip(axes[-1, 0].get_xticklabels(), TARGETS):
        tick.set_color(TARGETNM_COLORS[target_nm])
    colorbar = axes[0, 0].figure.colorbar(
        image, ax=axes[:, 0], shrink=0.8, aspect=30, ticks=[-1, 0, 1])
    colorbar.ax.set_title('ρ')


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
    ax.set_ylabel('high contrast − low contrast (SD)')
    ax.set_title('VTA-DA', color=TARGETNM_COLORS['VTA-DA'])


def draw_state_traces(axes: np.ndarray, traces: pd.DataFrame) -> None:
    """One stacked axes per ``TRACE_TARGETS``: engaged and disengaged mean ±
    s.e.m., in the rank colors."""
    colors = {RANK_LABELS[0]: STATE_RANK_COLORS[0],
              RANK_LABELS[-1]: STATE_RANK_COLORS[-1]}
    traces = traces[traces['time'].between(*TRACE_XLIM)]
    for ax, target_nm in zip(axes[:, 0], TRACE_TARGETS):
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
        ax.text(0.02, 0.98, target_nm, color=TARGETNM_COLORS[target_nm],
                transform=ax.transAxes, ha='left', va='top')
    axes[-1, 0].set_xlabel('time from stimulus (s)')
    axes[0, 0].figure.supylabel('GCaMP (z)', fontsize=FONT_SIZE)
    axes[-1, 0].legend(frameon=False, loc='lower right', handlelength=1,
                       borderaxespad=0.2)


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
            column_col=column_col, axes=np.array([[ax]]), annotate=False,
            spread=_target_box)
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


def render(store: dict) -> tuple[plt.Figure, list[tuple]]:
    """Draw every panel; ``store`` is :func:`load_store_data`'s output.

    Returns the figure and its vector slots (:func:`vector_slots`), the axes
    left empty for :func:`place_vectors` to fill after saving.
    """
    plt.rcParams.update({'font.size': FONT_SIZE, 'axes.titlesize': FONT_SIZE,
                         'axes.labelsize': FONT_SIZE,
                         'xtick.labelsize': FONT_SIZE - 1,
                         'ytick.labelsize': FONT_SIZE - 1,
                         'legend.fontsize': FONT_SIZE - 1,
                         'svg.fonttype': 'none', 'pdf.fonttype': 42})
    fig, panels = layout()
    slots = vector_slots(panels, export_vectors())
    grid = panels['grid']
    label_brains(grid[:, 0], store['counts'])
    models = {'A': response_tables(), 'B': causal_tables()}
    for c, column in enumerate(GRID_COLUMNS, start=1):
        draw_grid_column(grid[:, c], models[column[0]], column)
        if column[0] == 'B':
            draw_signs(grid[:, c], coefficient_signs(models['B'][0]), column)
    panel_letter(grid[0, 1], 'A', x=-0.25)
    panel_letter(grid[0, 3], 'B', x=-0.25)
    grid[2, 1].set_ylabel(UNIQUE_VARIANCE_LABEL, fontsize=FONT_SIZE)
    for letter in DDM_CROPS:
        panel_letter(panels[letter], letter, x=0.0, inside=True)
    values = pd.read_parquet(DDM_HMM_VALUES_FPATH)
    ranks = engagement_ranks(values)
    draw_state_space(panels['F'][0, 0], values)
    draw_state_heatmap(panels['G'],
                       *state_rho_matrix(pd.read_csv(DDM_HMM_STATS_FPATH)))
    draw_state_traces(panels['H'], store['traces'])
    draw_contrast_coding(panels['I'][0, 0], values, ranks)
    return fig, slots


def save(fig: plt.Figure, slots: list[tuple], stem) -> None:
    """Write ``{stem}.svg`` with the vector sources spliced in, and
    ``{stem}.pdf`` converted from it by Inkscape, so both carry them."""
    svg = stem.with_suffix('.svg')
    fig.savefig(svg)
    svg.write_text(place_vectors(svg.read_text(), slots))
    subprocess.run(['inkscape', str(svg), '--export-type=pdf', '-o',
                    str(stem.with_suffix('.pdf'))],
                   check=True, capture_output=True)


def main() -> None:
    save(*render(load_store_data(_get_default_connection())),
         OUT_DIR / 'figure1')
    print(f'Saved {OUT_DIR}/figure1.{{svg,pdf}}')


if __name__ == '__main__':
    main()
