"""
COSYNE 2027 Figure 1

The abstract's one composite figure (`abstracts/COSYNE2027/main.tex`), drawn
from the stored result tables, the session store and the existing drawers. No
model is refitted. A is the task schematic and its trial events, B the
population brains, each over its stimulus-onset average split by contrast;
C to E the DDM-HMM states; F to H how responses vary with them.

Output:
    abstracts/COSYNE2027/fig/figure1.{svg,pdf}

Usage (from the repository root):
    python -m scripts.cosyne2027_figure
"""
import re
import subprocess
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Iterator
from itertools import product
from typing import NamedTuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import Bbox

from iblnm.config import (
    ANALYSIS_CONTRASTS, DDM_HMM_K, NM_CMAPS, PROJECT_ROOT, RESPONSES,
    RESPONSES_DIR, SESSIONS_FPATH, SESSIONS_H5_DIR, STATE_RANK_COLORS,
    TARGETNM_COLORS, TARGETNM2POSITION, TRACE_INSET_TARGETNMS,
)
from iblnm.data import PhotometrySessionGroup
from iblnm.io import _get_default_connection
from iblnm.vis import _draw_traces
from scripts.ddm_hmm_overview import (
    behavioral_frame, engagement_ranks, load_session_states,
)
from scripts.ddm_hmm_cca import (
    CONTRAST_PANEL_TARGETS, CONTRAST_WINDOWS, FIBER_KEYS, PANEL_FEATURES,
    RESULTS_DIR as CCA_DIR, WINDOWS, draw_contrast_coding,
)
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
# Two text sizes, close to the DDM-HMM panels' once scaled into the figure:
# labels, titles and legends; tick labels and the brains' captions. Panel
# letters larger.
LABEL_SIZE = 6
TICK_SIZE = 5
LETTER_SIZE = 8

TARGETS = sorted(('VTA-DA', 'SNc-DA', 'DR-5HT', 'LC-NE', 'NBM-ACh'),
                 key=TARGETNM2POSITION.get)
CRE_LINES = {'VTA-DA': 'DAT-Cre', 'SNc-DA': 'DAT-Cre', 'DR-5HT': 'SERT-Cre',
             'LC-NE': 'DbH-Cre', 'NBM-ACh': 'ChAT-Cre'}
# Target-NM as the abstract names it: the basal forebrain, not NBM alone.
DISPLAY_NAMES = {'NBM-ACh': 'BF-ACh'}
BRAIN_SCALE = 1.15  # fills the column pitch, leaving a few points between
# Left column rows, top to bottom, as (name, relative height), summing to
# 122; unnamed rows are empty spacers. The task row holds the cartoon and the
# trial events; the other named rows are one axes per population, the brains
# and averages. The spacer above the brains holds their captions, the one
# below their overhang (BRAIN_SCALE).
STRIP_ROWS = [(None, 0.7), ('task', 50.6), (None, 7), ('brains', 23.4),
              (None, 4.5), ('etas', 28.8), (None, 7)]
# The IBL task cartoon (correct and error trial; the eLife 2021 figure), the
# bitmap image in task.svg's scratch sheet.
TASK_ID = 'image832'
TASK_COLUMNS = 2  # of the strip's population columns; the events the rest
OUTCOME_COLORS = {1: '#2ca02c', -1: '#d62728'}  # the cartoon's green and red
EVENTS_XLIM = (-0.3, 2.0)  # seconds from stimulus onset
WATER_COLOR = '#4a90d9'  # the cartoon's water drop
ETA_XLIM = (-0.2, 0.6)  # seconds from stimulus onset
ETA_EVENT = RESPONSES['stimulus']['event']
ETA_INSET = [0.62, 0.58, 0.36, 0.38]  # as vis.plot_mean_response_traces

# Brain -> targets.svg group holding that population's sagittal section.
BRAIN_GROUPS = {'VTA-DA': 'g162377-0', 'SNc-DA': 'g162389-4',
                'DR-5HT': 'g162365-9', 'LC-NE': 'g31163-9',
                'NBM-ACh': 'g31257-8'}

# DDM-HMM panels shown from the published figure, as (x, y, width, height)
# in points from the page's top left, and the boxes, in points from that
# region's top left, blanked to white: the source's own panel letter, so the
# composite's letters are the only ones, and in D the state legend, which C's
# transition diagram replaces. Inkscape's SVG of the PDF is in px, 96 per inch.
DDM_HMM_PDF = PROJECT_ROOT / 'figures/ddm-hmm-k3.pdf'
PDF_SVG_SCALE = 96 / 72
_LETTER_BOX = (0, 0, 11, 12)
DDM_CROPS = {
    'C': ((0.0, 0.0, 190.0, 118.0), (_LETTER_BOX,)),   # its A: state transitions
    # its D; blank: the state legend's box, frame included
    'D': ((275.0, 131.0, 243.4, 110.0), ((186.6, 54, 57, 34),)),
    # its E; blank: the legend frame's left edge, beside the RT axes
    'E': ((0.0, 246.0, 209.0, 114.0), (_LETTER_BOX, (205.0, 0, 4.0, 95))),
}


# PC1 on STATE_RANK_COLORS' scale: low (engaged) blue through yellow to high
# (disengaged) green.
ENGAGEMENT_CMAP = LinearSegmentedColormap.from_list('engagement',
                                                    STATE_RANK_COLORS)
RANK_LABELS = ('engaged', 'intermediate', 'disengaged')

# Panel F: each response model term's within-fiber ρ against PC1, the
# disengagement axis, per window (scripts/ddm_hmm_cca.py's pc1_panel).
STATE_ALPHA = 0.05

# Panel G's columns: the two populations with both signatures, then NE and
# 5-HT. Its rows are the halves of each session's trials, so a drift over the
# session cannot pass for a state difference.
TRACE_TARGETS = ('VTA-DA', 'NBM-ACh', 'LC-NE', 'DR-5HT')
# Panel H's state markers, area in points²: three small panels share its
# column.
CONTRAST_MARKER_SIZE = 6
SESSION_HALVES = ('early', 'late')
TRACE_XLIM = (-0.5, 1.0)  # seconds from stimulus onset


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


def label_session_half(trials: pd.DataFrame) -> pd.DataFrame:
    """``trials`` plus ``half``: 'early' for the first half of each session's
    trials (``eid``, ordered by ``trial``), 'late' for the rest; an odd
    session's middle trial is late."""
    early = trials.groupby('eid')['trial'].rank(pct=True) <= 0.5
    return trials.assign(half=np.where(early, *SESSION_HALVES))


def paired_fibers(trials: pd.DataFrame) -> pd.DataFrame:
    """``trials`` plus ``fiber``, kept where the fiber has both engagement
    labels in that session half.

    A fiber is one ``FIBER_KEYS`` combination, the unit of panel F. A fiber
    with one state in a half would add to one trace only, and its
    within-fiber deviation would be zero, narrowing the band.
    """
    trials = trials.assign(fiber=trials.groupby(FIBER_KEYS).ngroup())
    n_states = trials.groupby(['fiber', 'half'])['engagement'].transform(
        'nunique')
    return trials[n_states == 2]  # engaged and disengaged


class Placement(NamedTuple):
    """One vector source to splice into the figure's SVG.

    ``box`` is ``(x, y, width, height)`` in the figure's SVG units (points,
    from the top left); ``view_box`` the region of the source shown there, in
    the source's units, or ``None`` for the source's own viewBox; ``prefix``
    keeps the source's ids from colliding with the figure's or another
    source's; ``blanks`` the ``(x, y, width, height)`` boxes, relative to the
    view's top left, covered in white, to hide parts of the source (its own
    panel letter, a legend).
    """
    source: str
    box: tuple
    view_box: tuple | None = None
    prefix: str = 'src'
    blanks: tuple = ()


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
        for x, y, width, height in placement.blanks:
            ET.SubElement(nested, f'{{{SVG_NS}}}rect', _box_attrs(
                (view[0] + x, view[1] + y, width, height)) | {'fill': 'white'})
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


# =========================================================================
# I/O and layout
# =========================================================================

def export_vectors() -> dict[str, str]:
    """Export the vector sources once with Inkscape, then read them.

    Each brain is its ``targets.svg`` group alone (unused definitions, among
    them the other brains' bitmaps, dropped), and the task cartoon its
    ``task.svg`` image alone; the DDM-HMM figure is its PDF page as SVG,
    cropped later by viewBox.

    Returns
    -------
    dict of str to str
        Target-NM, ``'ddm_hmm'`` or ``'task'`` -> SVG text.
    """
    VECTOR_DIR.mkdir(parents=True, exist_ok=True)
    exports = {target_nm: [str(ICONS_SRC / 'targets.svg'),
                           f'--export-id={group_id}', '--export-id-only',
                           '--vacuum-defs']
               for target_nm, group_id in BRAIN_GROUPS.items()}
    exports['ddm_hmm'] = [str(DDM_HMM_PDF)]
    exports['task'] = [str(ICONS_SRC / 'task.svg'), f'--export-id={TASK_ID}',
                       '--export-id-only', '--vacuum-defs']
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
        ``(axes, Placement without its box, scale)``, the box filled in by
        :func:`place_vectors` once the figure is laid out. The brains are
        drawn ``BRAIN_SCALE`` times their axes, over the gaps between
        columns, which are otherwise too narrow for them.
    """
    slots = [(panels['task'], Placement(vectors['task'], (), prefix='task'),
              1.0)]
    for ax, target_nm in zip(panels['brains'], TARGETS):
        slots.append((ax, Placement(vectors[target_nm], (), prefix=target_nm),
                      BRAIN_SCALE))
    for letter, (region, blanks) in DDM_CROPS.items():
        slots.append((panels[letter], Placement(
            vectors['ddm_hmm'], (),
            view_box=tuple(v * PDF_SVG_SCALE for v in region),
            prefix=f'ddm{letter}',
            blanks=tuple(tuple(v * PDF_SVG_SCALE for v in box)
                         for box in blanks)), 1.0))
    for ax, placement, _ in slots:
        width, height = (placement.view_box or _view_box(placement.source))[2:]
        ax.set_box_aspect(height / width)
        ax.set_axis_off()
    return slots


def place_vectors(svg: str, slots: list[tuple]) -> str:
    """Splice every slot's source into the saved figure SVG at its axes,
    scaled by the slot's factor about the axes' top center, growing down."""
    placements = []
    for ax, placement, scale in slots:
        x, y, width, height = svg_box(ax)
        box = (x - width * (scale - 1) / 2, y,
               width * scale, height * scale)
        placements.append(placement._replace(box=box))
    return embed_svg(svg, placements)


def layout() -> tuple[plt.Figure, dict]:
    """The figure and every panel's axes.

    Row 1, two columns of one height: the population strip (the task
    schematic ``'task'`` over one column per population, its brain
    ``'brains'`` over its stimulus average ``'etas'``); and C
    (state diagram beside the state curves, crops C and E) above D (example
    session, crop D) beside the state space (``'F'``, under the curves).
    Row 2: the ρ heatmap, the traces (populations by session half), the
    contrast coding — the summary before its examples.
    """
    # Transparent, because the vector sources are spliced in beneath it.
    fig = plt.figure(figsize=(FIGURE_WIDTH, 3.95), layout='constrained',
                     facecolor='none')
    # Tight padding: constrained layout's defaults leave the rows far apart.
    fig.get_layout_engine().set(h_pad=0.01, hspace=0.0, w_pad=0.01,
                                wspace=0.03)
    top, bottom = fig.subfigures(2, 1, height_ratios=[150, 122], hspace=0.04)
    strip, ddm = top.subfigures(1, 2, width_ratios=[3.8, 3.6], wspace=0.03)
    g, h, i = bottom.subfigures(1, 3, width_ratios=[1.85, 2.0, 2.15],
                                wspace=0)
    # Diagram and curves at one height, widths in proportion to aspect; the
    # example session under the diagram, the state space under the curves.
    ce_row, df_row = ddm.subfigures(2, 1, height_ratios=[70, 78])
    ce_widths = [DDM_CROPS[k][0][2] / DDM_CROPS[k][0][3] for k in 'CE']
    panels = {
        **_spaced_rows(strip, STRIP_ROWS),
        **dict(zip('CE', ce_row.subplots(
            1, 2, gridspec_kw={'width_ratios': ce_widths}))),
        # Separate subfigures, so E's axis labels do not shrink D's row.
        **{key: sub.subplots() for key, sub in zip(
            'DF', df_row.subfigures(1, 2, width_ratios=[1.75, 1.0], wspace=0))},
        'G': g.subplots(1, len(WINDOWS), sharey=True, squeeze=False,
                        gridspec_kw={'wspace': 0, 'width_ratios': [
                            len(PANEL_FEATURES[w]) for w in WINDOWS]}),
        # No gap between columns beyond what tick labels claim.
        'H': h.subplots(len(SESSION_HALVES), len(TRACE_TARGETS), sharex=True,
                        sharey=True, gridspec_kw={'wspace': 0}),
        'I': i.subplots(1, len(CONTRAST_PANEL_TARGETS), squeeze=False,
                        gridspec_kw={'wspace': 0}),
    }
    panels['F'] = np.array([[panels['F']]])
    return fig, panels


def _spaced_rows(subfig, rows: list[tuple]) -> dict:
    """The strip's axes from ``STRIP_ROWS``, by row name: the ``'task'`` row
    split into the cartoon (``'task'``, the first ``TASK_COLUMNS`` columns)
    and the trial-event axes (``'events'``, the rest), the others one row of
    ``len(TARGETS)`` axes each; spacer rows left empty."""
    names, heights = zip(*rows)
    axes = subfig.subplots(len(rows), len(TARGETS),
                           gridspec_kw={'height_ratios': heights})
    grid = axes[0, 0].get_gridspec()
    panels = {}
    for r, (name, row) in enumerate(zip(names, axes)):
        if name and name != 'task':
            panels[name] = row
            continue
        for ax in row:
            ax.remove()
        if name:
            # A nested grid over the whole row, so the event axes' labels
            # widen no population column's margin.
            row_grid = grid[r, :].subgridspec(1, 2, width_ratios=[
                TASK_COLUMNS, len(TARGETS) - TASK_COLUMNS])
            panels['task'] = subfig.add_subplot(row_grid[0])
            panels['events'] = subfig.add_subplot(row_grid[1])
    return panels


def panel_letter(ax: plt.Axes, letter: str, x: float = -0.1,
                 inside: bool = False) -> None:
    """Bold panel letter at the top left of ``ax``: above it, or ``inside``
    its top-left corner (the DDM-HMM panels, where the source's own letter
    was blanked), which takes no layout space."""
    ax.text(x, 1.0, letter, transform=ax.transAxes, fontweight='bold',
            fontsize=LETTER_SIZE, ha='left' if inside else 'right',
            va='top' if inside else 'bottom', in_layout=not inside)


def label_brains(axes: np.ndarray, counts: pd.DataFrame) -> None:
    """Label each population column's brain slot above it, centered, with its
    Cre line and its mice and sessions in the population's color."""
    counts = counts.set_index('target_NM')
    for ax, target_nm in zip(axes, TARGETS):
        row = counts.loc[target_nm]
        ax.set_title(f"{DISPLAY_NAMES.get(target_nm, target_nm)} "
                     f"({CRE_LINES[target_nm]})\n"
                     f"{row['mice']} mice, {row['sessions']} sess.",
                     color=TARGETNM_COLORS[target_nm], fontsize=TICK_SIZE,
                     linespacing=1.0, pad=2)


def draw_state_space(ax: plt.Axes, values: pd.DataFrame) -> None:
    """Every mouse's states in drift gain × bias, colored by PC1."""
    states = values.drop_duplicates(['mouse', 'state'])
    limit = states['PC1'].abs().max()
    points = ax.scatter(states['k'], states['abs_bias'], c=states['PC1'], s=6,
                        cmap=ENGAGEMENT_CMAP, vmin=-limit, vmax=limit,
                        alpha=0.6, linewidths=0)
    # Inset, so the bar spans the square axes exactly and stays below the
    # title; a layout colorbar spans the axes' unshrunk slot.
    ax.figure.colorbar(points, cax=ax.inset_axes([1.06, 0, 0.04, 1]))
    ax.set_title('PC1: disengagement', pad=2)
    ax.set_box_aspect(1)
    ax.set_xlabel('drift gain (k)', labelpad=1)
    ax.set_ylabel('bias (|a₀ − ½|)', labelpad=1)
    ax.tick_params(pad=1.5)
    ax.set_anchor('SW')  # toward D, no gap, and down


def draw_pc1_panel(axes: np.ndarray, pairs: pd.DataFrame) -> None:
    """Within-fiber ρ of each window's ``PANEL_FEATURES`` model terms against
    PC1, one axes per window in ``WINDOWS``, populations in rows, cells with
    q < ``STATE_ALPHA`` outlined (``vis.plot_pc1_panel``'s layout, drawn into
    this figure's axes).

    ``pairs`` is every window's ``{window}_pc1_rho.csv`` from
    ``scripts/ddm_hmm_cca.py``: ``window``, ``target_NM``, ``feature``,
    ``rho``, ``q_value``.
    """
    for ax, window in zip(axes[0], WINDOWS):
        labels = PANEL_FEATURES[window]
        rho, q = (pairs[pairs['window'] == window]
                  .pivot(index='target_NM', columns='feature', values=value)
                  .reindex(index=list(TARGETS), columns=list(labels))
                  for value in ('rho', 'q_value'))
        image = ax.imshow(rho.to_numpy(), cmap='RdBu_r', vmin=-1, vmax=1,
                          aspect='auto', interpolation='nearest')
        # Outlines on the cell borders, unclipped so the axes edge does not
        # halve them.
        for row, col in zip(*np.nonzero((q < STATE_ALPHA).to_numpy())):
            ax.add_patch(Rectangle((col - 0.5, row - 0.5), 1, 1, fill=False,
                                   edgecolor='k', linewidth=1.6,
                                   clip_on=False))
        ax.set_xticks(range(len(labels)), list(labels.values()),
                      rotation=45, ha='right')
        ax.set_title(window, pad=2)
    # Populations as the strip labels them; the population is the tick color.
    axes[0, 0].set_yticks(range(len(TARGETS)),
                          [DISPLAY_NAMES.get(t, t) for t in TARGETS])
    for tick, target_nm in zip(axes[0, 0].get_yticklabels(), TARGETS):
        tick.set_color(TARGETNM_COLORS[target_nm])
    for ax in axes[0, 1:]:
        ax.tick_params(axis='y', left=False)
    colorbar = axes[0, 0].figure.colorbar(
        image, ax=axes[0], shrink=0.8, aspect=30, ticks=[-1, 0, 1])
    colorbar.ax.set_title('ρ with\nPC1', fontsize=LABEL_SIZE)


def draw_state_traces(axes: np.ndarray, traces: pd.DataFrame) -> None:
    """One column per ``TRACE_TARGETS``, one row per ``SESSION_HALVES``:
    engaged and disengaged mean ± s.e.m., in the rank colors."""
    colors = {RANK_LABELS[0]: STATE_RANK_COLORS[0],
              RANK_LABELS[-1]: STATE_RANK_COLORS[-1]}
    traces = traces[traces['time'].between(*TRACE_XLIM)]
    for (r, half), (c, target_nm) in product(enumerate(SESSION_HALVES),
                                             enumerate(TRACE_TARGETS)):
        ax = axes[r, c]
        for engagement, color in colors.items():
            trace = traces[(traces['target_NM'] == target_nm)
                           & (traces['half'] == half)
                           & (traces['engagement'] == engagement)
                           ].sort_values('time')
            ax.fill_between(trace['time'], trace['mean'] - trace['sem'],
                            trace['mean'] + trace['sem'], color=color,
                            alpha=0.3, linewidth=0)
            ax.plot(trace['time'], trace['mean'], color=color, linewidth=1,
                    label=engagement)
        # The modelled response windows aligned to this event (panel F's
        # baseline and stimulus); feedback's is on another clock.
        for window in WINDOWS:
            if RESPONSES[window]['event'] == ETA_EVENT:
                ax.axvspan(*RESPONSES[window]['window'], color='gray',
                           alpha=0.15, linewidth=0, zorder=0)
        ax.axvline(0, color='gray', linestyle='--', linewidth=0.5)
        ax.set_xlim(TRACE_XLIM)
    for ax, target_nm in zip(axes[0], TRACE_TARGETS):
        ax.set_title(DISPLAY_NAMES.get(target_nm, target_nm),
                     color=TARGETNM_COLORS[target_nm], pad=2)
    for ax, half in zip(axes[:, 0], SESSION_HALVES):
        ax.set_ylabel(f'{half} trials')
    for ax in axes[:, 1:].flat:
        ax.tick_params(axis='y', left=False)
    axes[0, 0].figure.supxlabel('time from stimulus (s)', fontsize=LABEL_SIZE)
    axes[0, 0].figure.supylabel('GCaMP (z)', fontsize=LABEL_SIZE)
    # Above the grid, since no corner is empty in every population; right,
    # clear of the panel letter.
    axes[0, 0].figure.legend(*axes[0, 0].get_legend_handles_labels(),
                             frameon=False, loc='outside upper right',
                             ncols=2, handlelength=1, columnspacing=1)


def response_time_curves(response_times: pd.DataFrame,
                         t: np.ndarray) -> dict[int, np.ndarray]:
    """The response-time distributions of correct and error trials, smoothed:
    a Gaussian kernel density estimate of log response time (Scott's
    bandwidth), converted to density over time, and weighted by the
    outcome's share of trials, so the error curve is smaller as errors are
    rarer. In log time, because response times are skewed over two orders of
    magnitude and one bandwidth fits them there.

    Returns
    -------
    dict of int to numpy.ndarray
        ``feedbackType`` -> density over ``t``, the largest scaled to 1.
    """
    curves = {}
    for outcome in OUTCOME_COLORS:
        is_outcome = response_times['feedbackType'] == outcome
        kde = gaussian_kde(np.log(response_times.loc[is_outcome,
                                                     'response_time']))
        curves[outcome] = is_outcome.mean() * kde(np.log(t)) / t
    peak = max(curve.max() for curve in curves.values())
    return {outcome: curve / peak for outcome, curve in curves.items()}


def draw_trial_events(ax: plt.Axes, response_times: pd.DataFrame) -> None:
    """Schematic trial, on a real time axis from stimulus onset: one row
    each for the stimulus (on until the response), the wheel (turned to
    threshold) and the feedback, which arrives at the response — water on
    correct trials, a noise and a timeout on errors. Above them, the
    response-time distribution of correct and error trials as smooth curves
    (:func:`response_time_curves`), a caret under each median. The example
    response is the median
    correct one. A scale bar instead of a time axis."""
    t_response = response_times.loc[response_times['feedbackType'] == 1,
                                    'response_time'].median()
    rows = {'feedback': 0, 'wheel': 1, 'stimulus': 2, 'RT': 3}
    t = np.linspace(0.01, EVENTS_XLIM[1], 400)
    base = rows['RT'] - 0.3
    for outcome, curve in response_time_curves(response_times, t).items():
        ax.fill_between(t, base, base + 0.6 * curve,
                        color=OUTCOME_COLORS[outcome], alpha=0.25,
                        linewidth=0)
        ax.plot(t, base + 0.6 * curve, color=OUTCOME_COLORS[outcome],
                linewidth=0.6)
        # Caret under the median: the error curve is too flat to read alone.
        median = response_times.loc[response_times['feedbackType'] == outcome,
                                    'response_time'].median()
        ax.plot(median, base - 0.12, marker='^', color=OUTCOME_COLORS[outcome],
                markersize=2.5, markeredgewidth=0, linestyle='none')
    ax.add_patch(Rectangle((0, rows['stimulus'] - 0.25), t_response, 0.5,
                           facecolor='0.6', edgecolor='none'))
    # The wheel turned smoothly to threshold over the last quarter second.
    wheel_t = np.linspace(EVENTS_XLIM[0], EVENTS_XLIM[1], 400)
    ramp = np.clip((wheel_t - t_response + 0.25) / 0.25, 0, 1)
    ax.plot(wheel_t, rows['wheel'] - 0.25 + 0.5 * ramp ** 2 * (3 - 2 * ramp),
            color='k', linewidth=0.8)
    for y, marker, color, text in ((0.18, 'o', WATER_COLOR, 'water'),
                                   (-0.18, 'x', OUTCOME_COLORS[-1],
                                    'noise, 2 s timeout')):
        ax.plot(t_response, rows['feedback'] + y, marker=marker, color=color,
                markersize=2.5, markeredgewidth=0.8, linestyle='none')
        ax.text(t_response + 0.07, rows['feedback'] + y, text, color=color,
                fontsize=TICK_SIZE, va='center')
    # Labels leaning away from each other: the two lines are close.
    for x, text, ha in ((0, 'stimulus on', 'right'),
                        (t_response, 'response', 'left')):
        ax.axvline(x, color='gray', linestyle='--', linewidth=0.5)
        ax.text(x, rows['RT'] + 0.6, text, fontsize=TICK_SIZE, ha=ha,
                va='bottom')
    ax.plot([1.5, 2.0], [-0.6, -0.6], color='k', linewidth=0.8)
    ax.text(1.75, -0.65, '0.5 s', fontsize=TICK_SIZE, ha='center', va='top')
    ax.set_xlim(EVENTS_XLIM)
    ax.set_ylim(-1.0, rows['RT'] + 0.75)
    ax.set_yticks(list(rows.values()), list(rows))
    ax.set_xticks([])
    ax.tick_params(length=0, pad=1.5)
    ax.spines[:].set_visible(False)


def draw_etas(axes: np.ndarray, etas: pd.DataFrame) -> None:
    """One axes per population: its stimulus-onset average at each contrast,
    mean ± s.e.m., shaded by contrast in the population's colormap as
    ``vis.plot_mean_response_traces`` shades them. One y-scale across
    populations; ``TRACE_INSET_TARGETNMS`` redrawn on their own scale in an
    inset. The contrast key, in gray, runs along the row's bottom."""
    etas = etas[(etas['event'] == ETA_EVENT)
                & etas['time'].between(*ETA_XLIM)]
    for ax, target_nm in zip(axes, TARGETS):
        cmap = NM_CMAPS[target_nm.split('-')[-1]]
        shades = {c: cmap(0.3 + 0.7 * i / (len(ANALYSIS_CONTRASTS) - 1))
                  for i, c in enumerate(ANALYSIS_CONTRASTS)}
        cohort = etas[etas['target_NM'] == target_nm]
        targets = [ax]
        if target_nm in TRACE_INSET_TARGETNMS:
            targets.append(ax.inset_axes(ETA_INSET))
        for target in targets:
            _draw_traces(target, cohort, ANALYSIS_CONTRASTS, shades)
            for line in target.lines:
                line.set_linewidth(0.8)
            for band in target.collections:  # outlines read as extra lines
                band.set_linewidth(0)
            target.axvline(0, color='gray', linestyle='--', linewidth=0.5)
            target.set_xlim(ETA_XLIM)
        if len(targets) > 1:
            targets[1].set_xticks([])
            targets[1].tick_params(labelsize=TICK_SIZE * 0.8, pad=1,
                                   length=1.5)
            targets[1].spines[['top', 'right']].set_visible(False)
        ax.set_xticks([0, 0.5])
        ax.tick_params(pad=1.5)
        if ax is not axes[0]:
            ax.tick_params(labelleft=False)
    # Set, not shared: each inset autoscales, and sharing would rescale it.
    low = (etas['mean'] - etas['sem']).min()
    high = (etas['mean'] + etas['sem']).max()
    pad = 0.05 * (high - low)
    for ax in axes:
        ax.set_ylim(low - pad, high + pad)
    axes[0].set_ylabel('GCaMP (z)', labelpad=1)
    # Out of the layout: it runs under the next column, and constrained
    # layout would otherwise widen every column's margin to fit it.
    axes[0].set_xlabel('time from stimulus (s)', labelpad=1, loc='left')
    axes[0].xaxis.label.set_in_layout(False)


def place_contrast_key(axes: np.ndarray) -> None:
    """The averages' contrast key, one gray row ending at the last column's
    right edge, its bottom level with the first column's x label's; gray,
    since each population has its own hue. Read off the laid-out figure, so
    call it after :func:`edge_letters` has drawn it; out of the layout."""
    fig = axes[0].figure.figure  # the root figure, not the strip's subfigure
    y = axes[0].xaxis.label.get_window_extent().y0 / fig.bbox.height
    grays = plt.colormaps['Greys']
    handles = [Line2D([], [], linestyle='none')] + [
        Line2D([], [], linewidth=0.8,
               color=grays(0.3 + 0.7 * i / (len(ANALYSIS_CONTRASTS) - 1)))
        for i in range(len(ANALYSIS_CONTRASTS))]
    legend = axes[-1].legend(
        handles, ['contrast (%):'] + [f'{c:g}' for c in ANALYSIS_CONTRASTS],
        ncol=len(handles), frameon=False, fontsize=TICK_SIZE,
        handlelength=0.8, handletextpad=0.3, columnspacing=0.6,
        borderaxespad=0, borderpad=0, loc='lower right',
        bbox_to_anchor=(axes[-1].get_window_extent().x1 / fig.bbox.width, y),
        bbox_transform=fig.transFigure)
    legend.set_in_layout(False)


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


def state_traces(group: PhotometrySessionGroup,
                 ranks: pd.DataFrame) -> pd.DataFrame:
    """Stimulus-locked traces of ``TRACE_TARGETS`` in each mouse's most and
    least engaged state, in each half of the session, mean ± within-fiber
    s.e.m. over fibers, panel F's unit.

    Narrows ``group`` to the trace targets. The trials are those the stimulus
    model fitted (its stored magnitude table), each given its DDM state and
    its session half (:func:`label_session_half`), kept where its fiber holds
    both states in that half (:func:`paired_fibers`); traces are masked past
    feedback and not baseline-subtracted (:func:`masked_recordings`),
    averaged within fiber × half × state over the fiber's sessions, then over
    fibers, the SEM with each fiber's mean over the two states in that half
    removed (``fiber_within``).

    Returns
    -------
    pandas.DataFrame
        ``target_NM``, ``event``, ``half``, ``engagement``, ``time``,
        ``mean``, ``sem``, ``n`` (fibers).
    """
    group.filter_sessions(session_types=('biased', 'ephys'),
                          targetnms=list(TRACE_TARGETS))
    group.deduplicate()
    fits = [fit for fit in group.process(load_session_states, k=DDM_HMM_K)
            if fit is not None]
    states = label_session_half(pd.concat(
        [behavioral_frame(fit['trials'], fit['attrs'])[0] for fit in fits],
        ignore_index=True))
    magnitudes = read_result_frames(
        group, {'magnitudes': result_paths(RESPONSES_DIR / 'stimulus')['magnitudes']}
    )['magnitudes']
    trials = paired_fibers(label_engagement(
        magnitudes.merge(states[['eid', 'trial', 'state', 'half']],
                         on=['eid', 'trial']),
        ranks))
    masking = RESPONSES['stimulus']['masking_events']
    return condition_traces(
        masked_recordings(_cohort_recordings(group, group.recordings), masking),
        trials, masking, mode='fiber_within', correct=False,
        group_cols=['target_NM', 'event', 'half', 'engagement', 'time'],
        center_across=['engagement'])


def stimulus_magnitudes(group: PhotometrySessionGroup) -> pd.DataFrame:
    """The stimulus model's stored per-trial table, narrowed to ``group``:
    the trials it fitted, one row per recording × trial."""
    return read_result_frames(
        group, {'magnitudes': result_paths(RESPONSES_DIR / 'stimulus')['magnitudes']}
    )['magnitudes']


def session_response_times(magnitudes: pd.DataFrame) -> pd.DataFrame:
    """One row per session × trial (a session's fibers share its trials):
    ``eid``, ``trial``, ``feedbackType``, ``response_time``."""
    return (magnitudes[['eid', 'trial', 'feedbackType', 'response_time']]
            .drop_duplicates(['eid', 'trial']).reset_index(drop=True))


def stimulus_etas(group: PhotometrySessionGroup,
                  magnitudes: pd.DataFrame) -> pd.DataFrame:
    """Every population's stimulus-onset averages by contrast, as the
    responses pass computes its trace figures (``scripts/responses.py →
    plot_trace_figures``): the trials the stimulus model fitted
    (``magnitudes``, :func:`stimulus_magnitudes`), each cut masked past
    feedback and baseline-subtracted, averaged over mice with a
    mouse-centered SEM (``subject_within``). Rewarded and unrewarded trials pooled, as the model fits
    them: masked at feedback, every sample precedes the outcome.

    Returns
    -------
    pandas.DataFrame
        ``target_NM``, ``event``, ``contrast``, ``time``, ``mean``, ``sem``,
        ``n`` (mice).
    """
    return condition_traces(
        _cohort_recordings(group, group.recordings), magnitudes,
        RESPONSES['stimulus']['masking_events'], mode='subject_within',
        group_cols=['target_NM', 'event', 'contrast', 'time'],
        center_across=['contrast'])


def load_store_data(one) -> dict:
    """Everything read through the analysis group: the population counts,
    the response times, the stimulus averages and the state-split traces.
    The slow part of a run; the rest reads result tables and crops."""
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
    # Before the state traces, which narrow the group to their targets.
    magnitudes = stimulus_magnitudes(group)
    etas = stimulus_etas(group, magnitudes)
    return {'counts': counts,
            'response_times': session_response_times(magnitudes),
            'etas': etas, 'traces': state_traces(group, ranks)}


def render(store: dict) -> tuple[plt.Figure, list[tuple]]:
    """Draw every panel; ``store`` is :func:`load_store_data`'s output.

    Returns the figure and its vector slots (:func:`vector_slots`), the axes
    left empty for :func:`place_vectors` to fill after saving.
    """
    plt.rcParams.update({'font.size': LABEL_SIZE, 'axes.titlesize': LABEL_SIZE,
                         'axes.labelsize': LABEL_SIZE,
                         'xtick.labelsize': TICK_SIZE,
                         'ytick.labelsize': TICK_SIZE,
                         'legend.fontsize': LABEL_SIZE,
                         'svg.fonttype': 'none', 'pdf.fonttype': 42})
    fig, panels = layout()
    slots = vector_slots(panels, export_vectors())
    draw_trial_events(panels['events'], store['response_times'])
    label_brains(panels['brains'], store['counts'])
    draw_etas(panels['etas'], store['etas'])
    for letter in 'CE':  # top-aligned: diagram and curves read as one panel
        panels[letter].set_anchor('N')
    for letter in 'CD':  # the state curves (crop E) belong to panel C
        panel_letter(panels[letter], letter, x=0.0, inside=True)
    draw_state_space(panels['F'][0, 0], pd.read_parquet(DDM_HMM_VALUES_FPATH))
    draw_pc1_panel(panels['G'], pd.concat(
        [pd.read_csv(CCA_DIR / f'{window}_pc1_rho.csv') for window in WINDOWS]))
    draw_state_traces(panels['H'], store['traces'])
    draw_contrast_coding(panels['I'][0], pd.concat(
        [pd.read_parquet(CCA_DIR / f'{window}_states.parquet')
         for window in CONTRAST_WINDOWS], ignore_index=True),
        label_size=LABEL_SIZE, marker_size=CONTRAST_MARKER_SIZE)
    for ax, target_nm in zip(panels['I'][0], CONTRAST_PANEL_TARGETS):
        ax.title.set_text(DISPLAY_NAMES.get(target_nm, target_nm))
        # Tight y ticks and label: three panels share the column.
        ax.tick_params(axis='y', pad=1)
        ax.yaxis.labelpad = 1
        ax.yaxis.set_major_locator(MaxNLocator(3))
    # F, G and H level at the top; F's group carries its colorbar.
    align_tops(fig, [panels['G'][0, 0].figure.axes, list(panels['H'].flat),
                     list(panels['I'].flat)])
    edge_letters(fig, [('E', panels['F'][0, 0], panels['D']),
                       ('F', panels['G'][0, 0]), ('G', panels['H'][0, 0]),
                       ('H', panels['I'][0, 0])])
    # A hangs inside the figure's top edge, where there is no room above it;
    # A and B in F's column.
    edge_letters(fig, [('A', panels['task'], panels['task']),
                       ('B', panels['brains'][0])], x_from=panels['G'][0, 0])
    place_contrast_key(panels['etas'])
    return fig, slots


def align_tops(fig: plt.Figure, groups: list[list[plt.Axes]]) -> None:
    """Level the tops of side-by-side panels that sit in separate subfigures.

    Constrained layout aligns axes only within one subfigure, so panels whose
    titles and legends differ start at different heights. This lays the
    figure out, freezes it (the layout engine is switched off, so a later
    draw keeps these positions), and squeezes each group of axes vertically
    about its own bottom until its top meets the lowest group's top. Rows
    within a group keep their proportions.
    """
    fig.canvas.draw()
    fig.set_layout_engine('none')
    extents = [[ax.get_window_extent() for ax in group] for group in groups]
    top = min(max(box.y1 for box in boxes) for boxes in extents)
    for group, boxes in zip(groups, extents):
        bottom = min(box.y0 for box in boxes)
        scale = (top - bottom) / (max(box.y1 for box in boxes) - bottom)
        for ax, box in zip(group, boxes):
            squeezed = Bbox.from_extents(
                box.x0, bottom + (box.y0 - bottom) * scale,
                box.x1, bottom + (box.y1 - bottom) * scale)
            ax.set_position(squeezed.transformed(
                ax.figure.transSubfigure.inverted()))


def edge_letters(fig: plt.Figure, items: list[tuple],
                 x_from: plt.Axes | None = None) -> None:
    """Letter each axes at its decorations' top-left corner (tick and axis
    labels, title included), without taking layout space — so a panel
    extends no further left than its labels and no label runs into it.

    An item ``(letter, ax, level_ax)`` instead hangs the letter from
    ``level_ax``'s top, level with a neighbour lettered inside its corner.
    ``x_from`` sets every item's left edge to that axes' decorations' left
    edge instead, aligning the letters in a column.
    """
    fig.canvas.draw()  # lays the figure out, fixing the positions read here
    for letter, ax, *level in items:
        bbox = ax.get_tightbbox()
        x = (x_from or ax).get_tightbbox().x0 / fig.bbox.width
        if level:
            y, va = level[0].get_window_extent().y1, 'top'
        else:
            y, va = max(bbox.y1, ax.get_window_extent().y1), 'bottom'
        fig.text(x, y / fig.bbox.height, letter, fontweight='bold',
                 fontsize=LETTER_SIZE, ha='left', va=va, in_layout=False)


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
