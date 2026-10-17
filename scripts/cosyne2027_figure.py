"""
COSYNE 2027 Figure 1

The abstract's one composite figure (`abstracts/COSYNE2027/main.tex`), drawn
from the stored result tables, the session store and the existing drawers. No
model is refitted. A is the task schematic and its trial events, B each
population's stimulus-onset average split by contrast; C to E the DDM-HMM
states; F to H how responses vary with them.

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
# labels, titles and legends; tick labels and the populations' captions. Panel
# letters larger.
LABEL_SIZE = 6
TICK_SIZE = 5
LETTER_SIZE = 8
CONTRAST_KEY_SIZE = 5  # B's key, small enough to share its x label's row

TARGETS = sorted(('VTA-DA', 'SNc-DA', 'DR-5HT', 'LC-NE', 'NBM-ACh'),
                 key=TARGETNM2POSITION.get)
CRE_LINES = {'VTA-DA': 'DAT-Cre', 'SNc-DA': 'DAT-Cre', 'DR-5HT': 'SERT-Cre',
             'LC-NE': 'DbH-Cre', 'NBM-ACh': 'ChAT-Cre'}
# Target-NM as the abstract names it: the basal forebrain, not NBM alone.
DISPLAY_NAMES = {'NBM-ACh': 'BF-ACh'}
# Left column rows, top to bottom, as (name, relative height); unnamed rows
# are empty spacers. The task row holds the cartoon and the trial events,
# the averages row one square axes per population, captioned above. The
# bottom spacer holds the x label and the contrast key, both out of layout.
STRIP_ROWS = [(None, 0.7), ('task', 50), (None, 4), ('etas', 50), (None, 9)]
# The IBL task cartoon (correct and error trial; the eLife 2021 figure), the
# bitmap image in task.svg's scratch sheet.
TASK_ID = 'image832'
TASK_COLUMNS = 2  # of the strip's population columns; the events the rest
WATER_COLOR = '#4a90d9'  # the cartoon's water drop
# Correct trials in the water's blue, errors in the cartoon's red.
OUTCOME_COLORS = {1: WATER_COLOR, -1: '#d62728'}
EVENTS_XLIM = (-0.3, 2.0)  # seconds from stimulus onset
ETA_XLIM = (-0.2, 0.6)  # seconds from stimulus onset
ETA_EVENT = RESPONSES['stimulus']['event']
ETA_INSET = [0.62, 0.58, 0.36, 0.38]  # as vis.plot_mean_response_traces

# DDM-HMM panels shown from the published figure, by panel key, as (x, y,
# width, height) in points from the page's top left, and the boxes, in points
# from that region's top left, blanked to white: the source's own panel
# letter, so the composite's letters are the only ones, and in the example
# session the state legend, which the transition diagram beside it replaces.
# Inkscape's SVG of the PDF is in px, 96 per inch.
DDM_HMM_PDF = PROJECT_ROOT / 'figures/ddm-hmm-k3.pdf'
PDF_SVG_SCALE = 96 / 72
_LETTER_BOX = (0, 0, 11, 12)
DDM_CROPS = {
    'diagram': ((0.0, 0.0, 190.0, 118.0), (_LETTER_BOX,)),  # its A
    # its D; blank: the state legend's box, frame included
    'session': ((275.0, 131.0, 243.4, 110.0), ((186.6, 54, 57, 34),)),
    # its C, right; blank: the left plot's spine
    'returns': ((124.0, 130.0, 131.0, 113.0), ((0, 0, 4.0, 113.0),)),
    # its E; blank: the legend frame's left edge, beside the RT axes
    'curves': ((0.0, 246.0, 209.0, 114.0), (_LETTER_BOX, (205.0, 0, 4.0, 95))),
}
# Points from the crop's left edge to each vertical axis line it shows,
# measured on the source: the plot's left and right edges, then the next's.
CROP_SPINES = {'returns': (34.8, 129.5), 'curves': (29.5, 99.5, 134.2, 204.2)}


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
# Panel G's time axis: B's right end, reaching back past the whole baseline
# window, which starts 0.35 s before the stimulus.
TRACE_XLIM = (-0.4, 0.6)  # seconds from stimulus onset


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

    The task cartoon is its ``task.svg`` image alone (unused definitions
    dropped); the DDM-HMM figure is its PDF page as SVG, cropped later by
    viewBox.

    Returns
    -------
    dict of str to str
        ``'ddm_hmm'`` or ``'task'`` -> SVG text.
    """
    VECTOR_DIR.mkdir(parents=True, exist_ok=True)
    exports = {'ddm_hmm': [str(DDM_HMM_PDF)],
               'task': [str(ICONS_SRC / 'task.svg'), f'--export-id={TASK_ID}',
                        '--export-id-only', '--vacuum-defs']}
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
    slots = [(panels['task'], Placement(vectors['task'], (), prefix='task'))]
    for key, (region, blanks) in DDM_CROPS.items():
        slots.append((panels[key], Placement(
            vectors['ddm_hmm'], (),
            view_box=tuple(v * PDF_SVG_SCALE for v in region),
            prefix=f'ddm_{key}',
            blanks=tuple(tuple(v * PDF_SVG_SCALE for v in box)
                         for box in blanks))))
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

    Row 1, two columns of one height: the population strip (the task
    cartoon ``'task'`` and schematic ``'events'`` over one square stimulus
    average per population, ``'etas'``); and the DDM-HMM column, C (the
    transition ``'diagram'`` beside an example ``'session'``) above D (model
    selection's ``'returns'`` beside the state ``'curves'``) beside E (the
    state ``'space'``). Row 2: the ρ heatmap ``'rho'``, the ``'traces'``
    (populations by session half) and the ``'contrast'`` coding — the
    summary before its examples.
    """
    # Transparent, because the vector sources are spliced in beneath it.
    fig = plt.figure(figsize=(FIGURE_WIDTH, 3.95), layout='constrained',
                     facecolor='none')
    # Tight padding: constrained layout's defaults leave the rows far apart.
    fig.get_layout_engine().set(h_pad=0.01, hspace=0.0, w_pad=0.01,
                                wspace=0.03)
    top, bottom = fig.subfigures(2, 1, height_ratios=[150, 122], hspace=0.04)
    strip, ddm = top.subfigures(1, 2, width_ratios=[3.0, 4.4], wspace=0.03)
    # Empty spacers between the panels, sized so the gaps come out equal.
    rho, _, traces, _, contrast = bottom.subfigures(
        1, 5, width_ratios=[1.6, 0.075, 2.0, 0.07, 2.15], wspace=0)
    # Crops at one height per row, widths in proportion to aspect.
    c_row, de_row = ddm.subfigures(2, 1, height_ratios=[55, 45])
    d_sub, e_sub = de_row.subfigures(1, 2, width_ratios=[3.0, 1.4], wspace=0)
    panels = {
        **_spaced_rows(strip, STRIP_ROWS),
        **_crop_row(c_row, ['diagram', 'session']),
        **_crop_row(d_sub, ['returns', 'curves']),
        # A subfigure of its own, so its axis labels do not shrink D's row.
        'space': e_sub.subplots(),
        'rho': rho.subplots(1, len(WINDOWS), sharey=True, gridspec_kw={
            'wspace': 0,
            'width_ratios': [len(PANEL_FEATURES[w]) for w in WINDOWS]}),
        # No gap between columns beyond what tick labels claim.
        'traces': traces.subplots(len(SESSION_HALVES), len(TRACE_TARGETS),
                                  sharex=True, sharey=True,
                                  gridspec_kw={'wspace': 0}),
        'contrast': contrast.subplots(1, len(CONTRAST_PANEL_TARGETS),
                                      gridspec_kw={'wspace': 0}),
    }
    return fig, panels


def _crop_row(subfig, keys: list[str]) -> dict:
    """One axes per ``DDM_CROPS`` key, side by side, each as wide as its crop
    is at the row's height."""
    widths = [DDM_CROPS[k][0][2] / DDM_CROPS[k][0][3] for k in keys]
    return dict(zip(keys, subfig.subplots(
        1, len(keys), gridspec_kw={'width_ratios': widths})))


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


def label_populations(axes: np.ndarray, counts: pd.DataFrame) -> None:
    """Caption each population's average above it, one element per line: the
    population, its Cre line, its mice and its sessions, in its color."""
    counts = counts.set_index('target_NM')
    for ax, target_nm in zip(axes, TARGETS):
        row = counts.loc[target_nm]
        ax.set_title(f"{DISPLAY_NAMES.get(target_nm, target_nm)}\n"
                     f"{CRE_LINES[target_nm]}\n{row['mice']} mice\n"
                     f"{row['sessions']} sess.",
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
    for ax, window in zip(axes, WINDOWS):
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
                      rotation=45, ha='right', rotation_mode='anchor')
        if len(labels) > 1:
            ax.set_title(window, pad=2)
        else:
            # Baseline's one column is too narrow for its title level:
            # tilted, and a plain label out of the layout, since constrained
            # layout counts an axes title however it is set and would widen
            # the gap to the next grid.
            ax.annotate(window, (0.5, 1), xycoords='axes fraction',
                        xytext=(0, 2), textcoords='offset points',
                        rotation=45, ha='center', va='bottom',
                        annotation_clip=False, in_layout=False)
    # Populations as the strip labels them; the population is the tick color.
    axes[0].set_yticks(range(len(TARGETS)),
                       [DISPLAY_NAMES.get(t, t) for t in TARGETS])
    for tick, target_nm in zip(axes[0].get_yticklabels(), TARGETS):
        tick.set_color(TARGETNM_COLORS[target_nm])
    for ax in axes[1:]:
        ax.tick_params(axis='y', left=False)
    colorbar = axes[0].figure.colorbar(
        image, ax=axes, shrink=0.8, aspect=30, ticks=[-1, 0, 1])
    colorbar.ax.set_title('ρ with\nPC1', fontsize=LABEL_SIZE, loc='left')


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
        ax.set_xticks([0, 0.5])
    for ax, target_nm in zip(axes[0], TRACE_TARGETS):
        ax.set_title(DISPLAY_NAMES.get(target_nm, target_nm),
                     color=TARGETNM_COLORS[target_nm], pad=2)
    for ax, half in zip(axes[:, 0], SESSION_HALVES):
        ax.set_ylabel(f'{half} trials')
    for ax in axes[:, 1:].flat:
        ax.tick_params(axis='y', left=False)
    for ax in axes[0]:
        ax.tick_params(axis='x', bottom=False)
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
    bandwidth), converted to density over time. In log time, because
    response times are skewed over two orders of magnitude and one bandwidth
    fits them there. Each curve is scaled to its own peak: errors are rare
    enough that a shared scale leaves theirs a flat line.

    Returns
    -------
    dict of int to numpy.ndarray
        ``feedbackType`` -> density over ``t``, peaking at 1.
    """
    curves = {}
    for outcome in OUTCOME_COLORS:
        kde = gaussian_kde(np.log(response_times.loc[
            response_times['feedbackType'] == outcome, 'response_time']))
        density = kde(np.log(t)) / t
        curves[outcome] = density / density.max()
    return curves


def draw_trial_events(ax: plt.Axes, response_times: pd.DataFrame) -> None:
    """Schematic trial, on a real time axis from stimulus onset, rows top to
    bottom: the stimulus (on until feedback, named on either side of its
    bar by its onset and the feedback), the wheel (turned to threshold), the
    outcome at feedback (water on correct trials, a noise and a timeout on
    errors) and the reaction-time distributions as smooth curves
    (:func:`response_time_curves`) mirrored about one baseline: correct
    trials above, errors below at half the height, a caret on each curve at
    its median, pointing at it from outside. Reaction time is feedback less stimulus onset, as the
    abstract uses it (the repo's ``response_time``). The example trial's
    feedback is the median correct one. A scale bar instead of a time axis;
    the markers drawn over the event lines."""
    t_feedback = response_times.loc[response_times['feedbackType'] == 1,
                                    'response_time'].median()
    # Two lines, so the labels leave room for the cartoon beside them.
    rows = {'reaction\ntime (RT)': 0, 'outcome': 1, 'wheel': 2, '': 3}
    t = np.linspace(0.01, EVENTS_XLIM[1], 400)
    base = rows['reaction\ntime (RT)']
    heights = {1: 0.45, -1: -0.225}  # signed: correct up, errors down
    carets = {1: 'v', -1: '^'}
    for outcome, curve in response_time_curves(response_times, t).items():
        edge = base + heights[outcome] * curve
        ax.fill_between(t, base, edge, color=OUTCOME_COLORS[outcome],
                        alpha=0.25, linewidth=0)
        ax.plot(t, edge, color=OUTCOME_COLORS[outcome], linewidth=0.6)
        median = response_times.loc[response_times['feedbackType'] == outcome,
                                    'response_time'].median()
        ax.plot(median, np.interp(median, t, edge)
                + 0.08 * np.sign(heights[outcome]), marker=carets[outcome],
                color=OUTCOME_COLORS[outcome], markersize=2.5,
                markeredgewidth=0, linestyle='none', zorder=3)
    ax.add_patch(Rectangle((0, rows[''] - 0.25), t_feedback, 0.5,
                           facecolor='0.6', edgecolor='none'))
    # The wheel turned smoothly to threshold over the last quarter second.
    wheel_t = np.linspace(EVENTS_XLIM[0], EVENTS_XLIM[1], 400)
    ramp = np.clip((wheel_t - t_feedback + 0.25) / 0.25, 0, 1)
    ax.plot(wheel_t, rows['wheel'] - 0.25 + 0.5 * ramp ** 2 * (3 - 2 * ramp),
            color='k', linewidth=0.8)
    for y, marker, color, text in ((0.18, 'o', WATER_COLOR, 'water'),
                                   (-0.18, 'x', OUTCOME_COLORS[-1],
                                    'noise, 2 s timeout')):
        ax.plot(t_feedback, rows['outcome'] + y, marker=marker, color=color,
                markersize=2.5, markeredgewidth=0.8, linestyle='none',
                zorder=3)
        ax.text(t_feedback + 0.07, rows['outcome'] + y, text, color=color,
                fontsize=TICK_SIZE, va='center')
    # Row labels either side of the bar, each at its own line.
    for x, text, ha, offset in ((0, 'stimulus', 'right', -0.04),
                                (t_feedback, 'feedback', 'left', 0.04)):
        ax.axvline(x, color='gray', linestyle='--', linewidth=0.5, zorder=1)
        ax.text(x + offset, rows[''], text, fontsize=TICK_SIZE, ha=ha,
                va='center')
    ax.plot([1.5, 2.0], [-0.6, -0.6], color='k', linewidth=0.8)
    ax.text(1.75, -0.65, '0.5 s', fontsize=TICK_SIZE, ha='center', va='top')
    ax.set_xlim(EVENTS_XLIM)
    ax.set_ylim(-1.0, rows[''] + 0.3)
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
        ax.set_box_aspect(1)
        if ax is not axes[0]:
            ax.tick_params(left=False, labelleft=False)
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
    right edge, its bottom level with the first column's x label's, in
    ``CONTRAST_KEY_SIZE`` so the two fit one row; gray, since each
    population has its own hue. Read off the laid-out figure, so call it
    after :func:`edge_letters` has drawn it; out of the layout."""
    fig = axes[0].figure.figure  # the root figure, not the strip's subfigure
    y = axes[0].xaxis.label.get_window_extent().y0 / fig.bbox.height
    grays = plt.colormaps['Greys']
    handles = [Line2D([], [], linestyle='none')] + [
        Line2D([], [], linewidth=0.8,
               color=grays(0.3 + 0.7 * i / (len(ANALYSIS_CONTRASTS) - 1)))
        for i in range(len(ANALYSIS_CONTRASTS))]
    legend = axes[-1].legend(
        handles, ['contrast (%):'] + [f'{c:g}' for c in ANALYSIS_CONTRASTS],
        ncol=len(handles), frameon=False, fontsize=CONTRAST_KEY_SIZE,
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
    draw_etas(panels['etas'], store['etas'])
    label_populations(panels['etas'], store['counts'])
    # C at its row's left edge, in line with D's; D's two crops together.
    panels['diagram'].set_anchor('NW')
    panels['returns'].set_anchor('E')
    panels['curves'].set_anchor('W')
    panel_letter(panels['diagram'], 'C', x=0.0, inside=True)
    draw_state_space(panels['space'], pd.read_parquet(DDM_HMM_VALUES_FPATH))
    draw_pc1_panel(panels['rho'], pd.concat(
        [pd.read_csv(CCA_DIR / f'{window}_pc1_rho.csv') for window in WINDOWS]))
    draw_state_traces(panels['traces'], store['traces'])
    draw_contrast_coding(panels['contrast'], pd.concat(
        [pd.read_parquet(CCA_DIR / f'{window}_states.parquet')
         for window in CONTRAST_WINDOWS], ignore_index=True),
        label_size=LABEL_SIZE, marker_size=CONTRAST_MARKER_SIZE)
    for ax, target_nm in zip(panels['contrast'], CONTRAST_PANEL_TARGETS):
        ax.set_title(DISPLAY_NAMES.get(target_nm, target_nm),
                     color=TARGETNM_COLORS[target_nm], pad=2)  # as G's
        # Tight y ticks and label: three panels share the column.
        ax.tick_params(axis='y', pad=1)
        ax.yaxis.labelpad = 1
        ax.yaxis.set_major_locator(MaxNLocator(3))
    # F, G and H level at the top; F's group carries its colorbar.
    align_tops(fig, [panels['rho'][0].figure.axes,
                     list(panels['traces'].flat), list(panels['contrast'])])
    align_task_row(panels['task'], panels['events'], panels['etas'][0])
    # D's plots evenly spaced; E beside D, both lettered at their row's top,
    # E's y label starting where its letter ends; B dropped so its bottom
    # is level with D's.
    even_crop_gaps(panels['returns'], panels['curves'])
    shift_beside(panels['space'], panels['curves'])
    edge_letters(fig, [('D', panels['returns'], panels['returns'])],
                 x_from=panels['diagram'])
    e_letter, = edge_letters(fig, [('E', panels['space'], panels['returns'])])
    shift_beside(panels['space'], e_letter, gap=0)
    align_bottoms(list(panels['etas']), panels['returns'])
    for axes in (panels['traces'][0], panels['contrast']):
        lower_legend(axes)
    # F, G and H level with the legends; G in line with its y label.
    traces_fig = panels['traces'][0, 0].figure
    legend = traces_fig.legends[0]
    edge_letters(fig, [('F', panels['rho'][0], legend),
                       ('H', panels['contrast'][0], legend)])
    edge_letters(fig, [('G', panels['traces'][0, 0], legend)],
                 x_from=next(text for text in traces_fig.texts
                             if text.get_text() == 'GCaMP (z)'))
    # A hangs inside the figure's top edge, level with C; A and B in F's
    # column.
    edge_letters(fig, [('A', panels['task'], panels['diagram']),
                       ('B', panels['etas'][0])], x_from=panels['rho'][0])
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


def align_task_row(cartoon: plt.Axes, events: plt.Axes,
                   first_eta: plt.Axes, gap: float = 3.0) -> None:
    """Move A's cartoon right, in line with B's first axes, and narrow the
    trial schematic from the left so its row labels clear the cartoon by
    ``gap`` points; its right edge stays put. Call once the layout is frozen
    (:func:`align_tops`), or the layout engine undoes it."""
    box = cartoon.get_position()
    cartoon.set_position([first_eta.get_position().x0, box.y0, box.width,
                          box.height])
    fig = cartoon.figure.figure
    fig.canvas.draw()
    overlap = (cartoon.get_window_extent().x1 + gap * fig.dpi / 72
               - events.get_tightbbox().x0)
    if overlap > 0:
        box = events.get_position()
        shift = overlap / cartoon.figure.bbox.width
        events.set_position([box.x0 + shift, box.y0, box.width - shift,
                             box.height])


def lower_legend(axes: Iterable[plt.Axes], gap: float = 1.0) -> None:
    """Drop the legend of the subfigure holding ``axes`` to sit ``gap``
    points above their highest title, keeping its right edge.
    :func:`align_tops` lowers the axes and leaves the legend at the
    subfigure's top; call it after."""
    axes = list(axes)
    fig = axes[0].figure.figure
    fig.canvas.draw()
    legend = axes[0].figure.legends[0]
    right = legend.get_window_extent().x1
    top = max(ax.title.get_window_extent().y1 for ax in axes)
    legend.set_loc('lower right')
    legend.set_bbox_to_anchor(
        (right / fig.bbox.width, (top + gap * fig.dpi / 72) / fig.bbox.height),
        transform=fig.transFigure)


def _shift_x(ax: plt.Axes, dx: float) -> None:
    """Move ``ax`` ``dx`` display pixels sideways."""
    box = ax.get_window_extent()
    ax.set_position(Bbox.from_extents(box.x0 + dx, box.y0, box.x1 + dx,
                                      box.y1).transformed(
        ax.figure.transSubfigure.inverted()))


def shift_beside(ax: plt.Axes, left: plt.Artist, gap: float = 4.0) -> None:
    """Move ``ax`` sideways so its decorations' left edge sits ``gap``
    points right of ``left``'s right edge. Call once the layout is frozen
    (:func:`align_tops`)."""
    fig = ax.figure.figure
    fig.canvas.draw()
    _shift_x(ax, left.get_window_extent().x1 + gap * fig.dpi / 72
             - ax.get_tightbbox().x0)


def even_crop_gaps(returns: plt.Axes, curves: plt.Axes) -> None:
    """Move D's ``returns`` crop sideways so the gap between its plot and the
    accuracy plot equals the gap between the accuracy and RT plots, from the
    axis lines ``CROP_SPINES`` locates in each crop. Call once the layout is
    frozen (:func:`align_tops`)."""
    returns.figure.figure.canvas.draw()
    scale = {key: ax.get_window_extent().width / DDM_CROPS[key][0][2]
             for key, ax in (('returns', returns), ('curves', curves))}
    accuracy_left, accuracy_right, rt_left, _ = CROP_SPINES['curves']
    gap = (rt_left - accuracy_right) * scale['curves']
    target = (curves.get_window_extent().x0 + accuracy_left * scale['curves']
              - gap)
    _shift_x(returns, target - (returns.get_window_extent().x0
                                + CROP_SPINES['returns'][1] * scale['returns']))


def align_bottoms(axes: list[plt.Axes], ref: plt.Axes) -> None:
    """Move ``axes`` vertically, together, so the lowest bottom of their
    decorations (an x label; a crop's own bottom edge) is level with
    ``ref``'s. Call once the layout is frozen (:func:`align_tops`)."""
    fig = ref.figure.figure
    fig.canvas.draw()
    dy = ref.get_tightbbox().y0 - min(ax.get_tightbbox().y0 for ax in axes)
    for ax in axes:
        box = ax.get_window_extent()
        ax.set_position(Bbox.from_extents(box.x0, box.y0 + dy, box.x1,
                                          box.y1 + dy).transformed(
            ax.figure.transSubfigure.inverted()))


def edge_letters(fig: plt.Figure, items: list[tuple],
                 x_from: plt.Artist | None = None) -> list[plt.Text]:
    """Letter each axes at its decorations' top-left corner (tick and axis
    labels, title included), without taking layout space — so a panel
    extends no further left than its labels and no label runs into it.

    An item ``(letter, ax, level)`` instead hangs the letter from the top of
    ``level``, any artist, level with a neighbour lettered inside its corner
    or with a legend. ``x_from`` sets every item's left edge to that
    artist's left edge instead, aligning the letters in a column. Returns
    the letters, in item order.
    """
    fig.canvas.draw()  # lays the figure out, fixing the positions read here
    letters = []
    for letter, ax, *level in items:
        bbox = ax.get_tightbbox()
        x = (x_from or ax).get_tightbbox().x0 / fig.bbox.width
        if level:
            y, va = level[0].get_window_extent().y1, 'top'
        else:
            y, va = max(bbox.y1, ax.get_window_extent().y1), 'bottom'
        letters.append(fig.text(
            x, y / fig.bbox.height, letter, fontweight='bold',
            fontsize=LETTER_SIZE, ha='left', va=va, in_layout=False))
    return letters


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
