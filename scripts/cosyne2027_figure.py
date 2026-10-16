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
from itertools import product
from typing import NamedTuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from matplotlib.text import Annotation
from matplotlib.transforms import Bbox

from iblnm.config import (
    DDM_HMM_K, PROJECT_ROOT, RESPONSES, RESPONSES_DIR, SESSIONS_FPATH,
    SESSIONS_H5_DIR, TARGETNM_COLORS, TARGETNM2POSITION,
)
from iblnm.data import PhotometrySessionGroup
from iblnm.io import _get_default_connection
from iblnm.vis import (
    draw_forest, draw_state_encoding_panel,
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
# Left column rows, top to bottom: spacer, brains, spacer, A, spacer, B,
# spacer. A and B are 3 rows tall each; the spacers above them hold their
# formulas.
STRIP_ROWS = [0.7, 26, 18.65, 31, 14.65, 31, 0.01]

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

# Forest-plot rows, (key column, key value, predictor, label), from
# scripts/cosyne2027.py's tables. The same three behaviors, in the same order,
# in both panels. A: the stimulus response's unique variance from each
# behavior; B: each behavior's unique variance from baseline activity.
ENCODING_EFFECTS = [
    ('event', 'stimOnTrigger_times', 'choice_side', 'choice'),
    ('event', 'stimOnTrigger_times', 'reward', 'outcome'),
    ('event', 'stimOnTrigger_times', 'log_response_time', 'RT'),
]
PREDICTION_EFFECTS = [
    ('outcome', 'choice', 'baseline', 'choice'),
    ('outcome', 'accuracy', 'baseline', 'outcome'),
    ('outcome', 'log_response_time', 'baseline', 'RT'),
]
# Each panel's model (scripts/cosyne2027.py), as (text, tested) segments for
# draw_formula: the scored terms bold, the covariates gray. Spaces trail a
# segment, never lead one: a leading space takes no width when placed.
_COVARIATES = '+ C(contrast)*side + C(block) + ITI length'
ENCODING_FORMULA = [('response ~ ', False), ('choice ', True),
                    ('+ ', False), ('outcome ', True), ('+ ', False),
                    ('log(RT) ', True),
                    (f'{_COVARIATES} + movement vigor', False)]
PREDICTION_FORMULA = [('{choice, outcome, log(RT)} ~ ', False),
                      ('baseline activity ', True), (_COVARIATES, False)]
MIN_FOREST_SPAN = 0.02  # ΔR²
FORMULA_PAD = 2  # points between A's and B's formula and their axes
COSYNE2027_DIR = PROJECT_ROOT / 'results/cosyne2027'
UNIQUE_VARIANCE_LABEL = 'ΔR² above null'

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
PARAM_LABELS = {'PC1': 'PC1: disengagement', 'k': 'drift gain (k)',
                'contra_bias': 'contra. bias (a₀ toward contra side)'}
STATE_ALPHA = 0.05

# Panel G's columns: the two populations with both signatures, then NE
# (response only). Its rows are the halves of each session's trials, so a
# drift over the session cannot pass for a state difference.
TRACE_TARGETS = ('VTA-DA', 'NBM-ACh', 'LC-NE')
SESSION_HALVES = ('early', 'late')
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


def label_session_half(trials: pd.DataFrame) -> pd.DataFrame:
    """``trials`` plus ``half``: 'early' for the first half of each session's
    trials (``eid``, ordered by ``trial``), 'late' for the rest; an odd
    session's middle trial is late."""
    early = trials.groupby('eid')['trial'].rank(pct=True) <= 0.5
    return trials.assign(half=np.where(early, *SESSION_HALVES))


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


def effect_rows(table: pd.DataFrame, target_nm: str,
                effects: list[tuple]) -> pd.DataFrame:
    """One target's per-target table rows, one per effect, in effect order.

    Parameters
    ----------
    table : pandas.DataFrame
        Per-target pooled table, keyed on ``target_NM``, ``predictor`` and
        each effect's key column.
    effects : list of tuple
        ``(key column, key value, predictor, label)``.
    """
    target = table[table['target_NM'] == target_nm]
    return pd.concat([
        target[(target[column] == value) & (target['predictor'] == predictor)]
        for column, value, predictor, _ in effects], ignore_index=True)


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
        ``(axes, Placement without its box, scale)``, the box filled in by
        :func:`place_vectors` once the figure is laid out. The brains are
        drawn ``BRAIN_SCALE`` times their axes, over the gaps between
        columns, which are otherwise too narrow for them.
    """
    slots = []
    for ax, target_nm in zip(panels['strip'][0], TARGETS):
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

    Row 1, two columns of one height: the population strip (``'strip'``: one
    column per population, its brain above the A and B forest plots); and C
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
    g, h, i = bottom.subfigures(1, 3, width_ratios=[2.5, 2.2, 1.3])
    # Diagram and curves at one height, widths in proportion to aspect; the
    # example session under the diagram, the state space under the curves.
    ce_row, df_row = ddm.subfigures(2, 1, height_ratios=[70, 78])
    ce_widths = [DDM_CROPS[k][0][2] / DDM_CROPS[k][0][3] for k in 'CE']
    params = list(dict.fromkeys(param for *_, param in STATE_ROWS))
    panels = {
        # Brains, A, B at fixed sizes (row heights in points); the height
        # left over in the column goes to the empty rows around them.
        'strip': _spaced_rows(strip, STRIP_ROWS),
        **dict(zip('CE', ce_row.subplots(
            1, 2, gridspec_kw={'width_ratios': ce_widths}))),
        # Separate subfigures, so E's axis labels do not shrink D's row.
        **{key: sub.subplots() for key, sub in zip(
            'DF', df_row.subfigures(1, 2, width_ratios=[1.75, 1.0], wspace=0))},
        'G': g.subplots(len(params), 1, squeeze=False, gridspec_kw={
            'height_ratios': [sum(p == param for *_, p in STATE_ROWS)
                              for param in params]}),
        'H': h.subplots(len(SESSION_HALVES), len(TRACE_TARGETS), sharex=True,
                        sharey=True),
        'I': i.subplots(1, 1, squeeze=False),
    }
    panels['F'] = np.array([[panels['F']]])
    return fig, panels


def _spaced_rows(subfig, heights: list[float]) -> np.ndarray:
    """``len(TARGETS)`` columns of axes in rows of the given relative
    heights, the odd rows (brains, A, B) returned and the even rows left as
    empty spacers."""
    axes = subfig.subplots(len(heights), len(TARGETS),
                           gridspec_kw={'height_ratios': heights})
    for ax in axes[::2].flat:
        ax.remove()
    return axes[1::2]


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
                     linespacing=1.0, pad=7)  # clears the enlarged brain


def draw_formula(axes: Iterable[plt.Axes],
                 segments: list[tuple[str, bool]]) -> list:
    """Write a model formula centered just above a row of axes, the tested
    terms bold black and the rest gray.

    Each segment is placed at the right end of the one before it, so the
    styles can differ within one line. The first is anchored to the row's
    top center, read at draw time so it follows the layout, and offset left
    by half the line's width, which depends on the fonts alone. Out of the
    layout, like the letters.

    Parameters
    ----------
    axes : iterable of matplotlib.axes.Axes
        The row the formula spans.
    segments : list of (str, bool)
        The formula's pieces in order, each with whether it is tested.

    Returns
    -------
    list of matplotlib.text.Annotation
        One per segment, in order.
    """
    axes = list(axes)
    fig = axes[0].figure

    def row(renderer) -> Bbox:
        return Bbox.union([ax.get_window_extent(renderer) for ax in axes])

    texts, anchor = [], {'xy': (0.5, 1), 'xycoords': row,
                         'xytext': (0, FORMULA_PAD),
                         'textcoords': 'offset points'}
    for text, tested in segments:
        texts.append(fig.add_artist(Annotation(
            text, **anchor, va='bottom', fontsize=TICK_SIZE,
            fontweight='bold' if tested else 'normal',
            color='black' if tested else 'gray', annotation_clip=False,
            in_layout=False)))
        anchor = {'xy': (1, 0), 'xycoords': texts[-1]}
    renderer = fig.canvas.get_renderer()
    width = sum(t.get_window_extent(renderer).width for t in texts)
    texts[0].xyann = (-width / 2 * 72 / fig.dpi, FORMULA_PAD)
    return texts


def draw_forest_column(axes: np.ndarray, target_nm: str,
                       tables: tuple[pd.DataFrame, pd.DataFrame]) -> None:
    """One population's A (encoding) and B (prediction) forest plots, each on
    its own x-scale, marks scaled to the abstract's figure."""
    for ax, table, effects in zip(axes, tables,
                                  (ENCODING_EFFECTS, PREDICTION_EFFECTS)):
        draw_forest(ax, effect_rows(table, target_nm, effects),
                    [label for *_, label in effects],
                    TARGETNM_COLORS[target_nm])
        for artist in ax.collections:
            match artist.get_gid():
                case 'pooled':
                    artist.set_sizes([9])
                    artist.set_linewidth(0.6)
                    # Filled gray when not significant, not hollow.
                    artist.set_facecolors(artist.get_edgecolors())
                case 'interval':
                    artist.set_linewidth(1.0)
        ax.tick_params(labelsize=TICK_SIZE)
        for label in ax.get_yticklabels():
            label.set(multialignment='center', linespacing=0.85)
        # Two ticks, 0 and the top rounded up to 0.01 with a floor, so a null
        # population's tiny intervals do not zoom to three-decimal ticks.
        low, high = ax.get_xlim()
        top = max(np.ceil(high * 100) / 100, MIN_FOREST_SPAN)
        ax.set_xlim(min(low, -0.1 * top), 1.1 * top)  # room past the tick
        ax.set_xticks([0, top], ['0.00', f'{top:.2f}'])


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


def draw_state_heatmap(axes: np.ndarray, rho: pd.DataFrame,
                       q: pd.DataFrame) -> None:
    """ρ heatmaps, one grid per state parameter, titled by it, cells with
    q < ``STATE_ALPHA`` outlined. Each row is labelled ``factor\\n@ event``
    on the left."""
    params = rho.index.get_level_values('param')
    for ax, param in zip(axes[:, 0], dict.fromkeys(params)):
        rows = params == param
        image = ax.imshow(rho[rows].to_numpy(), cmap='RdBu_r', vmin=-1,
                          vmax=1, aspect='auto', interpolation='nearest')
        # Outlines on the cell borders, unclipped so the axes edge does not
        # halve them.
        for row, col in zip(*np.nonzero((q[rows] < STATE_ALPHA).to_numpy())):
            ax.add_patch(Rectangle((col - 0.5, row - 0.5), 1, 1, fill=False,
                                   edgecolor='k', linewidth=1.6,
                                   clip_on=False))
        ax.set_yticks(range(rows.sum()), [
            f'{FACTOR_LABELS[quantity]}\n@ {measure}'
            for measure, quantity, _ in rho[rows].index],
            multialignment='center')
        ax.set_title(PARAM_LABELS[param], pad=2)
        ax.set_xticks([])
    # Region names only; the population is the tick color.
    axes[-1, 0].set_xticks(range(len(TARGETS)),
                           [DISPLAY_NAMES.get(t, t).split('-')[0]
                            for t in TARGETS])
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
    ax.set_xlabel('PC1: disengagement')
    ax.set_ylabel('Contrast encoding (SD)')
    ax.set_title('VTA-DA', color=TARGETNM_COLORS['VTA-DA'])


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
        ax.axvline(0, color='gray', linestyle='--', linewidth=0.5)
        ax.set_xlim(TRACE_XLIM)
    for ax, target_nm in zip(axes[0], TRACE_TARGETS):
        ax.set_title(DISPLAY_NAMES.get(target_nm, target_nm),
                     color=TARGETNM_COLORS[target_nm], pad=2)
    for ax, half in zip(axes[:, 0], SESSION_HALVES):
        ax.set_ylabel(f'{half} trials')
    axes[0, 0].figure.supxlabel('time from stimulus (s)', fontsize=LABEL_SIZE)
    axes[0, 0].figure.supylabel('GCaMP (z)', fontsize=LABEL_SIZE)
    # Above the grid, since no corner is empty in every population; right,
    # clear of the panel letter.
    axes[0, 0].figure.legend(*axes[0, 0].get_legend_handles_labels(),
                             frameon=False, loc='outside upper right',
                             ncols=2, handlelength=1, columnspacing=1)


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
    least engaged state, in each half of the session, mean ± within-mouse
    s.e.m. over mice.

    Narrows ``group`` to the trace targets. The trials are those the stimulus
    model fitted (its stored magnitude table), each given its DDM state and
    its session half (:func:`label_session_half`); traces are masked past
    feedback and not baseline-subtracted (:func:`masked_recordings`),
    averaged within mouse × half × state, then over mice, the SEM with each
    mouse's mean over the two states in that half removed
    (``subject_within``).

    Returns
    -------
    pandas.DataFrame
        ``target_NM``, ``event``, ``half``, ``engagement``, ``time``,
        ``mean``, ``sem``, ``n`` (mice).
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
    trials = label_engagement(
        magnitudes.merge(states[['eid', 'trial', 'state', 'half']],
                         on=['eid', 'trial']),
        ranks)
    masking = RESPONSES['stimulus']['masking_events']
    return condition_traces(
        masked_recordings(_cohort_recordings(group, group.recordings), masking),
        trials, masking, mode='subject_within', correct=False,
        group_cols=['target_NM', 'event', 'half', 'engagement', 'time'],
        center_across=['engagement'])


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
    plt.rcParams.update({'font.size': LABEL_SIZE, 'axes.titlesize': LABEL_SIZE,
                         'axes.labelsize': LABEL_SIZE,
                         'xtick.labelsize': TICK_SIZE,
                         'ytick.labelsize': TICK_SIZE,
                         'legend.fontsize': LABEL_SIZE,
                         'svg.fonttype': 'none', 'pdf.fonttype': 42})
    fig, panels = layout()
    slots = vector_slots(panels, export_vectors())
    strip = panels['strip']
    label_brains(strip[0], store['counts'])
    tables = tuple(pd.read_csv(COSYNE2027_DIR / f'{stem}_target.csv')
                   for stem in ('response', 'baseline'))
    for c, target_nm in enumerate(TARGETS):
        draw_forest_column(strip[1:, c], target_nm, tables)
        if c:
            for ax in strip[1:, c]:
                ax.set_yticklabels([])
    for row, formula in zip(strip[1:], (ENCODING_FORMULA,
                                        PREDICTION_FORMULA)):
        draw_formula(row, formula)
    strip[0, 0].figure.supxlabel(UNIQUE_VARIANCE_LABEL, fontsize=LABEL_SIZE)
    for letter in 'CE':  # top-aligned: diagram and curves read as one panel
        panels[letter].set_anchor('N')
    for letter in 'CD':  # the state curves (crop E) belong to panel C
        panel_letter(panels[letter], letter, x=0.0, inside=True)
    values = pd.read_parquet(DDM_HMM_VALUES_FPATH)
    ranks = engagement_ranks(values)
    draw_state_space(panels['F'][0, 0], values)
    draw_state_heatmap(panels['G'],
                       *state_rho_matrix(pd.read_csv(DDM_HMM_STATS_FPATH)))
    draw_state_traces(panels['H'], store['traces'])
    draw_contrast_coding(panels['I'][0, 0], values, ranks)
    edge_letters(fig, [('A', strip[1, 0]), ('B', strip[2, 0]),
                       ('E', panels['F'][0, 0], panels['D']),
                       ('F', panels['G'][0, 0]), ('G', panels['H'][0, 0]),
                       ('H', panels['I'][0, 0])])
    return fig, slots


def edge_letters(fig: plt.Figure, items: list[tuple]) -> None:
    """Letter each axes at its decorations' top-left corner (tick and axis
    labels, title included), without taking layout space — so a panel
    extends no further left than its labels and no label runs into it.

    An item ``(letter, ax, level_ax)`` instead hangs the letter from
    ``level_ax``'s top, level with a neighbour lettered inside its corner.
    """
    fig.canvas.draw()  # lays the figure out, fixing the positions read here
    for letter, ax, *level in items:
        bbox = ax.get_tightbbox()
        x = bbox.x0 / fig.bbox.width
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
