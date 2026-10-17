"""Tests for scripts/cosyne2027_figure.py's own computation."""
import xml.etree.ElementTree as ET

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import xarray as xr

import scripts.cosyne2027_figure as fig1
from iblnm.data import PhotometrySession


# =========================================================================
# dataset_counts
# =========================================================================

def test_dataset_counts_unique_mice_and_sessions_per_target():
    # VTA-DA: two mice over three sessions, one row per predictor.
    ols = pd.DataFrame([
        {'target_NM': target_nm, 'subject': subject, 'eid': eid,
         'predictor': predictor}
        for target_nm, subject, eid in [('VTA-DA', 'A', 'e1'),
                                        ('VTA-DA', 'A', 'e2'),
                                        ('VTA-DA', 'B', 'e3'),
                                        ('DR-5HT', 'C', 'e4')]
        for predictor in ('contrast', 'side')])
    counts = fig1.dataset_counts(ols)
    assert counts.to_dict('records') == [
        {'target_NM': 'DR-5HT', 'mice': 1, 'sessions': 1},
        {'target_NM': 'VTA-DA', 'mice': 2, 'sessions': 3}]


# =========================================================================
# masked_recordings
# =========================================================================

class _CutSession:
    """Stand-in session: trials plus one region's stimulus-locked cut of 2.0,
    masked by the real ``PhotometrySession`` method."""

    mask_subsequent_events = PhotometrySession.mask_subsequent_events

    def __init__(self):
        self.trials = pd.DataFrame({'trial': [0, 1],
                                    'stimOn_times': [10.0, 20.0],
                                    'feedback_times': [10.3, 20.6]})
        time = np.round(np.arange(-0.5, 1.0, 0.1), 2)
        self.photometry_responses = {'VTA': xr.DataArray(
            np.full((1, 2, time.size), 2.0), dims=('event', 'trial', 'time'),
            coords={'event': ['stimOn_times'], 'trial': [0, 1], 'time': time})}


def test_masked_recordings_blank_after_feedback_without_baseline_subtraction():
    rec = pd.Series({'brain_region': 'VTA'})
    [(_, ps)] = fig1.masked_recordings([(rec, _CutSession())],
                                       ['feedback_times'])
    cut = ps.photometry_responses['VTA'].sel(event='stimOn_times')
    time = cut['time'].values
    for trial, feedback in [(0, 0.3), (1, 0.6)]:
        values = cut.sel(trial=trial).values
        assert np.all(np.isnan(values[time > feedback + 1e-9]))
        assert np.all(values[time <= feedback - 1e-9] == 2.0)


# =========================================================================
# embed_svg
# =========================================================================

_SVG_NS = {'svg': 'http://www.w3.org/2000/svg'}
_HOST = ('<svg xmlns="http://www.w3.org/2000/svg" width="200pt" height="100pt" '
         'viewBox="0 0 200 100"><g id="figure_1"/></svg>')
_SOURCE = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 50 20">'
           '<defs><clipPath id="clip1"><rect width="5" height="5"/></clipPath>'
           '</defs><path id="p1" clip-path="url(#clip1)" d="M0 0L1 1"/></svg>')


def test_embed_svg_nests_source_at_box_with_prefixed_ids():
    placement = fig1.Placement(source=_SOURCE, box=(10, 20, 40, 16),
                               view_box=(5, 0, 25, 10), prefix='brain',
                               blanks=((0, 0, 3, 2), (10, 4, 6, 5)))
    out = ET.fromstring(fig1.embed_svg(_HOST, [placement]))
    [nested] = out.findall('svg:svg', _SVG_NS)
    # Beneath the figure's own artists, so its panel letters stay visible.
    assert list(out)[0] is nested
    assert [nested.get(k) for k in ('x', 'y', 'width', 'height')] == [
        '10', '20', '40', '16']
    assert nested.get('viewBox') == '5 0 25 10'
    path = nested.find('.//svg:path[@id="brain-p1"]', _SVG_NS)
    assert path.get('clip-path') == 'url(#brain-clip1)'
    assert nested.find('.//svg:clipPath[@id="brain-clip1"]', _SVG_NS) is not None
    # Unwanted parts of the source (its panel letter, a legend) are covered by
    # white boxes placed relative to the view's top left, in source units.
    blanks = nested.findall('svg:rect', _SVG_NS)[-2:]
    assert [[b.get(k) for k in ('x', 'y', 'width', 'height', 'fill')]
            for b in blanks] == [['5', '0', '3', '2', 'white'],
                                 ['15', '4', '6', '5', 'white']]
    # Everything is clipped to the view, which not every renderer does for a
    # nested <svg> on its own.
    view_clip = nested.find('.//svg:clipPath[@id="brain-view"]/svg:rect',
                            _SVG_NS)
    assert [view_clip.get(k) for k in ('x', 'y', 'width', 'height')] == [
        '5', '0', '25', '10']
    clipped = nested.find('svg:g[@clip-path="url(#brain-view)"]', _SVG_NS)
    assert clipped.find('.//svg:path[@id="brain-p1"]', _SVG_NS) is not None


def test_svg_box_is_axes_extent_in_points_from_top_left():
    fig = plt.figure(figsize=(10, 5))
    ax = fig.add_axes((0.1, 0.2, 0.3, 0.4))
    assert fig1.svg_box(ax) == pytest.approx((72, 144, 216, 144))
    plt.close(fig)


# =========================================================================
# label_engagement
# =========================================================================

def test_draw_state_traces_targets_in_columns_session_halves_in_rows():
    time = np.linspace(*fig1.TRACE_XLIM, 5)
    traces = pd.DataFrame([
        {'target_NM': target_nm, 'half': half, 'engagement': engagement,
         'time': t, 'sem': 0.1,
         'mean': 10 * r + c + (0.5 if engagement == 'disengaged' else 0.0)}
        for c, target_nm in enumerate(fig1.TRACE_TARGETS)
        for r, half in enumerate(fig1.SESSION_HALVES)
        for engagement in ('engaged', 'disengaged') for t in time])
    _, axes = plt.subplots(len(fig1.SESSION_HALVES), len(fig1.TRACE_TARGETS))
    fig1.draw_state_traces(axes, traces)
    for c, target_nm in enumerate(fig1.TRACE_TARGETS):
        assert axes[0, c].get_title() == fig1.DISPLAY_NAMES.get(
            target_nm, target_nm)
        for r in range(len(fig1.SESSION_HALVES)):
            assert [line.get_ydata()[0] for line in axes[r, c].lines
                    if line.get_label() in fig1.RANK_LABELS] == [
                        10 * r + c, 10 * r + c + 0.5]
    plt.close('all')


def test_label_session_half_splits_each_session_at_its_middle_trial():
    trials = pd.DataFrame({'eid': ['a'] * 4 + ['b'] * 3,
                           'trial': [3, 0, 1, 2, 10, 11, 12]})
    halves = fig1.label_session_half(trials)
    assert halves['half'].tolist() == ['late', 'early', 'early', 'late',
                                       'early', 'late', 'late']


def test_label_engagement_keeps_extreme_states_only():
    ranks = pd.DataFrame({'mouse': ['M1'] * 3, 'state': [1, 2, 3],
                          'rank': [3, 1, 2]})
    trials = pd.DataFrame({'subject': 'M1', 'trial': [0, 1, 2, 3],
                           'state': [1, 2, 3, 2]})
    labelled = fig1.label_engagement(trials, ranks)
    assert labelled[['trial', 'engagement']].to_dict('records') == [
        {'trial': 0, 'engagement': 'disengaged'},
        {'trial': 1, 'engagement': 'engaged'},
        {'trial': 3, 'engagement': 'engaged'}]


def test_response_time_curves_scale_each_outcome_to_its_own_peak():
    """Errors are rarer than correct trials but each curve peaks at 1, so the
    error distribution keeps its shape on the schematic."""
    rng = np.random.default_rng(0)
    response_times = pd.DataFrame({
        'feedbackType': [1] * 900 + [-1] * 100,
        'response_time': np.exp(rng.normal(-0.5, 0.5, 1000))})
    t = np.linspace(0.01, 3.0, 300)
    curves = fig1.response_time_curves(response_times, t)
    assert [curves[o].max() for o in (1, -1)] == pytest.approx([1.0, 1.0])


def test_paired_fibers_keeps_halves_holding_both_states_per_fiber():
    """M1's right fiber has both states early and only one late; its left
    fiber, same mouse and target, has one state early. Only M1-right's early
    trials survive, tagged with a fiber of their own."""
    trials = pd.DataFrame({
        'subject': 'M1', 'target_NM': 'VTA-DA',
        'hemisphere': ['r', 'r', 'r', 'l', 'l'],
        'half': ['early', 'early', 'late', 'early', 'early'],
        'engagement': ['engaged', 'disengaged', 'engaged',
                       'engaged', 'engaged'],
        'trial': [0, 1, 2, 3, 4]})
    kept = fig1.paired_fibers(trials)
    assert kept['trial'].tolist() == [0, 1]
    assert kept['fiber'].nunique() == 1


# =========================================================================
# align_tops
# =========================================================================

def test_align_tops_brings_every_group_to_the_lowest_top_keeping_bottoms():
    """Three subfigures whose decorations leave their axes at different
    heights end level with the lowest; each group keeps its bottom, and a
    two-row group keeps its rows' proportions."""
    fig = plt.figure(figsize=(6, 3), layout='constrained')
    left, middle, right = fig.subfigures(1, 3)
    single = left.subplots()
    stacked = middle.subplots(2, 1)
    titled = right.subplots()
    titled.set_title('two\nlines\nof title')
    groups = [[single], list(stacked), [titled]]
    fig.canvas.draw()
    before = [[ax.get_window_extent() for ax in group] for group in groups]

    fig1.align_tops(fig, groups)
    fig.canvas.draw()
    after = [[ax.get_window_extent() for ax in group] for group in groups]

    tops = [max(box.y1 for box in group) for group in after]
    assert tops == pytest.approx([before[2][0].y1] * 3)
    for old, new in zip(before, after):
        assert min(box.y0 for box in new) == pytest.approx(
            min(box.y0 for box in old))
    upper, lower = after[1]
    assert upper.height == pytest.approx(lower.height)
    plt.close(fig)
