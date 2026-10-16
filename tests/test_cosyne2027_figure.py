"""Tests for scripts/cosyne2027_figure.py's own computation."""
import xml.etree.ElementTree as ET

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from matplotlib.colors import to_rgb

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


def test_draw_contrast_coding_one_axes_per_target_lines_by_window():
    # Each target: one fiber, three states, both windows. The coefficient
    # encodes target, window and state so a misplaced line reads wrong; PC1
    # is out of state order, so the line must be sorted by PC1.
    pc1 = {1: 0.5, 2: -1.0, 3: 2.0}
    states = pd.DataFrame([
        {'window': window, 'target_NM': target_nm, 'subject': f'M{c}',
         'hemisphere': 'l', 'state': state, 'PC1': pc1[state],
         'contrast_shrunk': (1 if window == 'stimulus' else -1)
         * (10 * c + state)}
        for c, target_nm in enumerate(fig1.CONTRAST_TARGETS)
        for window in fig1.CONTRAST_WINDOWS for state in pc1])
    _, axes = plt.subplots(1, len(fig1.CONTRAST_TARGETS))
    fig1.draw_contrast_coding(axes, states)
    for c, (ax, target_nm) in enumerate(zip(axes, fig1.CONTRAST_TARGETS)):
        assert ax.get_title() == target_nm
        lines = {line.get_color(): line.get_ydata().tolist()
                 for line in ax.lines if line.get_color() != 'gray'
                 or line.get_linestyle() == '-'}
        for window, (color, _) in fig1.CONTRAST_WINDOWS.items():
            sign = 1 if window == 'stimulus' else -1
            assert lines[color] == [sign * (10 * c + s) for s in (2, 1, 3)]
        # Points in their within-mouse PC1 rank color: state 2 most engaged.
        colors = [tuple(p.get_facecolor()[0][:3]) for p in ax.collections]
        assert colors[0] == pytest.approx(to_rgb(fig1.STATE_RANK_COLORS[0]))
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
