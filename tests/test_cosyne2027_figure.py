"""Tests for scripts/cosyne2027_figure.py's own computation."""
import xml.etree.ElementTree as ET

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from matplotlib.transforms import Bbox

import scripts.cosyne2027_figure as fig1
from iblnm.data import PhotometrySession


# =========================================================================
# engagement_ranks
# =========================================================================

def test_engagement_ranks_one_row_per_state_lowest_pc1_first():
    # Two mice x three states, each state repeated once per measure, as
    # encoding_values.parquet holds them.
    pc1 = {('M1', 1): 0.5, ('M1', 2): -2.4, ('M1', 3): 2.0,
           ('M2', 1): -1.0, ('M2', 2): 0.0, ('M2', 3): 1.0}
    values = pd.DataFrame([
        {'mouse': mouse, 'state': state, 'PC1': value, 'measure': measure}
        for (mouse, state), value in pc1.items()
        for measure in ('baseline', 'stimulus')])
    ranks = fig1.engagement_ranks(values).set_index(['mouse', 'state'])['rank']
    assert len(ranks) == 6
    assert ranks.to_dict() == {('M1', 1): 2, ('M1', 2): 1, ('M1', 3): 3,
                               ('M2', 1): 1, ('M2', 2): 2, ('M2', 3): 3}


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
# effect_rows
# =========================================================================

def test_effect_rows_one_target_in_effect_order():
    # Two events × two predictors for two targets; the effects ask for three
    # of VTA-DA's cells, out of table order.
    table = pd.DataFrame([
        {'target_NM': t, 'event': e, 'predictor': p,
         'delta_r2_above_null': i}
        for i, (t, e, p) in enumerate(
            (t, e, p) for t in ('VTA-DA', 'DR-5HT')
            for e in ('stim', 'fb') for p in ('contrast', 'reward'))])
    effects = [('event', 'fb', 'reward', 'r'), ('event', 'stim', 'contrast', 'c'),
               ('event', 'stim', 'reward', 'x')]
    rows = fig1.effect_rows(table, 'VTA-DA', effects)
    assert rows['delta_r2_above_null'].tolist() == [3, 0, 1]


def test_draw_formula_bolds_tested_terms_and_grays_covariates():
    fig, axes = plt.subplots(1, 3)
    texts = fig1.draw_formula(axes, [('y ~ ', False), ('choice ', True),
                                     ('+ side', False)])
    assert ''.join(t.get_text() for t in texts) == 'y ~ choice + side'
    styles = [(t.get_fontweight(), t.get_color()) for t in texts]
    assert styles[1] == ('bold', 'black')
    assert styles[0] == styles[2] == ('normal', 'gray')
    plt.close(fig)


def test_draw_formula_centers_the_line_over_the_row_of_axes():
    fig, axes = plt.subplots(1, 3, figsize=(6, 2))
    texts = fig1.draw_formula(axes, [('response ~ ', False), ('choice ', True),
                                     ('+ C(contrast)*side', False)])
    renderer = fig.canvas.get_renderer()
    fig.canvas.draw()
    line = Bbox.union([t.get_window_extent(renderer) for t in texts])
    row = Bbox.union([ax.get_window_extent(renderer) for ax in axes])
    assert (line.x0 + line.x1) / 2 == pytest.approx((row.x0 + row.x1) / 2,
                                                    abs=1)
    assert line.y0 > row.y1
    plt.close(fig)


def test_panels_a_and_b_read_the_same_behaviors_in_the_same_order():
    # The cosyne2027 tables as written: A keyed on the stimulus event and the
    # behavioral predictor, B on the behavioral outcome and the baseline. Each
    # cell's value is its behavior's position in choice, feedback, RT.
    order = {'choice': 0, 'feedback': 1, 'rt': 2}
    response = pd.DataFrame([
        {'target_NM': 'VTA-DA', 'event': event, 'predictor': predictor,
         'delta_r2_above_null': order[behavior]}
        for event in ('stimOnTrigger_times', 'feedback_times')
        for predictor, behavior in [('log_response_time', 'rt'),
                                    ('reward', 'feedback'),
                                    ('choice_side', 'choice')]])
    baseline = pd.DataFrame([
        {'target_NM': 'VTA-DA', 'outcome': outcome, 'predictor': 'baseline',
         'delta_r2_above_null': order[behavior]}
        for outcome, behavior in [('log_response_time', 'rt'),
                                  ('accuracy', 'feedback'),
                                  ('choice', 'choice')]])
    a = fig1.effect_rows(response, 'VTA-DA', fig1.ENCODING_EFFECTS)
    b = fig1.effect_rows(baseline, 'VTA-DA', fig1.PREDICTION_EFFECTS)
    assert a['event'].eq('stimOnTrigger_times').all()
    assert a['delta_r2_above_null'].tolist() == [0, 1, 2]
    assert b['delta_r2_above_null'].tolist() == [0, 1, 2]


# =========================================================================
# state_rho_matrix
# =========================================================================

def test_state_rho_matrix_rows_by_property_columns_by_target():
    # Every (param, measure, quantity) per target, rho encoding its position
    # so a misplaced cell reads wrong; one extra row the figure does not show.
    targets = fig1.TARGETS
    rows = [(param, measure, quantity)
            for measure, quantity, param in fig1.STATE_ROWS]
    stats = pd.DataFrame(
        [{'target_NM': t, 'param': p, 'measure': m, 'quantity': q,
          'rho': 0.1 * i + 0.01 * j, 'q_value': 0.01 if (i, j) == (0, 1) else 0.5}
         for j, t in enumerate(targets) for i, (p, m, q) in enumerate(rows)]
        + [{'target_NM': 'VTA-DA', 'param': 'PC2', 'measure': 'baseline',
            'quantity': 'magnitude', 'rho': 9.0, 'q_value': 0.0}])
    rho, q = fig1.state_rho_matrix(stats)
    assert rho.shape == q.shape == (len(rows), len(targets))
    assert list(rho.columns) == targets
    assert rho.iloc[3, 2] == pytest.approx(0.32)
    assert (q < 0.05).to_numpy().sum() == 1 and q.iloc[0, 1] < 0.05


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
