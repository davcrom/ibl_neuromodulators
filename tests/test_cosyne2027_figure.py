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
# coefficient_signs
# =========================================================================

def test_coefficient_signs_from_joint_model_median():
    # VTA-DA baseline: joint medians 0.2 (+); stimulus_slope: -0.1 (-). The
    # baseline-model rows point the other way and must be ignored.
    fits = pd.DataFrame(
        [{'target_NM': 'VTA-DA', 'outcome': 'log_reaction_time',
          'model': 'joint', 'predictor': 'baseline', 'coef': c}
         for c in (0.1, 0.2, 0.3)]
        + [{'target_NM': 'VTA-DA', 'outcome': 'log_reaction_time',
            'model': 'joint', 'predictor': 'stimulus_slope', 'coef': c}
           for c in (-0.1, -0.2, 0.05)]
        + [{'target_NM': 'VTA-DA', 'outcome': 'log_reaction_time',
            'model': 'baseline', 'predictor': 'baseline', 'coef': -5.0}])
    signs = fig1.coefficient_signs(fits).set_index('predictor')['sign']
    assert signs.to_dict() == {'baseline': '+', 'stimulus_slope': '−'}


# =========================================================================
# state_rho_matrix
# =========================================================================

def test_state_rho_matrix_rows_by_property_columns_by_target():
    # Every (param, measure, quantity) per target, rho encoding its position
    # so a misplaced cell reads wrong; one extra row the figure does not show.
    targets = fig1.TARGETS
    rows = [(param, measure, quantity)
            for measure, quantity, param, _ in fig1.STATE_ROWS]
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
                               blank=(3, 2))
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
    # The source's own panel letter is covered by a white box at the view's
    # top left, in the source's units.
    blank = nested.findall('svg:rect', _SVG_NS)[-1]
    assert [blank.get(k) for k in ('x', 'y', 'width', 'height', 'fill')] == [
        '5', '0', '3', '2', 'white']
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
