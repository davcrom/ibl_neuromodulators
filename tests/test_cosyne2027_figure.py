"""Tests for scripts/cosyne2027_figure.py's own computation."""
import pandas as pd
import pytest

import scripts.cosyne2027_figure as fig1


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
# state_colors
# =========================================================================

def test_state_colors_follow_engagement_rank_within_mouse():
    ranks = pd.DataFrame({'mouse': ['M1'] * 3 + ['M2'] * 3,
                          'state': [1, 2, 3, 1, 2, 3],
                          'rank': [2, 1, 3, 3, 2, 1]})
    engaged, middle, disengaged = fig1.STATE_RANK_COLORS
    assert fig1.state_colors(ranks, 'M1') == {2: engaged, 1: middle,
                                              3: disengaged}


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
