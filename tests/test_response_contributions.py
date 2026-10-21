"""Tests for scripts/response_contributions.py, the cross-population
drop-one grid."""
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from iblnm.config import RESPONSE_DROPPED_TERMS
from scripts.response_contributions import WINDOWS, plot_grid

_EVENTS = {'stimulus': 'stimOnTrigger_times', 'feedback': 'feedback_times'}
# DR-5HT sorts after VTA-DA in TARGETNM2POSITION; listed first here so a grid
# that keeps input order puts the rows the wrong way round.
_TARGETS = {'DR-5HT': 1.0, 'VTA-DA': 0.0}


def _frames(window):
    """Per-recording rows and per-target rows for each target × the window's
    labels. A cell's pooled value is its target's offset + its window index
    + 0.1 × its label index, so every diamond names the cell it came from."""
    terms = list(RESPONSE_DROPPED_TERMS[window])
    cells = [{'target_NM': target, 'event': _EVENTS[window], 'predictor': term,
              'value': offset + WINDOWS.index(window) + 0.1 * i}
             for target, offset in _TARGETS.items()
             for i, term in enumerate(terms)]
    results = pd.DataFrame([
        {**cell, 'subject': subject, 'delta_r2_above_null': cell['value'] + d}
        for cell in cells for subject, d in (('m1', -0.01), ('m2', 0.01))])
    tables = pd.DataFrame([
        {**cell, 'p_value': 0.001, 'q_value': 0.001,
         'delta_r2_above_null': cell['value'],
         'delta_r2_above_null_low': cell['value'] - 0.01,
         'delta_r2_above_null_high': cell['value'] + 0.01}
        for cell in cells])
    return results, tables


def _grid(violins=True):
    frames = {window: _frames(window) for window in WINDOWS}
    return plot_grid({w: f[0] for w, f in frames.items()},
                     {w: f[1] for w, f in frames.items()}, violins=violins)


def _pooled(ax):
    """The panel's pooled values, left to right."""
    marks = [np.asarray(c.get_offsets())[0] for c in ax.collections
             if c.get_gid() == 'pooled']
    return [y for _, y in sorted(marks, key=lambda xy: xy[0])]


def test_each_panel_draws_its_target_and_window_labels():
    """Row r, column c holds the r-th target in TARGETNM2POSITION order at
    the c-th window: one diamond per label of that window, at that cell's
    pooled value, the labels as its x ticks."""
    fig = _grid()
    axes = np.array(fig.axes).reshape(len(_TARGETS), len(WINDOWS))
    for row, target in zip(axes, ['VTA-DA', 'DR-5HT']):
        for ax, window in zip(row, WINDOWS):
            terms = list(RESPONSE_DROPPED_TERMS[window])
            expected = [_TARGETS[target] + WINDOWS.index(window) + 0.1 * i
                        for i in range(len(terms))]
            assert np.allclose(_pooled(ax), expected)
            assert [t.get_text() for t in ax.get_xticklabels()] == terms
    plt.close(fig)


def test_grid_without_violins_keeps_the_pooled_values():
    """The violin-free grid draws no violin and the same diamonds."""
    from matplotlib.collections import PolyCollection
    with_violins, without = _grid(), _grid(violins=False)
    for a, b in zip(with_violins.axes, without.axes):
        assert np.allclose(_pooled(a), _pooled(b))
        assert not any(isinstance(c, PolyCollection) for c in b.collections)
    plt.close(with_violins)
    plt.close(without)


def test_each_panel_scales_to_its_own_window_with_room_for_the_pvalues():
    """Each panel takes its own y-limits, so a window's labels are not
    flattened by the other window's, and its top clears its own tallest
    recording — the window's last label, offset + window index + 0.1 × last
    label index + 0.01 — by headroom for the p-value. Stimulus values stay
    below offset + 1, where every feedback value starts."""
    fig = _grid()
    axes = np.array(fig.axes).reshape(len(_TARGETS), len(WINDOWS))
    for row, target in zip(axes, ['VTA-DA', 'DR-5HT']):
        for ax, window in zip(row, WINDOWS):
            low, high = ax.get_ylim()
            tallest = (_TARGETS[target] + WINDOWS.index(window)
                       + 0.1 * (len(RESPONSE_DROPPED_TERMS[window]) - 1) + 0.01)
            assert high > tallest + 0.1 * (tallest - low)
        assert row[0].get_ylim()[1] < _TARGETS[target] + 1
    plt.close(fig)
