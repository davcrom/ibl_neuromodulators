"""Tests for scripts/task_performance.py panel builders."""
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt

from iblnm.config import AXES_SIZES
from iblnm.data import PhotometrySessionGroup
from scripts.task_performance import (
    comparison_panels, performance_panels, population_panels,
)

TARGETS = ['VTA-DA', 'LC-NE']


# =========================================================================
# Fixtures
# =========================================================================

@pytest.fixture
def group():
    """Six sessions, three per target-NM, with 50-50 performance scores."""
    rows = [{
        'eid': f'eid-{i}',
        'subject': f'subj-{i % 3}',
        'brain_region': [TARGETS[i // 3].split('-')[0]],
        'hemisphere': ['l'],
        'target_NM': [TARGETS[i // 3]],
        'NM': TARGETS[i // 3].split('-')[1],
        'session_type': 'biased',
        'start_time': '2024-01-01T10:00:00',
        'day_n': i,
        'number': 1,
        'task_protocol': 'biased_protocol',
    } for i in range(6)]
    group = PhotometrySessionGroup(pd.DataFrame(rows), one=MagicMock())
    group.filter_sessions(
        session_types=False, qc_blockers=set(), targetnms=False,
        min_performance=False, required_contrasts=False, photometry_qc=False,
    )
    rng = np.random.default_rng(0)
    group.performance = pd.DataFrame({
        'eid': [f'eid-{i}' for i in range(6)],
        'fraction_correct': rng.uniform(0.6, 0.9, 6),
        'psych_50_bias': rng.uniform(-10, 10, 6),
        'psych_50_threshold': rng.uniform(10, 50, 6),
        'psych_50_lapse_left': rng.uniform(0, 0.15, 6),
        'psych_50_lapse_right': rng.uniform(0, 0.15, 6),
    })
    return group


@pytest.fixture
def magnitudes():
    """Twenty trials per session, matching the group's six eids."""
    rng = np.random.default_rng(7)
    return pd.DataFrame([{
        'eid': f'eid-{i}',
        'subject': f'subj-{i % 3}',
        'target_NM': TARGETS[i // 3],
        'trial': t,
        'event': 'stimOnTrigger_times',
        'contrast': rng.choice([6.25, 25.0, 100.0]),
        'choice': rng.choice([-1, 1]),
        'probabilityLeft': rng.choice([0.2, 0.5, 0.8]),
        'response_time': rng.uniform(0.1, 2.0),
    } for i in range(6) for t in range(20)])


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close('all')


def _axes_size_cm(ax) -> np.ndarray:
    return ax.get_position().size * ax.figure.get_size_inches() * 2.54


# =========================================================================
# performance_panels
# =========================================================================

class TestPerformancePanels:

    def test_one_psychometric_and_rt_panel_per_target(self, group, magnitudes):
        panels = performance_panels(group, magnitudes)
        assert set(panels) == {f'{kind}_{t}' for t in TARGETS
                               for kind in ('psychometric', 'rt_by_contrast')}
        assert all(len(fig.axes) == 1 for fig in panels.values())

    def test_psychometric_panel_is_its_targets(self, group, magnitudes):
        panels = performance_panels(group, magnitudes)
        for t in TARGETS:
            assert panels[f'psychometric_{t}'].axes[0].get_title() == t

    def test_axes_sized_medium(self, group, magnitudes):
        panels = performance_panels(group, magnitudes)
        for fig in panels.values():
            np.testing.assert_allclose(
                _axes_size_cm(fig.axes[0]), AXES_SIZES['medium'], rtol=0.01)


# =========================================================================
# population_panels
# =========================================================================

class TestPopulationPanels:

    def test_one_overlaid_psychometric_and_rt_panel(self, group, magnitudes):
        panels = population_panels(group, magnitudes)
        assert set(panels) == {'psychometric', 'rt_by_contrast'}
        curves = [line for line in panels['psychometric'].axes[0].lines
                  if len(line.get_xdata()) > 2]
        assert len(curves) == len(TARGETS)

    def test_axes_sized_medium(self, group, magnitudes):
        panels = population_panels(group, magnitudes)
        for fig in panels.values():
            (ax,) = fig.axes
            np.testing.assert_allclose(
                _axes_size_cm(ax), AXES_SIZES['medium'], rtol=0.01)


# =========================================================================
# comparison_panels
# =========================================================================

class TestComparisonPanels:

    PARAMS = ['fraction_correct', 'psych_50_bias', 'psych_50_threshold']
    LABELS = ['fraction correct', 'bias', 'threshold']

    def test_one_titled_panel_per_param(self, group):
        panels = comparison_panels(group, self.PARAMS, self.LABELS)
        assert set(panels) == {f'{p}_comparison' for p in self.PARAMS}
        for param, label in zip(self.PARAMS, self.LABELS):
            (ax,) = panels[f'{param}_comparison'].axes
            assert ax.get_title() == label

    def test_axes_sized_medium(self, group):
        panels = comparison_panels(group, self.PARAMS, self.LABELS)
        for fig in panels.values():
            np.testing.assert_allclose(
                _axes_size_cm(fig.axes[0]), AXES_SIZES['medium'], rtol=0.01)
