"""Tests for scripts/response_contributions.py, the cross-population
drop-one grids."""
from scripts.response_contributions import behavior_column_spec


def test_behavior_column_names_outcome_measure_and_activity_labels():
    """A behavior column is titled by its outcome and the effect measure its
    model family reports, and holds one label per model, in model order."""
    assert behavior_column_spec('accuracy') == (
        'P(correct)\n(deviance explained)',
        ['baseline', 'adaptive_slope', 'fixed_slope'])
    assert behavior_column_spec('log_response_time')[0] == (
        'log response time\n(ΔR²)')
