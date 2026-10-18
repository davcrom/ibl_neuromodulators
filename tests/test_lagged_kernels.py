"""Tests for scripts/lagged_kernels.py."""
import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import pytest
from matplotlib import pyplot as plt
from matplotlib.colors import to_rgb

import scripts.lagged_kernels as lk
from iblnm.config import STATE_RANK_COLORS


# =========================================================================
# state_index
# =========================================================================

def test_state_index_names_by_descending_k():
    """Names follow k, not PC1; repeated rows collapse to one per state."""
    values = pd.DataFrame({
        'mouse': ['M1'] * 6,
        'state': [1, 2, 3, 1, 2, 3],
        'k': [0.5, 2.0, 1.0] * 2,
        'PC1': [-1.0, 0.5, 2.0] * 2,
        'other': range(6),
    })
    index = lk.state_index(values).set_index('name')
    assert len(index) == 3
    assert index['state'].to_dict() == {'engaged': 2, 'intermediate': 3,
                                        'disengaged': 1}
    assert index['PC1'].to_dict() == {'engaged': 0.5, 'intermediate': 2.0,
                                      'disengaged': -1.0}
    assert (index['subject'] == 'M1').all()


# =========================================================================
# assign_states
# =========================================================================

def test_assign_states_replaces_names_and_drops_missing():
    """Names become DDM state indices with PC1; a name the mouse lacks drops."""
    index = pd.DataFrame({
        'subject': ['M1', 'M1'],
        'name': ['engaged', 'intermediate'],
        'state': [2, 1],
        'PC1': [-0.5, 1.5],
    })
    kernels = pd.DataFrame({
        'subject': ['M1', 'M1', 'M1'],
        'state': ['engaged', 'intermediate', 'disengaged'],
        'value': [1.0, 2.0, 3.0],
    })
    out = lk.assign_states(kernels, index).sort_values('value')
    assert out['state'].tolist() == [2, 1]
    assert out['PC1'].tolist() == [-0.5, 1.5]


# =========================================================================
# read_kernels
# =========================================================================

def test_read_kernels_drops_zero_uncertainty_rows(tmp_path):
    """A 0 ± 0 row is an empty ridge regressor, not a measurement: dropped.
    A zero value with nonzero uncertainty is kept."""
    table = pd.DataFrame({
        'split': ['engaged,signed_contrast=-0.0', 'engaged,signed_contrast=0.0',
                  'engaged,signed_contrast=6.25'],
        'value': [0.0, 0.0, 0.4],
        'uncertainty': [0.0, 0.1, 0.2],
    })
    for window in lk.KERNEL_WINDOWS:
        table.to_csv(tmp_path / f'{window}.csv', index=False)
    for window, out in lk.read_kernels(tmp_path).items():
        assert out['split'].tolist() == ['engaged,signed_contrast=0.0',
                                         'engaged,signed_contrast=6.25']


# =========================================================================
# scope_kernels
# =========================================================================

def test_scope_kernels_drops_out_of_scope_and_adds_hemisphere():
    """Rows absent from recordings drop; kept rows gain hemisphere, '' kept."""
    kernels = pd.DataFrame({
        'eid': ['e1', 'e1', 'e2', 'e3'],
        'brain_region': ['VTA', 'NBM-r', 'DR', 'VTA'],
        'value': [1.0, 2.0, 3.0, 4.0],
    })
    recordings = pd.DataFrame({
        'eid': ['e1', 'e1', 'e2'],
        'brain_region': ['VTA', 'NBM-r', 'DR'],
        'hemisphere': ['l', 'r', ''],
        'target_NM': ['VTA-DA', 'NBM-ACh', 'DR-5HT'],
    })
    out = lk.scope_kernels(kernels, recordings).sort_values('value')
    assert out['value'].tolist() == [1.0, 2.0, 3.0]
    assert out['hemisphere'].tolist() == ['l', 'r', '']


# =========================================================================
# precision_mean
# =========================================================================

@pytest.mark.parametrize('variances, tau2, expected', [
    ([1, 1], 0.0, (2.0, 1 / np.sqrt(2))),
    ([1, 3], 0.0, (1.5, np.sqrt(0.75))),
    # weights 1/2 and 1/4
    ([1, 3], 1.0, ((1 / 2 + 3 / 4) / (3 / 4), np.sqrt(4 / 3))),
])
def test_precision_mean_hand_values(variances, tau2, expected):
    """Weights 1/(variance + tau2); uncertainty (sum of weights)^(-1/2)."""
    assert lk.precision_mean([1, 3], variances, tau2=tau2) == pytest.approx(expected)


# =========================================================================
# combine_contrasts
# =========================================================================

def _kernel_rows(**columns) -> pd.DataFrame:
    """Kernel rows of one session-state, fiber columns filled in."""
    n = len(columns['value'])
    base = {'eid': ['e1'] * n, 'brain_region': ['VTA'] * n,
            'subject': ['M1'] * n, 'target_NM': ['VTA-DA'] * n,
            'hemisphere': ['l'] * n, 'state': [2] * n, 'PC1': [0.5] * n}
    return pd.DataFrame({**base, **columns})


def test_combine_contrasts_fixed_effect_over_contrast_rows():
    """Two contrast rows collapse to their inverse-variance mean; split drops."""
    kernels = _kernel_rows(
        split=['engaged,signed_contrast=-0.0', 'engaged,signed_contrast=0.0'],
        value=[1.0, 3.0], uncertainty=[1.0, np.sqrt(3)])
    out = lk.combine_contrasts(kernels)
    assert len(out) == 1
    assert 'split' not in out
    row = out.iloc[0]
    assert (row['value'], row['uncertainty']) == pytest.approx((1.5, np.sqrt(0.75)))
    assert (row['eid'], row['state'], row['PC1'], row['hemisphere']) == ('e1', 2, 0.5, 'l')


# =========================================================================
# combine_sessions
# =========================================================================

FIBER_STATE_KEYS = lk.FIBER_STATE_KEYS


def test_combine_sessions_one_session_returns_itself():
    kernels = _kernel_rows(value=[1.7], uncertainty=[0.3])
    out = lk.combine_sessions(kernels, FIBER_STATE_KEYS)
    assert out[['value', 'uncertainty']].iloc[0].tolist() == pytest.approx([1.7, 0.3])


def test_combine_sessions_equal_values_reduce_to_inverse_variance_mean():
    """Equal values leave tau2 = 0, so the fixed-effect uncertainty holds."""
    kernels = _kernel_rows(eid=['e1', 'e2'], value=[2.0, 2.0],
                           uncertainty=[1.0, np.sqrt(3)])
    out = lk.combine_sessions(kernels, FIBER_STATE_KEYS)
    assert len(out) == 1
    assert out[['value', 'uncertainty']].iloc[0].tolist() == pytest.approx(
        [2.0, np.sqrt(0.75)])


def test_combine_sessions_heterogeneous_values_widen_uncertainty():
    """Values differing beyond their variances get tau2 > 0 added to each."""
    kernels = _kernel_rows(eid=['e1', 'e2'], value=[0.0, 10.0],
                           uncertainty=[1.0, 1.0])
    out = lk.combine_sessions(kernels, FIBER_STATE_KEYS).iloc[0]
    assert out['value'] == pytest.approx(5.0)
    assert out['uncertainty'] > 1 / np.sqrt(2)


def test_combine_sessions_keeps_contrast_label_groups():
    """A contrast_label key keeps '-0.0' and '0.0' as separate rows."""
    kernels = _kernel_rows(eid=['e1', 'e2', 'e1'], value=[1.0, 1.0, 5.0],
                           uncertainty=[1.0, 1.0, 1.0],
                           contrast_label=['-0.0', '-0.0', '0.0'])
    out = lk.combine_sessions(kernels, [*FIBER_STATE_KEYS, 'contrast_label'])
    assert out.set_index('contrast_label')['value'].to_dict() == {'-0.0': 1.0,
                                                                  '0.0': 5.0}


# =========================================================================
# signed_contrast
# =========================================================================

def test_signed_contrast_keeps_signed_zero_distinct():
    """The label is the str after 'signed_contrast='; '-0.0' and '0.0' differ."""
    split = pd.Series(['engaged,signed_contrast=-0.0',
                       'engaged,signed_contrast=0.0',
                       'intermediate,signed_contrast=-100.0'])
    assert lk.signed_contrast(split).tolist() == ['-0.0', '0.0', '-100.0']


# =========================================================================
# stimulus_features
# =========================================================================

def _stimulus_cells(labels: list[str], hemisphere: str = 'l',
                    level: float = 2.0, slope: float = 0.5,
                    side_effect: float = 0.3) -> pd.DataFrame:
    """Noiseless contrast cells: value = level + slope·contrast + side_effect·side.

    Contrast is centered log2 |contrast| (zero → 0); side +0.5 contra, −0.5
    ipsi, contra = right for a left or blank hemisphere.
    """
    magnitude = np.array([abs(float(label)) for label in labels])
    coded = np.where(magnitude > 0, np.log2(np.where(magnitude > 0, magnitude, 1)), 0.0)
    contrast = coded - coded.mean()
    left = np.array([label.startswith('-') for label in labels])
    contra = ~left if hemisphere in ('l', '') else left
    side = np.where(contra, 0.5, -0.5)
    return pd.DataFrame({
        'contrast_label': labels,
        'value': level + slope * contrast + side_effect * side,
        'uncertainty': np.linspace(0.1, 0.3, len(labels)),
        'hemisphere': hemisphere,
    })


def test_stimulus_features_recovers_noiseless_level_and_contrast():
    labels = ['-100.0', '-25.0', '-6.25', '-0.0', '0.0', '12.5', '25.0', '100.0']
    out = lk.stimulus_features(_stimulus_cells(labels))
    assert out['level'] == pytest.approx(2.0)
    assert out['contrast'] == pytest.approx(0.5)
    assert out['level_se'] == pytest.approx(0.0, abs=1e-8)
    assert out['contrast_se'] == pytest.approx(0.0, abs=1e-8)


def test_stimulus_features_two_cells_give_none():
    assert lk.stimulus_features(_stimulus_cells(['-25.0', '25.0'])) is None


def test_feedback_features_level_outcome_and_propagated_errors():
    """Level the midpoint, outcome the difference; one-outcome fiber-states drop."""
    fibers = {'subject': ['M1', 'M2'], 'target_NM': ['VTA-DA'] * 2,
              'hemisphere': ['l'] * 2, 'state': [1, 1], 'PC1': [0.5, -0.5]}
    rewarded = pd.DataFrame({**fibers, 'value': [3.0, 9.0], 'uncertainty': [0.3, 0.3]})
    unrewarded = pd.DataFrame({k: v[:1] for k, v in fibers.items()}
                              | {'value': [1.0], 'uncertainty': [0.4]})
    out = lk.feedback_features(rewarded, unrewarded)
    assert len(out) == 1
    row = out.iloc[0]
    assert (row['subject'], row['PC1']) == ('M1', 0.5)
    assert (row['level'], row['outcome']) == pytest.approx((2.0, 2.0))
    assert (row['level_se'], row['outcome_se']) == pytest.approx((0.25, 0.5))


def test_fiber_state_rows_stacks_window_features():
    """Each window's features per fiber-state; too few contrasts, no stimulus row."""
    def window(labels: list[str], subjects: list[str], values: list[float]) -> pd.DataFrame:
        return _kernel_rows(subject=subjects, split=labels, value=values,
                            uncertainty=[1.0] * len(values))

    def contrast_split(labels: list[str]) -> list[str]:
        return [f'engaged,signed_contrast={c}' for c in labels]

    stimulus_labels = ['-25.0', '0.0', '25.0', '-25.0', '25.0']
    stimulus_cells = _stimulus_cells(stimulus_labels[:3])
    kernels = {
        'baseline': window(contrast_split(['-0.0', '0.0']), ['M1', 'M1'], [1.0, 3.0]),
        'stimulus': window(contrast_split(stimulus_labels), ['M1'] * 3 + ['M2'] * 2,
                           [*stimulus_cells['value'], 1.0, 1.0]),
        'movement': window(['engaged'] * 2, ['M1', 'M2'], [4.0, 5.0]),
        'rewarded': window(['engaged,feedbackType=1.0'], ['M1'], [3.0]),
        'unrewarded': window(['engaged,feedbackType=-1.0'], ['M1'], [1.0]),
    }
    out = lk.fiber_state_rows(kernels)
    counts = out.groupby('window')['subject'].apply(sorted).to_dict()
    assert counts == {'baseline': ['M1'], 'stimulus': ['M1'],
                      'movement': ['M1', 'M2'], 'feedback': ['M1']}
    rows = out.set_index(['window', 'subject'])
    assert rows.loc[('baseline', 'M1'), ['level', 'level_se']].tolist() == pytest.approx(
        [2.0, 1 / np.sqrt(2)])
    assert rows.loc[('stimulus', 'M1'), 'contrast'] == pytest.approx(0.5)
    assert rows.loc[('movement', 'M2'), 'level'] == pytest.approx(5.0)
    assert rows.loc[('feedback', 'M1'), 'outcome'] == pytest.approx(2.0)
    assert np.isnan(rows.loc[('movement', 'M1'), 'contrast'])
    assert set(out.columns) >= {*lk.FIBER_STATE_KEYS, 'window', 'level_se',
                                'contrast_se', 'outcome', 'outcome_se'}


@pytest.mark.parametrize('hemisphere, expected', [
    ('l', [0.5, -0.5, -0.5, 0.5]),
    ('', [0.5, -0.5, -0.5, 0.5]),
    ('r', [-0.5, 0.5, 0.5, -0.5]),
])
def test_stimulus_design_codes_side_by_hemisphere(hemisphere, expected):
    """Right stimuli are contra to a left (or blank) fiber; '-0.0' is left."""
    cells = pd.DataFrame({'contrast_label': ['25.0', '-25.0', '-0.0', '0.0'],
                          'hemisphere': hemisphere})
    assert lk.stimulus_design(cells)['side'].tolist() == expected


# =========================================================================
# pc1_correlations
# =========================================================================

def _pc1_rows() -> pd.DataFrame:
    """Every window's (fiber, state) rows for two cohorts of three mice.

    ``level`` rises with PC1 within every fiber; ``contrast`` and ``outcome``
    follow a per-mouse order unrelated to PC1.
    """
    unrelated = [[0.0, 2.0, 1.0], [1.0, 0.0, 2.0], [2.0, 1.0, 0.0]]
    return pd.DataFrame([
        {'window': window, 'subject': f'{cohort}{m}', 'target_NM': cohort,
         'hemisphere': 'l', 'state': state, 'PC1': float(state) + m,
         'level': 2.0 * state + 10 * m,
         'contrast': unrelated[m][state], 'outcome': unrelated[m][state]}
        for window in lk.WINDOW_FEATURES for cohort in ['VTA-DA', 'LC-NE']
        for m in range(3) for state in range(3)])


def test_pc1_correlations_within_fiber_rho():
    """A feature monotone in PC1 within every fiber gives ρ = 1; one with no
    within-fiber relation gives |ρ| < 1."""
    pairs = lk.pc1_correlations(_pc1_rows(), n_permutations=20).set_index(
        ['window', 'target_NM', 'feature'])
    assert pairs.xs('level', level='feature')['rho'].tolist() == pytest.approx([1.0] * 8)
    assert (pairs.xs('contrast', level='feature')['rho'].abs() < 1).all()
    assert (pairs.xs('outcome', level='feature')['rho'].abs() < 1).all()


def test_pc1_correlations_one_row_per_window_feature():
    """One row per (window, cohort, window feature), param PC1, q present."""
    pairs = lk.pc1_correlations(_pc1_rows(), n_permutations=20)
    expected = {(window, target_nm, feature)
                for window, features in lk.WINDOW_FEATURES.items()
                for target_nm in ['VTA-DA', 'LC-NE'] for feature in features}
    keys = list(zip(pairs['window'], pairs['target_NM'], pairs['feature']))
    assert len(keys) == len(expected) and set(keys) == expected
    assert (pairs['param'] == 'PC1').all()
    assert pairs['q_value'].notna().all()


# =========================================================================
# write_tables
# =========================================================================

def test_write_tables_round_trips(tmp_path):
    """Both tables read back equal to what was written."""
    rows = _pc1_rows()
    pairs = lk.pc1_correlations(rows, n_permutations=20)
    lk.write_tables(rows, pairs, results_dir=tmp_path / 'out')
    pd.testing.assert_frame_equal(
        pd.read_parquet(tmp_path / 'out' / 'states.parquet'), rows)
    pd.testing.assert_frame_equal(
        pd.read_csv(tmp_path / 'out' / 'pc1_rho.csv'), pairs)


# =========================================================================
# plot_pc1_contrast, plot_figures, CLI
# =========================================================================

def test_plot_pc1_contrast_colors_states_by_pc1_rank():
    """Each cohort's axes holds its fiber's stimulus contrast line, sorted by
    PC1; the lowest-PC1 state's point takes the first rank color. Feedback
    rows carry a decoy contrast that must not be drawn."""
    pc1 = {1: 0.5, 2: -1.0, 3: 2.0}
    rows = pd.DataFrame([
        {'window': window, 'subject': f'M{c}', 'target_NM': target_nm,
         'hemisphere': 'l', 'state': state, 'PC1': pc1[state],
         'contrast': (10 * c + state) if window == 'stimulus' else 99.0}
        for c, target_nm in enumerate(lk.CONTRAST_PANEL_TARGETS)
        for window in ('stimulus', 'feedback') for state in pc1])

    fig = lk.plot_pc1_contrast(rows)

    for c, (ax, target_nm) in enumerate(zip(fig.axes, lk.CONTRAST_PANEL_TARGETS)):
        assert ax.get_title() == target_nm
        fiber_lines = [line for line in ax.lines if line.get_linestyle() == '-']
        assert [line.get_ydata().tolist() for line in fiber_lines] == [
            [10 * c + s for s in (2, 1, 3)]]
        colors = ax.collections[0].get_facecolors()
        assert tuple(colors[0][:3]) == pytest.approx(to_rgb(STATE_RANK_COLORS[0]))
    plt.close(fig)


def test_plot_figures_saves_both_panels(tmp_path):
    """Panels F and H drawn from the saved tables alone."""
    rows = _pc1_rows().replace({'target_NM': {'LC-NE': 'SNc-DA'}})
    lk.write_tables(rows, lk.pc1_correlations(rows, n_permutations=20),
                    results_dir=tmp_path / 'results')

    lk.plot_figures(results_dir=tmp_path / 'results',
                    figures_dir=tmp_path / 'figures')

    assert {path.name for path in (tmp_path / 'figures').iterdir()} == {
        'pc1_panel.svg', 'pc1_contrast.svg'}


def test_parse_args_plot_only():
    assert lk.parse_args(['--plot-only']).plot_only
    assert not lk.parse_args([]).plot_only
