"""Tests for iblnm.task functions."""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from iblnm.task import (
    psychometric_curve,
    get_block_lengths,
    validate_block_structure,
    reconstruct_probability_left,
    validate_block_match,
    count_sessions_to_stage,
    get_subjects_by_stage,
    compute_fraction_correct,
    compute_nogo_fraction,
    fit_psychometric,
    fit_chronometric,
    add_relative_contrast,
)


class TestAddRelativeContrast:
    """``add_relative_contrast`` lateralizes stimulus side and choice to the
    recording fiber (contra/ipsi)."""

    def test_choice_side_relative_to_fiber(self):
        # IBL convention: choice == -1 chose right, choice == +1 chose left.
        # 'r' fiber: contra = left, so choosing left is contra. 'l' fiber:
        # contra = right, so choosing right is contra.
        df = pd.DataFrame({
            'hemisphere': ['r', 'r', 'l', 'l'],
            'stim_side': ['left', 'right', 'left', 'right'],
            'signed_contrast': [-25.0, 25.0, -25.0, 25.0],
            'choice': [1, -1, -1, 1],
        })
        out = add_relative_contrast(df)
        assert out['choice_side'].tolist() == [
            'contra', 'ipsi', 'contra', 'ipsi']

    def test_block_side_relative_to_fiber(self):
        # probabilityLeft 0.2 makes right likely: contra for an 'l' fiber,
        # ipsi for an 'r' fiber. 0.5 is the unbiased block on either.
        df = pd.DataFrame({
            'hemisphere': ['l', 'l', 'l', 'r', 'r', 'r'],
            'stim_side': ['left'] * 6,
            'signed_contrast': [-25.0] * 6,
            'probabilityLeft': [0.2, 0.5, 0.8, 0.2, 0.5, 0.8],
        })
        out = add_relative_contrast(df)
        assert out['block_side'].tolist() == [
            'contra', 'unbiased', 'ipsi', 'ipsi', 'unbiased', 'contra']


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def mock_trials_training():
    """Mock trials for a training session (no bias blocks, only 0.5 probabilityLeft)."""
    n_trials = 200
    np.random.seed(42)

    # Generate contrasts: mix of easy and hard
    contrasts = np.random.choice([0, 0.0625, 0.125, 0.25, 0.5, 1.0], size=n_trials)
    sides = np.random.choice([-1, 1], size=n_trials)  # -1 = left, 1 = right

    contrast_left = np.where(sides == -1, contrasts, 0).astype(float)
    contrast_right = np.where(sides == 1, contrasts, 0).astype(float)

    # Generate choices: generally correct for high contrast, random for low
    choice = np.where(
        contrasts >= 0.5,
        sides,  # correct for easy trials
        np.random.choice([-1, 1], size=n_trials)  # random for hard
    )

    # Add some no-go trials (choice = 0)
    nogo_idx = np.random.choice(n_trials, size=10, replace=False)
    choice[nogo_idx] = 0

    # Feedback based on choice vs stimulus side
    feedback_type = np.where(choice == sides, 1, -1)
    feedback_type[choice == 0] = -1  # no-go is always incorrect

    return pd.DataFrame({
        'contrastLeft': contrast_left,
        'contrastRight': contrast_right,
        'choice': choice,
        'feedbackType': feedback_type,
        'probabilityLeft': np.full(n_trials, 0.5),
    })


@pytest.fixture
def mock_trials_biased():
    """Mock trials for a biased session (with 20/50/80 blocks)."""
    np.random.seed(42)

    # Create proper block structure: ~40 trials per block, 3 blocks
    block_20 = np.full(50, 0.2)
    block_50 = np.full(50, 0.5)
    block_80 = np.full(50, 0.8)
    probability_left = np.concatenate([block_50, block_20, block_80, block_50])
    n_trials = len(probability_left)

    # Generate contrasts
    contrasts = np.random.choice([0, 0.0625, 0.125, 0.25, 0.5, 1.0], size=n_trials)
    sides = np.random.choice([-1, 1], size=n_trials)

    contrast_left = np.where(sides == -1, contrasts, 0).astype(float)
    contrast_right = np.where(sides == 1, contrasts, 0).astype(float)

    # Generate choices with bias effect
    choice = np.where(
        contrasts >= 0.5,
        sides,
        np.random.choice([-1, 1], size=n_trials)
    )

    # Add some no-go trials
    nogo_idx = np.random.choice(n_trials, size=10, replace=False)
    choice[nogo_idx] = 0

    feedback_type = np.where(choice == sides, 1, -1)
    feedback_type[choice == 0] = -1

    return pd.DataFrame({
        'contrastLeft': contrast_left,
        'contrastRight': contrast_right,
        'choice': choice,
        'feedbackType': feedback_type,
        'probabilityLeft': probability_left,
    })


@pytest.fixture
def mock_trials_invalid_blocks():
    """Mock trials with rapidly flipping blocks (invalid)."""
    np.random.seed(42)
    n_trials = 100

    # Blocks that flip every 2-5 trials (invalid)
    probability_left = []
    current_prob = 0.5
    probs = [0.2, 0.5, 0.8]
    while len(probability_left) < n_trials:
        block_len = np.random.randint(2, 6)  # 2-5 trials per block (too short)
        probability_left.extend([current_prob] * block_len)
        current_prob = np.random.choice([p for p in probs if p != current_prob])
    probability_left = np.array(probability_left[:n_trials])

    contrasts = np.random.choice([0, 0.0625, 0.125, 0.25, 0.5, 1.0], size=n_trials)
    sides = np.random.choice([-1, 1], size=n_trials)

    contrast_left = np.where(sides == -1, contrasts, 0).astype(float)
    contrast_right = np.where(sides == 1, contrasts, 0).astype(float)
    choice = np.random.choice([-1, 1], size=n_trials)
    feedback_type = np.where(choice == sides, 1, -1)

    return pd.DataFrame({
        'contrastLeft': contrast_left,
        'contrastRight': contrast_right,
        'choice': choice,
        'feedbackType': feedback_type,
        'probabilityLeft': probability_left,
    })


@pytest.fixture
def mock_sessions():
    """Mock sessions dataframe for multiple subjects."""
    return pd.DataFrame({
        'subject': ['mouse1', 'mouse1', 'mouse1', 'mouse1', 'mouse1',
                   'mouse2', 'mouse2', 'mouse2',
                   'mouse3', 'mouse3', 'mouse3', 'mouse3', 'mouse3', 'mouse3'],
        'session_n': [1, 2, 3, 4, 5, 1, 2, 3, 1, 2, 3, 4, 5, 6],
        'session_type': ['training', 'training', 'training', 'biased', 'biased',
                        'training', 'training', 'training',
                        'training', 'training', 'biased', 'biased', 'ephys', 'ephys'],
        'target_NM': ['VTA-DA'] * 5 + ['DR-5HT'] * 3 + ['LC-NE'] * 6,
        'date': pd.date_range('2024-01-01', periods=14),
    })


# =============================================================================
# Block Validation Tests
# =============================================================================

class TestGetBlockLengths:
    def test_single_block(self):
        """Single value throughout returns one block."""
        prob_left = np.array([0.5, 0.5, 0.5, 0.5, 0.5])
        lengths = get_block_lengths(prob_left)
        assert len(lengths) == 1
        assert lengths[0] == 5

    def test_two_blocks(self):
        """Two different values returns two blocks."""
        prob_left = np.array([0.5, 0.5, 0.5, 0.2, 0.2])
        lengths = get_block_lengths(prob_left)
        assert len(lengths) == 2
        assert lengths[0] == 3
        assert lengths[1] == 2

    def test_multiple_blocks(self):
        """Multiple block transitions."""
        prob_left = np.array([0.5, 0.5, 0.2, 0.2, 0.2, 0.8, 0.8])
        lengths = get_block_lengths(prob_left)
        assert len(lengths) == 3
        assert list(lengths) == [2, 3, 2]

    def test_empty_array(self):
        """Empty array returns empty."""
        lengths = get_block_lengths(np.array([]))
        assert len(lengths) == 0


class TestValidateBlockStructure:
    def test_valid_blocks(self, mock_trials_biased):
        """Valid block structure should pass."""
        result = validate_block_structure(mock_trials_biased)
        assert result['valid'] is True
        assert result['flagged'] is False
        assert result['min_block_length'] >= 10

    def test_invalid_flipping_blocks(self, mock_trials_invalid_blocks):
        """Rapidly flipping blocks should be flagged."""
        result = validate_block_structure(mock_trials_invalid_blocks)
        assert result['flagged'] is True
        assert result['min_block_length'] < 10

    def test_training_session_valid(self, mock_trials_training):
        """Training sessions (single block) should always be valid."""
        result = validate_block_structure(mock_trials_training)
        assert result['valid'] is True
        assert result['n_blocks'] == 1

    def test_short_last_block_not_flagged(self):
        """A short final block (session ended mid-block) should not flag."""
        prob_left = np.concatenate([
            np.full(50, 0.5), np.full(30, 0.8), np.full(40, 0.2), np.full(3, 0.8)
        ])
        trials = pd.DataFrame({'probabilityLeft': prob_left})
        result = validate_block_structure(trials)
        assert result['flagged'] is False


class TestReconstructProbabilityLeft:
    def test_basic_reconstruction(self):
        """Reconstruct probabilityLeft from known block structure."""
        # 3 blocks: 50 trials at 0.5, 30 at 0.8, 20 at 0.2
        len_blocks = [50, 30, 20]
        rng = np.random.default_rng(42)
        # Build positions: left=-35 with probability matching each block
        positions = np.empty(100)
        positions[:50] = rng.choice([-35, 35], size=50, p=[0.5, 0.5])
        positions[50:80] = rng.choice([-35, 35], size=30, p=[0.8, 0.2])
        positions[80:] = rng.choice([-35, 35], size=20, p=[0.2, 0.8])

        result = reconstruct_probability_left(100, len_blocks, positions, [0.2, 0.8])
        expected = np.concatenate([np.full(50, 0.5), np.full(30, 0.8), np.full(20, 0.2)])
        np.testing.assert_array_equal(result, expected)

    def test_truncation(self):
        """Output is truncated to n_trials when session ends early."""
        len_blocks = [50, 30, 20]
        rng = np.random.default_rng(42)
        positions = np.empty(100)
        positions[:50] = rng.choice([-35, 35], size=50, p=[0.5, 0.5])
        positions[50:80] = rng.choice([-35, 35], size=30, p=[0.8, 0.2])
        positions[80:] = rng.choice([-35, 35], size=20, p=[0.2, 0.8])

        result = reconstruct_probability_left(65, len_blocks, positions, [0.2, 0.8])
        assert len(result) == 65
        # First 50 should be 0.5, next 15 should be 0.8
        np.testing.assert_array_equal(result[:50], 0.5)
        np.testing.assert_array_equal(result[50:65], 0.8)


class TestValidateBlockMatch:
    @pytest.fixture
    def block_setup(self):
        """Synthetic block structure: 50 trials 0.5, 30 trials 0.8, 20 trials 0.2."""
        len_blocks = [50, 30, 20]
        rng = np.random.default_rng(42)
        positions = np.empty(100)
        positions[:50] = rng.choice([-35, 35], size=50, p=[0.5, 0.5])
        positions[50:80] = rng.choice([-35, 35], size=30, p=[0.8, 0.2])
        positions[80:] = rng.choice([-35, 35], size=20, p=[0.2, 0.8])
        return len_blocks, positions

    def test_matching_trials(self, block_setup):
        """Returns True when probabilityLeft matches JSON block structure."""
        len_blocks, positions = block_setup
        prob_left = np.concatenate([np.full(50, 0.5), np.full(30, 0.8), np.full(20, 0.2)])
        trials = pd.DataFrame({'probabilityLeft': prob_left})
        assert validate_block_match(trials, len_blocks, positions, [0.2, 0.8]) is True

    def test_corrupted_trials(self, block_setup):
        """Returns False when probabilityLeft is corrupted."""
        len_blocks, positions = block_setup
        # Simulate the bug: first block OK, then trial-by-trial flipping
        prob_left = np.concatenate([np.full(50, 0.5), np.tile([0.8, 0.2], 25)])
        trials = pd.DataFrame({'probabilityLeft': prob_left})
        assert validate_block_match(trials, len_blocks, positions, [0.2, 0.8]) is False


# =============================================================================
# Session Stage Tests
# =============================================================================

class TestCountSessionsToStage:
    def test_sessions_to_biased(self, mock_sessions):
        """Test counting training sessions before first biased."""
        result = count_sessions_to_stage(mock_sessions)

        # mouse1: 3 training sessions before biased
        mouse1 = result[result['subject'] == 'mouse1'].iloc[0]
        assert mouse1['sessions_to_biased'] == 3
        assert mouse1['n_training'] == 3
        assert mouse1['n_biased'] == 2

        # mouse2: never reached biased
        mouse2 = result[result['subject'] == 'mouse2'].iloc[0]
        assert pd.isna(mouse2['sessions_to_biased'])
        assert mouse2['n_training'] == 3
        assert mouse2['n_biased'] == 0

    def test_sessions_to_ephys(self, mock_sessions):
        """Test counting biased sessions before first ephys."""
        result = count_sessions_to_stage(mock_sessions)

        # mouse3: 2 biased sessions before ephys
        mouse3 = result[result['subject'] == 'mouse3'].iloc[0]
        assert mouse3['biased_sessions_to_ephys'] == 2
        assert mouse3['n_ephys'] == 2

        # mouse1: never reached ephys
        mouse1 = result[result['subject'] == 'mouse1'].iloc[0]
        assert pd.isna(mouse1['biased_sessions_to_ephys'])


class TestGetSubjectsByStage:
    def test_subjects_by_stage(self, mock_sessions):
        """Test getting subjects that reached each stage."""
        result = get_subjects_by_stage(mock_sessions)

        assert 'training' in result
        assert 'biased' in result
        assert 'ephys' in result

        # All mice have training
        assert set(result['training']) == {'mouse1', 'mouse2', 'mouse3'}

        # Only mouse1 and mouse3 reached biased
        assert set(result['biased']) == {'mouse1', 'mouse3'}

        # Only mouse3 reached ephys
        assert set(result['ephys']) == {'mouse3'}


# =============================================================================
# Performance Metrics Tests
# =============================================================================

class TestFractionCorrect:
    def test_counts_nogo_as_incorrect(self):
        """Every trial given is scored; a no-go has negative feedback."""
        trials = pd.DataFrame({'choice': [1, -1, 0, 1],
                               'feedbackType': [1.0, 1.0, -1.0, -1.0]})
        assert compute_fraction_correct(trials) == 0.5


class TestNogoFraction:
    def test_returns_float(self, mock_trials_training):
        """Should return float."""
        result = compute_nogo_fraction(mock_trials_training)
        assert isinstance(result, float)
        assert 0 <= result <= 1

    def test_matches_manual(self, mock_trials_training):
        """Should match manual calculation."""
        result = compute_nogo_fraction(mock_trials_training)
        expected = (mock_trials_training['choice'] == 0).mean()
        assert np.isclose(result, expected)


# =============================================================================
# Psychometric Tests
# =============================================================================

PSYCH_CONTRASTS = np.array([-100, -25, -12.5, -6.25, 0, 6.25, 12.5, 25, 100])
LAPSE_PRIOR = (1, 10)


def simulated_psychometric_trials(params, n_trials=2000, seed=0):
    """Trials drawn from the probit model; right is ``choice == -1``."""
    rng = np.random.default_rng(seed)
    contrast = rng.choice(PSYCH_CONTRASTS, size=n_trials)
    right = rng.random(n_trials) < psychometric_curve(params, contrast)
    return pd.DataFrame({'signed_contrast': contrast,
                         'choice': np.where(right, -1, 1)})


class TestFitPsychometric:
    def test_recovers_simulated_parameters(self):
        truth = {'alpha': 0.3, 'beta': 0.08,
                 'gamma_left': 0.05, 'gamma_right': 0.1}
        trials = simulated_psychometric_trials(truth)

        fit = fit_psychometric(trials, LAPSE_PRIOR)

        assert fit['alpha'] == pytest.approx(truth['alpha'], abs=0.15)
        assert fit['beta'] == pytest.approx(truth['beta'], abs=0.03)
        assert fit['gamma_left'] == pytest.approx(truth['gamma_left'], abs=0.04)
        assert fit['gamma_right'] == pytest.approx(truth['gamma_right'],
                                                   abs=0.04)
        assert fit['n_trials'] == 2000

    def test_flat_session_fits_zero_slope(self):
        # Exactly 7 of every 10 trials at each contrast choose right.
        contrast = np.repeat(PSYCH_CONTRASTS, 100)
        choice = np.tile(np.repeat([-1, 1], [70, 30]), len(PSYCH_CONTRASTS))
        trials = pd.DataFrame({'signed_contrast': contrast, 'choice': choice})

        fit = fit_psychometric(trials, LAPSE_PRIOR)

        assert fit['beta'] == pytest.approx(0, abs=1e-6)
        assert fit['b'] == pytest.approx(0.2, abs=0.01)
        assert np.isnan(fit['mu'])
        assert np.isnan(fit['threshold'])
        assert fit['lapse_left'] == pytest.approx(0.7, abs=0.01)
        assert fit['lapse_right'] == pytest.approx(0.3, abs=0.01)
        assert fit['log_likelihood_ratio'] == pytest.approx(0, abs=1e-6)

    def test_rerun_gives_identical_fit(self):
        trials = simulated_psychometric_trials(
            {'alpha': -0.2, 'beta': 0.05, 'gamma_left': 0.1,
             'gamma_right': 0.02}, n_trials=500, seed=1)

        assert (fit_psychometric(trials, LAPSE_PRIOR)
                == fit_psychometric(trials, LAPSE_PRIOR))

    def test_nogo_trials_raise(self):
        trials = pd.DataFrame({'signed_contrast': [-25.0, 0.0, 25.0],
                               'choice': [1, 0, -1]})

        with pytest.raises(ValueError):
            fit_psychometric(trials, LAPSE_PRIOR)

    def test_no_trials_raise(self):
        trials = pd.DataFrame({'signed_contrast': [], 'choice': []})

        with pytest.raises(ValueError):
            fit_psychometric(trials, LAPSE_PRIOR)


class TestPsychometricCurve:
    def test_zero_contrast_is_lapse_scaled_probit_of_alpha(self):
        params = {'alpha': 0.4, 'beta': 0.05,
                  'gamma_left': 0.1, 'gamma_right': 0.2}

        p = psychometric_curve(params, np.array([0.0]))

        assert p[0] == pytest.approx(0.1 + 0.7 * norm.cdf(0.4))

    def test_slope_scales_contrast(self):
        params = {'alpha': 0.0, 'beta': 0.02,
                  'gamma_left': 0.0, 'gamma_right': 0.0}

        p = psychometric_curve(params, np.array([-50.0, 50.0]))

        np.testing.assert_allclose(p, norm.cdf([-1.0, 1.0]))


class TestFitChronometric:
    def test_recovers_known_slope(self):
        """Median RT decreasing linearly with |contrast| recovers the slope."""
        levels = np.array([0.0, 6.25, 12.5, 25.0, 100.0])
        true_slope, true_intercept = -0.002, 0.5
        # Three trials per level, symmetric jitter so the median equals the line.
        trials = pd.DataFrame({
            'contrast': np.repeat(levels, 3),
            'rt': np.concatenate([
                true_intercept + true_slope * c + np.array([-0.01, 0.0, 0.01])
                for c in levels
            ]),
        })

        result = fit_chronometric(trials)

        assert result['n_levels'] == 5
        assert result['n_trials'] == 15
        assert result['slope'] == pytest.approx(true_slope, abs=1e-6)
        assert result['intercept'] == pytest.approx(true_intercept, abs=1e-6)

    def test_single_level_returns_nan_slope(self):
        """A single contrast level cannot define a slope."""
        trials = pd.DataFrame({
            'contrast': [12.5, 12.5, 12.5],
            'rt': [0.4, 0.5, 0.6],
        })

        result = fit_chronometric(trials)

        assert result['n_levels'] == 1
        assert np.isnan(result['slope'])
        assert np.isnan(result['intercept'])

    def test_fits_on_signed_contrast_without_folding_sides(self):
        """The contrast column is fit as given: negative levels keep their sign.

        On the left side (negative signed contrast) RT falls toward the edges, so
        the median-RT-vs-signed-contrast slope is positive — recovered only
        because the fit no longer takes the absolute value.
        """
        levels = np.array([-100.0, -25.0, -12.5, -6.25])
        true_slope, true_intercept = 0.003, 0.5
        trials = pd.DataFrame({
            'signed_contrast': np.repeat(levels, 3),
            'rt': np.concatenate([
                true_intercept + true_slope * c + np.array([-0.01, 0.0, 0.01])
                for c in levels
            ]),
        })

        result = fit_chronometric(trials, contrast_col='signed_contrast')

        assert result['n_levels'] == 4
        assert result['slope'] == pytest.approx(true_slope, abs=1e-6)


# =============================================================================
# Trial Contrast Computation
# =============================================================================

class TestComputeTrialContrasts:
    """Tests for compute_trial_contrasts: stim_side, contrast, signed_contrast."""

    def _make_trials(self, left, right):
        return pd.DataFrame({'contrastLeft': left, 'contrastRight': right})

    def test_right_stimulus(self):
        """Right stimulus: contrastLeft=NaN, contrastRight=0.25."""
        from iblnm.task import compute_trial_contrasts
        trials = self._make_trials([np.nan], [0.25])
        result = compute_trial_contrasts(trials)
        assert result['stim_side'].iloc[0] == 'right'
        assert result['contrast'].iloc[0] == 25.0
        assert result['signed_contrast'].iloc[0] == 25.0

    def test_left_stimulus(self):
        """Left stimulus: contrastLeft=0.5, contrastRight=NaN."""
        from iblnm.task import compute_trial_contrasts
        trials = self._make_trials([0.5], [np.nan])
        result = compute_trial_contrasts(trials)
        assert result['stim_side'].iloc[0] == 'left'
        assert result['contrast'].iloc[0] == 50.0
        assert result['signed_contrast'].iloc[0] == -50.0

    def test_zero_contrast_left(self):
        """Zero contrast on left: contrastLeft=0, contrastRight=NaN."""
        from iblnm.task import compute_trial_contrasts
        trials = self._make_trials([0.0], [np.nan])
        result = compute_trial_contrasts(trials)
        assert result['stim_side'].iloc[0] == 'left'
        assert result['contrast'].iloc[0] == 0.0
        assert result['signed_contrast'].iloc[0] == 0.0  # -1 * 0.0 = 0.0

    def test_zero_contrast_right(self):
        """Zero contrast on right: contrastLeft=NaN, contrastRight=0."""
        from iblnm.task import compute_trial_contrasts
        trials = self._make_trials([np.nan], [0.0])
        result = compute_trial_contrasts(trials)
        assert result['stim_side'].iloc[0] == 'right'
        assert result['contrast'].iloc[0] == 0.0
        assert result['signed_contrast'].iloc[0] == 0.0

    def test_mixed_trials(self):
        """Multiple trials with different sides and contrasts."""
        from iblnm.task import compute_trial_contrasts
        trials = self._make_trials(
            [np.nan, 0.25, 0.0,    np.nan],
            [1.0,    np.nan, np.nan, 0.0],
        )
        result = compute_trial_contrasts(trials)
        np.testing.assert_array_equal(
            result['stim_side'].values, ['right', 'left', 'left', 'right']
        )
        np.testing.assert_allclose(
            result['contrast'].values, [100.0, 25.0, 0.0, 0.0]
        )
        np.testing.assert_allclose(
            result['signed_contrast'].values, [100.0, -25.0, 0.0, 0.0]
        )

    def test_returns_dataframe_with_correct_columns(self):
        from iblnm.task import compute_trial_contrasts
        trials = self._make_trials([np.nan, 0.5], [0.25, np.nan])
        result = compute_trial_contrasts(trials)
        assert isinstance(result, pd.DataFrame)
        assert set(result.columns) == {'stim_side', 'contrast', 'signed_contrast'}

    def test_preserves_index(self):
        from iblnm.task import compute_trial_contrasts
        trials = self._make_trials([np.nan, 0.5], [0.25, np.nan])
        trials.index = [10, 20]
        result = compute_trial_contrasts(trials)
        assert list(result.index) == [10, 20]


