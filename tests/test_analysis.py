"""Tests for iblnm.analysis module."""
from functools import partial

import numpy as np
import pandas as pd
import patsy
import pytest
from scipy.stats import sem as scipy_sem
from scipy.stats import t as student_t

from iblnm.analysis import (
    add_fdr_qvalues,
    align_traces_at_transitions,
    compute_response_slope,
    principal_component_scores,
    fit_lagged_kernels,
    repeated_measures_spearman,
    transition_delta_stats,
    get_responses,
    normalize_responses,
    normalized_outcome_difference,
    resample_signal,
    state_dwell_times,
    switch_indexers,
    transition_traces,
    within_group_permutation,
    group_label_permutation,
    permutation_null,
)
from iblnm.util import contrast_transform


class TestContrastTransform:
    def test_zero_contrast(self):
        from iblnm.util import contrast_transform
        assert contrast_transform(0) == 0.0

    def test_known_values(self):
        from iblnm.util import contrast_transform
        c = np.array([0.0, 6.25, 12.5, 25, 100])
        result = contrast_transform(c)
        expected = np.log(c + 1)
        np.testing.assert_allclose(result, expected)

    def test_roundtrip(self):
        from iblnm.util import contrast_transform, contrast_inverse
        c = np.array([0.0, 6.25, 12.5, 25, 50, 100])
        np.testing.assert_allclose(contrast_inverse(contrast_transform(c)), c)

    def test_monotonic(self):
        from iblnm.util import contrast_transform
        c = np.array([0.0, 6.25, 12.5, 25, 50, 100])
        result = contrast_transform(c)
        assert np.all(np.diff(result) > 0)


class TestGetContrastCoding:
    """Tests for get_contrast_coding() which returns (transform, inverse) pairs."""

    def test_log_transform_matches_legacy(self):
        from iblnm.util import get_contrast_coding, contrast_transform
        transform, _ = get_contrast_coding('log')
        c = np.array([0.0, 6.25, 12.5, 25, 100])
        np.testing.assert_allclose(transform(c), contrast_transform(c))

    def test_log_roundtrip(self):
        from iblnm.util import get_contrast_coding
        transform, inverse = get_contrast_coding('log')
        c = np.array([0.0, 6.25, 12.5, 25, 50, 100])
        np.testing.assert_allclose(inverse(transform(c)), c)

    def test_linear_identity(self):
        from iblnm.util import get_contrast_coding
        transform, inverse = get_contrast_coding('linear')
        c = np.array([0.0, 6.25, 12.5, 25, 100])
        np.testing.assert_allclose(transform(c), c)
        np.testing.assert_allclose(inverse(c), c)

    def test_rank_maps_to_ordinal(self):
        from iblnm.util import get_contrast_coding
        transform, _ = get_contrast_coding('rank')
        c = np.array([0.0, 6.25, 12.5, 25, 100])
        np.testing.assert_allclose(transform(c), [0, 1, 2, 3, 4])

    def test_rank_roundtrip(self):
        from iblnm.util import get_contrast_coding
        transform, inverse = get_contrast_coding('rank')
        c = np.array([0.0, 6.25, 12.5, 25, 100])
        np.testing.assert_allclose(inverse(transform(c)), c)

    def test_rank_scalar_after_array(self):
        """After seeing the full contrast set, scalar lookup returns correct rank."""
        from iblnm.util import get_contrast_coding
        transform, _ = get_contrast_coding('rank')
        # First call with full array to populate the rank map
        transform(np.array([0.0, 6.25, 12.5, 25, 100]))
        assert transform(12.5) == 2.0

    def test_log2_known_values(self):
        from iblnm.util import get_contrast_coding
        transform, _ = get_contrast_coding('log2')
        c = np.array([0.0, 6.25, 12.5, 25, 100])
        np.testing.assert_allclose(
            transform(c), [0, 2.644, 3.644, 4.644, 6.644], atol=1e-3)

    def test_log2_roundtrip(self):
        from iblnm.util import get_contrast_coding
        transform, inverse = get_contrast_coding('log2')
        c = np.array([0.0, 6.25, 12.5, 25, 100])
        np.testing.assert_allclose(inverse(transform(c)), c)

    def test_log2_rejects_fractional_contrast(self):
        import pytest
        from iblnm.util import get_contrast_coding
        transform, _ = get_contrast_coding('log2')
        with pytest.raises(ValueError):
            transform(np.array([0.0, 0.0625, 1.0]))

    def test_all_monotonic(self):
        from iblnm.util import get_contrast_coding
        c = np.array([0.0, 6.25, 12.5, 25, 100])
        for coding in ('linear', 'rank', 'log', 'log2'):
            transform, _ = get_contrast_coding(coding)
            assert np.all(np.diff(transform(c)) > 0), f"{coding} not monotonic"

    def test_invalid_coding_raises(self):
        import pytest
        from iblnm.util import get_contrast_coding
        with pytest.raises(ValueError, match='quadratic'):
            get_contrast_coding('quadratic')


class TestComputeBleachingTau:
    def test_recovers_known_tau(self):
        from iblnm.analysis import compute_bleaching_tau
        t = np.linspace(0, 600, 18000)
        signal = pd.Series(1000 * np.exp(-t / 300) + 500, index=t)
        tau = compute_bleaching_tau(signal)
        assert 240 < tau < 360  # 300 ± 20%

    def test_returns_float(self):
        from iblnm.analysis import compute_bleaching_tau
        t = np.linspace(0, 60, 1800)
        signal = pd.Series(np.exp(-t / 60) + 1, index=t)
        assert isinstance(compute_bleaching_tau(signal), float)


class TestComputeIsoCorrelation:
    def test_near_perfect_correlation(self):
        from iblnm.analysis import compute_iso_correlation
        np.random.seed(42)
        t = np.linspace(0, 60, 1800)
        sig = pd.Series(2.0 * t + 1.0 + 0.01 * np.random.randn(len(t)), index=t)
        ref = pd.Series(t, index=t)
        assert compute_iso_correlation(sig, ref) > 0.999

    def test_uncorrelated_near_zero(self):
        from iblnm.analysis import compute_iso_correlation
        np.random.seed(0)
        t = np.linspace(0, 60, 1800)
        sig = pd.Series(np.random.randn(len(t)), index=t)
        ref = pd.Series(np.random.randn(len(t)), index=t)
        assert abs(compute_iso_correlation(sig, ref)) < 0.1

    def test_returns_float(self):
        from iblnm.analysis import compute_iso_correlation
        t = np.linspace(0, 10, 300)
        s = pd.Series(np.ones(len(t)), index=t)
        assert isinstance(compute_iso_correlation(s, s), float)


class TestGetResponses:
    def test_fs_rounding(self):
        """fs=29.97 should produce same n_samples as fs=30."""
        t_30 = np.arange(0, 30, 1 / 30)
        t_2997 = np.arange(0, 30, 1 / 29.97)
        signal_30 = pd.Series(np.sin(t_30), index=t_30)
        signal_2997 = pd.Series(np.sin(t_2997), index=t_2997)
        events = np.array([15.0])

        r_30, tpts_30 = get_responses(signal_30, events, t0=-1, t1=1.0)
        r_2997, tpts_2997 = get_responses(signal_2997, events, t0=-1, t1=1.0)
        assert r_30.shape[1] == r_2997.shape[1]

    def test_returns_tpts(self):
        """get_responses should return (responses, tpts) tuple."""
        t = np.arange(0, 10, 1 / 30)
        signal = pd.Series(np.ones(len(t)), index=t)
        events = np.array([5.0])
        responses, tpts = get_responses(signal, events, t0=-1, t1=1.0)
        assert tpts.shape == (responses.shape[1],)
        assert tpts[0] < 0  # starts before event
        assert tpts[-1] > 0  # ends after event

    def test_known_values(self):
        """Extracted response should match known signal values."""
        t = np.arange(0, 10, 1 / 30)
        signal = pd.Series(t * 2, index=t)  # signal = 2*t
        events = np.array([5.0])
        responses, tpts = get_responses(signal, events, t0=-0.5, t1=0.5)
        # At t=5, signal=10. Window [-0.5, 0.5] → signal ~ [9, 11]
        assert responses.shape == (1, 30)
        np.testing.assert_allclose(responses[0, 0], 9.0, atol=0.1)
        np.testing.assert_allclose(responses[0, -1], 10.93, atol=0.1)

    def test_invalid_events_are_nan(self):
        """Events outside valid window should produce NaN rows."""
        t = np.arange(0, 10, 1 / 30)
        signal = pd.Series(np.ones(len(t)), index=t)
        events = np.array([0.0, 5.0, 9.5])
        responses, tpts = get_responses(signal, events, t0=-1, t1=1.0)
        assert np.all(np.isnan(responses[0]))
        assert not np.any(np.isnan(responses[1]))
        assert np.all(np.isnan(responses[2]))

    def test_variable_t1_masks_beyond_endpoint(self):
        """When t1 is array, samples beyond per-trial t1 should be NaN."""
        t = np.arange(0, 20, 1 / 30)
        signal = pd.Series(np.ones(len(t)), index=t)
        events = np.array([5.0, 10.0])
        # Trial 0: window ends 0.5s after event, Trial 1: 0.3s after event
        t1_per_trial = np.array([5.5, 10.3])
        responses, tpts = get_responses(signal, events, t0=-1.0, t1=t1_per_trial)
        # Trial 0: samples after t=0.5 relative should be NaN
        mask_0 = tpts > 0.5
        assert np.all(np.isnan(responses[0, mask_0]))
        assert not np.any(np.isnan(responses[0, ~mask_0]))

    def test_variable_t1_nan_gets_full_window(self):
        """Trial with NaN t1 should get full window (no masking)."""
        t = np.arange(0, 20, 1 / 30)
        signal = pd.Series(np.ones(len(t)), index=t)
        events = np.array([10.0])
        t1_per_trial = np.array([np.nan])
        responses, tpts = get_responses(signal, events, t0=-1.0, t1=t1_per_trial)
        assert not np.any(np.isnan(responses[0]))

    def test_variable_t1_shares_one_time_vector(self):
        """Each trial's NaN tail starts at its own endpoint on a shared tpts."""
        t = np.arange(0, 20, 1 / 30)
        signal = pd.Series(np.ones(len(t)), index=t)
        events = np.array([5.0, 10.0])
        t1_per_trial = np.array([5.5, 10.9])
        responses, tpts = get_responses(signal, events, t0=0.0, t1=t1_per_trial)
        assert responses.shape == (2, len(tpts))
        assert tpts[-1] == pytest.approx(0.9, abs=1 / 30)
        for trial, end in enumerate([0.5, 0.9]):
            assert not np.any(np.isnan(responses[trial, tpts <= end]))
            assert np.all(np.isnan(responses[trial, tpts > end]))

    def test_relative_t1_array_raises(self):
        """An array of offsets relative to the event is a caller error."""
        t = np.arange(0, 20, 1 / 30)
        signal = pd.Series(np.ones(len(t)), index=t)
        events = np.array([5.0, 10.0])
        with pytest.raises(ValueError, match='absolute'):
            get_responses(signal, events, t0=-1.0, t1=np.array([0.5, 0.3]))


class TestNormalizeResponses:
    def test_baseline_subtraction(self):
        """Baseline subtraction should center responses around 0 in baseline window."""
        tpts = np.arange(-1, 1, 1 / 30)
        # Responses with known baseline offset
        responses = np.ones((3, len(tpts))) * 5.0
        responses[:, tpts >= 0] = 10.0
        normalized = normalize_responses(responses, tpts, bwin=(-0.1, 0), divide=True)
        # Baseline region should be ~0
        baseline_mask = (tpts >= -0.1) & (tpts < 0)
        np.testing.assert_allclose(normalized[:, baseline_mask], 0.0, atol=0.01)

    def test_no_transpose_artifacts(self):
        """normalize_responses should handle non-square arrays correctly."""
        tpts = np.arange(-1, 1, 1 / 30)
        n_trials = 5
        responses = np.random.randn(n_trials, len(tpts)) + 10
        normalized = normalize_responses(responses, tpts, bwin=(-0.1, 0), divide=False)
        assert normalized.shape == responses.shape


class TestComputeResponseMagnitude:
    def test_constant_signal_1d(self):
        """Constant 1D signal returns that constant in any window."""
        from iblnm.analysis import compute_response_magnitude
        tpts = np.linspace(-1, 1, 61)
        response = np.full(len(tpts), 2.0)
        result = compute_response_magnitude(response, tpts, window=(0.1, 0.35))
        np.testing.assert_allclose(result, 2.0)

    def test_per_trial_means_2d(self):
        """2D array returns per-trial means."""
        from iblnm.analysis import compute_response_magnitude
        tpts = np.linspace(-1, 1, 61)
        responses = np.stack([np.full(len(tpts), v) for v in [1.0, 3.0, 5.0]])
        result = compute_response_magnitude(responses, tpts, window=(0.1, 0.35))
        np.testing.assert_allclose(result, [1.0, 3.0, 5.0])

    def test_nan_samples_ignored(self):
        """NaN samples are excluded via nanmean."""
        from iblnm.analysis import compute_response_magnitude
        tpts = np.linspace(-1, 1, 61)
        response = np.full(len(tpts), 4.0)
        # Set some samples in the window to NaN
        mask = (tpts >= 0.1) & (tpts < 0.2)
        response[mask] = np.nan
        result = compute_response_magnitude(response, tpts, window=(0.1, 0.35))
        np.testing.assert_allclose(result, 4.0)


class TestComputeResponseSlope:
    """Least-squares slope of each trial's window samples against time."""

    def test_linear_signal_returns_its_slope(self):
        tpts = np.linspace(-1, 1, 61)
        response = 3 * tpts + 1
        assert compute_response_slope(
            response, tpts, window=(0.01, 0.2)) == pytest.approx(3.0)
        np.testing.assert_allclose(
            compute_response_slope(np.stack([response, response]), tpts,
                                   window=(0.01, 0.2)),
            [3.0, 3.0])

    def test_nan_samples_ignored_per_trial(self):
        """A row masked after its first window sample keeps one sample and has
        no slope; a row with NaNs but several finite samples keeps its slope."""
        tpts = np.linspace(-1, 1, 61)
        in_window = np.flatnonzero((tpts >= 0.01) & (tpts < 0.2))
        one_left = 3 * tpts + 1
        one_left[in_window[1]:] = np.nan
        gappy = 3 * tpts + 1
        gappy[in_window[[0, 2]]] = np.nan

        result = compute_response_slope(np.stack([one_left, gappy]), tpts,
                                        window=(0.01, 0.2))

        assert np.isnan(result[0])
        assert result[1] == pytest.approx(3.0)


class TestComputeMaskedFraction:
    """The masking diagnostic's per-trial quantity: how much of the response
    window `mask_subsequent_events` removed, over the same samples
    `compute_response_magnitude` averages."""

    def test_unmasked_trace_scores_zero(self):
        from iblnm.analysis import compute_masked_fraction
        tpts = np.linspace(-1, 1, 61)
        response = np.full(len(tpts), 2.0)
        result = compute_masked_fraction(response, tpts, window=(0.1, 0.35))
        assert result == pytest.approx(0.0)

    def test_per_trial_fractions_2d(self):
        """2D input scores each trial separately: one half-masked window, one
        untouched, one masked end to end."""
        from iblnm.analysis import compute_masked_fraction
        tpts = np.linspace(-1, 1, 61)
        i0, i1 = np.searchsorted(tpts, 0.1), np.searchsorted(tpts, 0.35)
        half = i0 + (i1 - i0) // 2
        responses = np.ones((3, len(tpts)))
        responses[0, half:i1] = np.nan
        responses[2, i0:i1] = np.nan
        result = compute_masked_fraction(responses, tpts, window=(0.1, 0.35))
        np.testing.assert_allclose(result, [(i1 - half) / (i1 - i0), 0.0, 1.0])

    def test_masking_outside_the_window_is_not_counted(self):
        """Samples NaN'd before the window opens leave the fraction at zero."""
        from iblnm.analysis import compute_masked_fraction
        tpts = np.linspace(-1, 1, 61)
        response = np.ones(len(tpts))
        response[tpts < 0.1] = np.nan
        result = compute_masked_fraction(response, tpts, window=(0.1, 0.35))
        assert result == pytest.approx(0.0)


class TestKeypointSpeed:
    def test_constant_velocity(self):
        """Constant-velocity keypoint yields constant speed after the first frame."""
        from iblnm.analysis import keypoint_speed
        x = np.arange(10, dtype=float) * 3.0
        y = np.arange(10, dtype=float) * 4.0
        likelihood = np.ones(10)
        speed = keypoint_speed(x, y, likelihood, threshold=0.9)
        assert speed.shape == x.shape
        assert np.isnan(speed[0])
        np.testing.assert_allclose(speed[1:], 5.0)

    def test_low_likelihood_frames_nan(self):
        """Frames with likelihood below threshold are set to NaN."""
        from iblnm.analysis import keypoint_speed
        x = np.arange(10, dtype=float) * 3.0
        y = np.arange(10, dtype=float) * 4.0
        likelihood = np.ones(10)
        likelihood[[3, 7]] = 0.5
        speed = keypoint_speed(x, y, likelihood, threshold=0.9)
        assert np.isnan(speed[[3, 7]]).all()
        np.testing.assert_allclose(speed[[1, 2, 4, 5, 6, 8, 9]], 5.0)

    def test_zero_likelihood_all_nan(self):
        """A keypoint tracked with zero likelihood is NaN at every frame."""
        from iblnm.analysis import keypoint_speed
        x = np.arange(10, dtype=float) * 3.0
        y = np.arange(10, dtype=float) * 4.0
        likelihood = np.zeros(10)
        speed = keypoint_speed(x, y, likelihood, threshold=0.9)
        assert np.isnan(speed).all()


def _pose_df(**columns):
    """Build a pose DataFrame from per-keypoint coordinate/likelihood arrays."""
    return pd.DataFrame(columns)


class TestMovementTrace:
    def test_single_keypoint_speed(self):
        """reduction='speed' returns the single keypoint's gated speed."""
        from iblnm.analysis import movement_trace, keypoint_speed
        x = np.arange(10, dtype=float) * 3.0
        y = np.arange(10, dtype=float) * 4.0
        pose = _pose_df(nose_tip_x=x, nose_tip_y=y, nose_tip_likelihood=np.ones(10))
        trace = movement_trace(pose, ['nose_tip'], 'speed', threshold=0.9)
        np.testing.assert_array_equal(
            np.isnan(trace), np.isnan(keypoint_speed(x, y, np.ones(10), 0.9)))
        np.testing.assert_allclose(trace[1:], 5.0)

    def test_sum_speed_is_nan_aware(self):
        """sum_speed adds keypoint speeds, ignoring NaN unless all are NaN."""
        from iblnm.analysis import movement_trace
        n = 6
        like_l = np.ones(n)
        like_r = np.ones(n)
        like_r[2] = 0.5   # paw_r untracked at frame 2
        like_l[4] = 0.5   # both untracked at frame 4
        like_r[4] = 0.5
        pose = _pose_df(
            paw_l_x=np.arange(n) * 3.0, paw_l_y=np.arange(n) * 4.0,
            paw_l_likelihood=like_l,
            paw_r_x=np.arange(n) * 6.0, paw_r_y=np.arange(n) * 8.0,
            paw_r_likelihood=like_r,
        )
        trace = movement_trace(pose, ['paw_l', 'paw_r'], 'sum_speed', threshold=0.9)
        assert np.isnan(trace[0])           # first frame: no displacement
        np.testing.assert_allclose(trace[[1, 3, 5]], 15.0)  # 5 + 10
        np.testing.assert_allclose(trace[2], 5.0)           # only paw_l valid
        assert np.isnan(trace[4])           # both untracked

    def test_max_likelihood_is_ungated(self):
        """max_likelihood is the per-frame max of likelihoods, ignoring threshold."""
        from iblnm.analysis import movement_trace
        like_l = np.array([0.1, 0.8, 0.2])
        like_r = np.array([0.7, 0.3, 0.2])
        pose = _pose_df(
            tongue_end_l_x=np.zeros(3), tongue_end_l_y=np.zeros(3),
            tongue_end_l_likelihood=like_l,
            tongue_end_r_x=np.zeros(3), tongue_end_r_y=np.zeros(3),
            tongue_end_r_likelihood=like_r,
        )
        trace = movement_trace(pose, ['tongue_end_l', 'tongue_end_r'],
                               'max_likelihood', threshold=0.9)
        np.testing.assert_allclose(trace, [0.7, 0.8, 0.2])

    def test_centroid_speed_tracks_mean_position(self):
        """centroid_speed is the speed of the keypoints' mean position, NaN
        wherever any keypoint is below threshold."""
        from iblnm.analysis import movement_trace
        n = 6
        like_b = np.ones(n)
        like_b[3] = 0.5  # one of the two keypoints untracked at frame 3
        # a moves 3 px/frame in x, b moves 5 px/frame in x: centroid moves 4.
        pose = _pose_df(
            a_x=np.arange(n) * 3.0, a_y=np.zeros(n), a_likelihood=np.ones(n),
            b_x=np.arange(n) * 5.0, b_y=np.full(n, 10.0), b_likelihood=like_b,
        )
        trace = movement_trace(pose, ['a', 'b'], 'centroid_speed', threshold=0.9)
        assert np.isnan(trace[[0, 3]]).all()
        np.testing.assert_allclose(trace[[1, 2, 4, 5]], 4.0)

    def test_pupil_diameter_ignores_gated_keypoints(self):
        """pupil_diameter recovers a circle's diameter; an untracked keypoint
        with a wild position does not corrupt the estimate."""
        from iblnm.analysis import movement_trace
        n, radius = 100, 10.0
        cx = np.linspace(50, 60, n)  # the eye drifts, the pupil does not change
        offsets = {'top': (0, -radius), 'bottom': (0, radius),
                   'left': (-radius, 0), 'right': (radius, 0)}
        columns = {}
        for point, (dx, dy) in offsets.items():
            columns[f'pupil_{point}_r_x'] = cx + dx
            columns[f'pupil_{point}_r_y'] = np.full(n, 40.0 + dy)
            columns[f'pupil_{point}_r_likelihood'] = np.ones(n)
        columns['pupil_top_r_y'][20] = 500.0
        columns['pupil_top_r_likelihood'][20] = 0.1
        keypoints = [f'pupil_{point}_r' for point in offsets]
        trace = movement_trace(_pose_df(**columns), keypoints, 'pupil_diameter',
                               threshold=0.9)
        np.testing.assert_allclose(trace, 2 * radius)


class TestEventLockedScalar:
    def _step_trace(self, n_trials, baseline_val, response_val):
        tpts = np.linspace(-1, 1, 81)
        trace = np.zeros((n_trials, len(tpts)))
        trace[:, (tpts >= -0.2) & (tpts < 0)] = baseline_val
        trace[:, (tpts >= 0.1) & (tpts < 0.35)] = response_val
        return trace, tpts

    def test_known_step(self):
        """Scalar equals the post-event level minus the baseline level."""
        from iblnm.analysis import event_locked_scalar
        trace, tpts = self._step_trace(n_trials=5, baseline_val=2.0, response_val=7.0)
        scalar = event_locked_scalar(
            trace, tpts, response_window=(0.1, 0.35),
            baseline_window=(-0.2, 0), min_valid=1)
        np.testing.assert_allclose(scalar, 5.0)

    def test_all_nan_window_is_nan(self):
        """A trial whose response window is all NaN yields a NaN scalar."""
        from iblnm.analysis import event_locked_scalar
        trace, tpts = self._step_trace(n_trials=1, baseline_val=2.0, response_val=7.0)
        trace[:, (tpts >= 0.1) & (tpts < 0.35)] = np.nan
        scalar = event_locked_scalar(
            trace, tpts, response_window=(0.1, 0.35),
            baseline_window=(-0.2, 0), min_valid=1)
        assert np.isnan(scalar)

    def test_too_few_valid_samples_is_nan(self):
        """A window with fewer than min_valid finite samples yields NaN."""
        from iblnm.analysis import event_locked_scalar
        trace, tpts = self._step_trace(n_trials=1, baseline_val=2.0, response_val=7.0)
        response_mask = (tpts >= 0.1) & (tpts < 0.35)
        trace[:, response_mask] = np.nan
        # Leave only two finite samples in the response window.
        finite_idx = np.flatnonzero(response_mask)[:2]
        trace[:, finite_idx] = 7.0
        scalar = event_locked_scalar(
            trace, tpts, response_window=(0.1, 0.35),
            baseline_window=(-0.2, 0), min_valid=5)
        assert np.isnan(scalar)


class TestMovementDelta:
    def _step_trace(self, n_trials, level, lo, hi):
        """Trace flat at `level` inside [lo, hi), zero elsewhere, on a shared axis."""
        tpts = np.linspace(-1, 1, 81)
        trace = np.zeros((n_trials, len(tpts)))
        trace[:, (tpts >= lo) & (tpts < hi)] = level
        return trace, tpts

    def test_response_and_baseline_from_separate_traces(self):
        """Scalar = mean(response_trace over response_window) minus
        mean(baseline_trace over baseline_window)."""
        from iblnm.analysis import movement_delta
        response_trace, tpts = self._step_trace(5, level=7.0, lo=0.1, hi=0.35)
        baseline_trace, _ = self._step_trace(5, level=2.0, lo=-0.2, hi=0.0)
        scalar = movement_delta(
            response_trace, baseline_trace, tpts,
            response_window=(0.1, 0.35), baseline_window=(-0.2, 0), min_valid=1)
        np.testing.assert_allclose(scalar, 5.0)

    def test_all_nan_window_is_nan(self):
        from iblnm.analysis import movement_delta
        response_trace, tpts = self._step_trace(1, level=7.0, lo=0.1, hi=0.35)
        baseline_trace, _ = self._step_trace(1, level=2.0, lo=-0.2, hi=0.0)
        response_trace[:, (tpts >= 0.1) & (tpts < 0.35)] = np.nan
        scalar = movement_delta(
            response_trace, baseline_trace, tpts,
            response_window=(0.1, 0.35), baseline_window=(-0.2, 0), min_valid=1)
        assert np.isnan(scalar)


class TestNormalizedCrosscorr:
    def test_identical_signals_peak_at_zero(self):
        """Identical signals → peak lag 0, normalized peak ≈ 1."""
        from iblnm.analysis import normalized_crosscorr
        rng = np.random.default_rng(0)
        a = rng.standard_normal(2000)
        cc, lags, peak_lag = normalized_crosscorr(a, a, fs=100, lag_window=5)
        assert peak_lag == 0.0
        np.testing.assert_allclose(cc.max(), 1.0, atol=1e-10)

    def test_known_shift(self):
        """b a shifted copy of a → peak lag equals the shift in seconds."""
        from iblnm.analysis import normalized_crosscorr
        rng = np.random.default_rng(1)
        a = rng.standard_normal(2000)
        fs = 100
        shift = 7  # samples
        b = np.roll(a, shift)
        cc, lags, peak_lag = normalized_crosscorr(a, b, fs=fs, lag_window=5)
        np.testing.assert_allclose(peak_lag, shift / fs, atol=1 / fs)

    def test_lag_axis_within_window(self):
        """Lag axis is symmetric and bounded by ±lag_window."""
        from iblnm.analysis import normalized_crosscorr
        rng = np.random.default_rng(2)
        a = rng.standard_normal(2000)
        cc, lags, peak_lag = normalized_crosscorr(a, a, fs=100, lag_window=5)
        assert cc.shape == lags.shape
        assert lags.min() == -5.0
        assert lags.max() == 5.0


def _band_limited_signal(times, seed=0, n_components=40):
    """Smooth, broadband, aperiodic signal evaluable at arbitrary times."""
    rng = np.random.default_rng(seed)
    freqs = rng.uniform(1.0, 10.0, n_components)
    phases = rng.uniform(0, 2 * np.pi, n_components)
    return np.sin(2 * np.pi * freqs[:, None] * times[None, :]
                  + phases[:, None]).sum(0)


def _synthetic_paw_wheel(shift_s, dur=60.0, late_start=40.0,
                         fs_paw=60, fs_wheel=100):
    """Paw (camera rate) and wheel (wheel rate) traces from a shared function.

    Early/mid thirds: paw and wheel are the same function (aligned). Late third:
    paw is evaluated at ``t + shift_s`` so the paw pattern leads the wheel by
    ``shift_s`` seconds.
    """
    paw_times = np.arange(0, dur, 1 / fs_paw)
    wheel_times = np.arange(0, dur, 1 / fs_wheel)
    wheel_speed = _band_limited_signal(wheel_times)
    paw_eval = np.where(paw_times >= late_start, paw_times + shift_s, paw_times)
    paw_speed = _band_limited_signal(paw_eval)
    return paw_speed, paw_times, wheel_speed, wheel_times


class TestPerThirdCrosscorr:
    def test_drift_recovers_imposed_shift(self):
        """Late-third paw shifted vs early → drift equals the imposed shift."""
        from iblnm.analysis import per_third_crosscorr
        shift_s = 0.1
        paw_speed, paw_times, wheel_speed, wheel_times = _synthetic_paw_wheel(shift_s)
        functions, lags, peak_lags, drift = per_third_crosscorr(
            paw_speed, paw_times, wheel_speed, wheel_times,
            fs=100, lag_window=5)
        assert functions.shape == (3, lags.size)
        np.testing.assert_allclose(peak_lags[0], 0.0, atol=1 / 100)
        np.testing.assert_allclose(drift, shift_s, atol=1 / 100)

    def test_all_thirds_computed_without_guard(self):
        """Every third yields a finite cross-correlation — no coverage guard."""
        from iblnm.analysis import per_third_crosscorr
        paw_speed, paw_times, wheel_speed, wheel_times = _synthetic_paw_wheel(0.1)
        functions, lags, peak_lags, drift = per_third_crosscorr(
            paw_speed, paw_times, wheel_speed, wheel_times, fs=100, lag_window=5)
        assert np.isfinite(peak_lags).all()
        assert np.isfinite(functions).all()


class TestResampleSignal:
    def test_uniform_output(self):
        """Output timestamps should be exactly uniform at target_fs."""
        t = np.sort(np.cumsum(np.random.uniform(0.03, 0.04, 1000)))
        signal = pd.Series(np.sin(2 * np.pi * t), index=t)
        resampled = resample_signal(signal, target_fs=30)
        dt = np.diff(resampled.index.values)
        np.testing.assert_allclose(dt, 1 / 30, atol=1e-10)

    def test_preserves_sine(self):
        """PCHIP resampling of a sine wave should be accurate."""
        t = np.arange(0, 10, 1 / 30.5)  # slightly off from 30 Hz
        signal = pd.Series(np.sin(2 * np.pi * 0.5 * t), index=t)
        resampled = resample_signal(signal, target_fs=30)
        expected = np.sin(2 * np.pi * 0.5 * resampled.index.values)
        np.testing.assert_allclose(resampled.values, expected, atol=0.01)

    def test_output_within_input_range(self):
        """Resampled signal should not extend beyond input time range."""
        t = np.arange(5.0, 15.0, 1 / 30)
        signal = pd.Series(np.ones(len(t)), index=t)
        resampled = resample_signal(signal, target_fs=30)
        assert resampled.index[0] >= t[0]
        assert resampled.index[-1] <= t[-1]


class TestDifferentiate:
    @staticmethod
    def _ramp(slope=2.5, duration=10.0, rate=250.0, seed=0):
        """Position ramping at a known slope on an irregularly spaced index."""
        rng = np.random.default_rng(seed)
        times = np.cumsum(rng.uniform(0.5, 1.5, int(duration * rate)) / rate)
        return pd.Series(slope * times, index=times)

    def test_output_is_uniform_at_fs(self):
        from iblnm.analysis import differentiate
        position = self._ramp()
        velocity = differentiate(position, fs=100)
        times = velocity.index.to_numpy()
        np.testing.assert_allclose(np.diff(times), 1 / 100, atol=1e-9)
        assert len(velocity) == pytest.approx(100 * np.ptp(position.index), abs=2)

    def test_recovers_the_ramp_slope(self):
        """A constant-slope position differentiates to that slope."""
        from iblnm.analysis import differentiate
        velocity = differentiate(self._ramp(slope=2.5), fs=100)
        assert np.median(velocity.to_numpy()) == pytest.approx(2.5, abs=1e-3)


class TestResamplePose:
    def test_irregular_input_to_uniform_grid(self):
        """Pose columns resample onto a uniform 1/fs grid, columns preserved."""
        from iblnm.analysis import resample_pose
        times = np.sort(np.cumsum(np.random.uniform(0.008, 0.012, 200)))
        pose = pd.DataFrame({
            'paw_l_x': np.linspace(0, 10, 200),
            'paw_l_y': np.zeros(200),
            'paw_l_likelihood': np.linspace(0.2, 1.0, 200),
        })
        rs, new_t = resample_pose(pose, times, fs=100)
        np.testing.assert_allclose(np.diff(new_t), 1 / 100, atol=1e-10)
        assert list(rs.columns) == list(pose.columns)
        assert len(rs) == len(new_t)
        # monotone x interpolates within range; likelihood stays in [0, 1]
        assert rs['paw_l_x'].is_monotonic_increasing
        assert rs['paw_l_likelihood'].between(0, 1).all()


# =============================================================================
# Response Vector Analysis Tests
# =============================================================================


def _make_response_matrix(n_recordings=4, n_features=10, seed=42):
    """Helper: DataFrame with known response vectors."""
    rng = np.random.default_rng(seed)
    index = pd.MultiIndex.from_tuples(
        [(f'eid-{i}', f'region-{i}') for i in range(n_recordings)],
        names=['eid', 'brain_region'],
    )
    cols = [f'feat_{i}' for i in range(n_features)]
    return pd.DataFrame(rng.standard_normal((n_recordings, n_features)),
                        index=index, columns=cols)


class TestCosineSimilarityMatrix:

    def test_identical_vectors_similarity_one(self):
        from iblnm.analysis import cosine_similarity_matrix
        df = pd.DataFrame(
            [[1, 0, 0], [1, 0, 0]],
            index=pd.MultiIndex.from_tuples([('a', 'r1'), ('b', 'r2')]),
            columns=['f0', 'f1', 'f2'],
        )
        sim = cosine_similarity_matrix(df)
        np.testing.assert_allclose(sim.values, [[1, 1], [1, 1]], atol=1e-10)

    def test_orthogonal_vectors_similarity_zero(self):
        from iblnm.analysis import cosine_similarity_matrix
        df = pd.DataFrame(
            [[1, 0], [0, 1]],
            index=pd.MultiIndex.from_tuples([('a', 'r1'), ('b', 'r2')]),
            columns=['f0', 'f1'],
        )
        sim = cosine_similarity_matrix(df)
        assert np.isclose(sim.iloc[0, 1], 0.0, atol=1e-10)

    def test_drops_nan_rows(self):
        from iblnm.analysis import cosine_similarity_matrix
        df = pd.DataFrame(
            [[1, 0], [np.nan, 1], [0, 1]],
            index=pd.MultiIndex.from_tuples([('a', 'r1'), ('b', 'r2'), ('c', 'r3')]),
            columns=['f0', 'f1'],
        )
        sim = cosine_similarity_matrix(df)
        assert sim.shape == (2, 2)  # row with NaN excluded

    def test_symmetric(self):
        from iblnm.analysis import cosine_similarity_matrix
        mat = _make_response_matrix(n_recordings=5)
        sim = cosine_similarity_matrix(mat)
        np.testing.assert_allclose(sim.values, sim.values.T, atol=1e-10)


class TestSplitFeaturesByEvent:

    def test_returns_dict_keyed_by_event(self):
        from iblnm.analysis import split_features_by_event
        index = pd.MultiIndex.from_tuples(
            [('e0', 'VTA-DA', 0), ('e1', 'DR-5HT', 0)],
            names=['eid', 'target_NM', 'fiber_idx'],
        )
        df = pd.DataFrame({
            'stimOn_c0_contra_correct': [1.0, 2.0],
            'stimOn_c0_ipsi_correct': [3.0, 4.0],
            'feedback_c0_contra_correct': [5.0, 6.0],
        }, index=index)
        result = split_features_by_event(df)
        assert set(result.keys()) == {'stimOn', 'feedback'}

    def test_column_count_matches_original(self):
        from iblnm.analysis import split_features_by_event
        index = pd.MultiIndex.from_tuples(
            [('e0', 'A', 0)], names=['eid', 'target_NM', 'fiber_idx'],
        )
        df = pd.DataFrame({
            'stimOn_c0_contra_correct': [1.0],
            'stimOn_c100_ipsi_incorrect': [2.0],
            'feedback_c0_contra_correct': [3.0],
            'firstMovement_c0_contra_correct': [4.0],
        }, index=index)
        result = split_features_by_event(df)
        total_cols = sum(len(v.columns) for v in result.values())
        assert total_cols == len(df.columns)

    def test_preserves_index(self):
        from iblnm.analysis import split_features_by_event
        index = pd.MultiIndex.from_tuples(
            [('e0', 'A', 0), ('e1', 'B', 0)],
            names=['eid', 'target_NM', 'fiber_idx'],
        )
        df = pd.DataFrame({
            'stimOn_c0_contra_correct': [1.0, 2.0],
            'feedback_c0_contra_correct': [3.0, 4.0],
        }, index=index)
        result = split_features_by_event(df)
        for event_df in result.values():
            assert event_df.index.equals(df.index)

    def test_correct_columns_per_event(self):
        from iblnm.analysis import split_features_by_event
        index = pd.MultiIndex.from_tuples(
            [('e0', 'A', 0)], names=['eid', 'target_NM', 'fiber_idx'],
        )
        df = pd.DataFrame({
            'stimOn_c0_contra_correct': [1.0],
            'stimOn_c100_ipsi_incorrect': [2.0],
            'feedback_c0_contra_correct': [3.0],
        }, index=index)
        result = split_features_by_event(df)
        assert list(result['stimOn'].columns) == [
            'stimOn_c0_contra_correct', 'stimOn_c100_ipsi_incorrect']
        assert list(result['feedback'].columns) == [
            'feedback_c0_contra_correct']


class TestWithinBetweenSimilarity:

    def test_correct_pair_counts(self):
        from iblnm.analysis import cosine_similarity_matrix, within_between_similarity
        df = pd.DataFrame(
            [[1, 0], [1, 0.1], [0, 1]],
            index=pd.MultiIndex.from_tuples([('a', 'r1'), ('b', 'r2'), ('c', 'r3')]),
            columns=['f0', 'f1'],
        )
        sim = cosine_similarity_matrix(df)
        labels = pd.Series(['A', 'A', 'B'], index=sim.index)
        result = within_between_similarity(sim, labels)
        within = result[result['comparison'] == 'within']
        between = result[result['comparison'] == 'between']
        assert len(within) == 1   # A-A pair
        assert len(between) == 2  # A-B pairs


def _planted_means_data(n_groups=6, n_per_group=10, n_feat=5, seed=0):
    """Two classes with shifted means on f0; every group holds both classes."""
    rng = np.random.default_rng(seed)
    n = n_groups * n_per_group
    data = rng.standard_normal((n, n_feat))
    is_a = np.arange(n) % 2 == 0
    data[is_a, 0] += 2.0
    data[~is_a, 0] -= 2.0
    index = pd.RangeIndex(n, name='row')
    mat = pd.DataFrame(data, index=index, columns=[f'f{i}' for i in range(n_feat)])
    labels = pd.Series(np.where(is_a, 'A', 'B'), index=index)
    groups = pd.Series([f's{i // n_per_group}' for i in range(n)], index=index)
    return mat, labels, groups


class TestDecodeLabels:

    def test_perfectly_separable(self):
        from iblnm.analysis import decode_labels
        # 6 recordings: class A has feat_0=5, class B has feat_1=5
        # 3 subjects per class for leave-one-subject-out
        n_feat = 5
        n = 6
        data = np.zeros((n, n_feat))
        data[:3, 0] = 5.0   # class A
        data[3:, 1] = 5.0   # class B
        index = pd.MultiIndex.from_tuples(
            [(f'e{i}', f'r{i}') for i in range(n)],
            names=['eid', 'brain_region'],
        )
        mat = pd.DataFrame(data, index=index, columns=[f'f{i}' for i in range(n_feat)])
        labels = pd.Series(['A'] * 3 + ['B'] * 3, index=index)
        subjects = pd.Series(['s0', 's1', 's2', 's0', 's1', 's2'], index=index)

        result = decode_labels(mat, labels, subjects, penalty='l1')
        assert result['accuracy'] == 1.0

    def test_returns_expected_keys(self):
        from iblnm.analysis import decode_labels
        mat = _make_response_matrix(n_recordings=6, n_features=3)
        labels = pd.Series(['A', 'A', 'A', 'B', 'B', 'B'], index=mat.index)
        subjects = pd.Series(['s0', 's1', 's2', 's0', 's1', 's2'], index=mat.index)
        result = decode_labels(mat, labels, subjects, penalty='l1')
        assert set(result.keys()) == {
            'accuracy', 'balanced_accuracy', 'per_class_accuracy',
            'confusion', 'coefficients', 'predictions', 'best_C', 'n_valid',
        }

    def test_normalizes_features(self):
        """With normalize=True, features should be z-scored per fold so
        scale differences don't affect decoding."""
        from iblnm.analysis import decode_labels
        n, n_feat = 6, 3
        # Class A: feat_0 = 1000 (large scale), Class B: feat_0 = -1000
        data = np.zeros((n, n_feat))
        data[:3, 0] = 1000.0
        data[3:, 0] = -1000.0
        index = pd.MultiIndex.from_tuples(
            [(f'e{i}', f'r{i}') for i in range(n)],
            names=['eid', 'brain_region'],
        )
        mat = pd.DataFrame(data, index=index, columns=[f'f{i}' for i in range(n_feat)])
        labels = pd.Series(['A'] * 3 + ['B'] * 3, index=index)
        subjects = pd.Series(['s0', 's1', 's2', 's0', 's1', 's2'], index=index)

        result = decode_labels(mat, labels, subjects, penalty='l1', normalize=True)
        assert result['accuracy'] == 1.0

    def test_l2_penalty_keeps_every_coefficient(self):
        """L2 shrinks noise coefficients without zeroing them; L1 zeroes some."""
        from iblnm.analysis import decode_labels
        mat, labels, groups = _planted_means_data()
        l1 = decode_labels(mat, labels, groups, penalty='l1', C=0.05)
        l2 = decode_labels(mat, labels, groups, penalty='l2', C=0.05)
        assert (l1['coefficients'].values == 0).any()
        assert (l2['coefficients'].values != 0).all()

    def test_planted_means_decodable_with_l2(self):
        from iblnm.analysis import decode_labels
        mat, labels, groups = _planted_means_data()
        result = decode_labels(mat, labels, groups, penalty='l2')
        assert result['balanced_accuracy'] > 0.8

    def test_group_identity_alone_is_not_decodable(self):
        """Each group sits at its own offset and holds one label, so only
        group identity predicts the label. Held-out groups score near chance."""
        from iblnm.analysis import decode_labels
        rng = np.random.default_rng(1)
        n_groups, n_per_group, n_feat = 12, 10, 4
        group_ids = np.repeat(np.arange(n_groups), n_per_group)
        offsets = rng.normal(0, 3, (n_groups, n_feat))
        data = offsets[group_ids] + rng.normal(0, 0.3, (len(group_ids), n_feat))
        index = pd.RangeIndex(len(group_ids), name='row')
        mat = pd.DataFrame(data, index=index, columns=[f'f{i}' for i in range(n_feat)])
        labels = pd.Series(np.where(group_ids % 2 == 0, 'A', 'B'), index=index)
        groups = pd.Series([f's{g}' for g in group_ids], index=index)
        result = decode_labels(mat, labels, groups, penalty='l2', C=None)
        assert abs(result['balanced_accuracy'] - 0.5) < 0.2

    def test_requires_two_classes(self):
        from iblnm.analysis import decode_labels
        mat = _make_response_matrix(n_recordings=3, n_features=3)
        labels = pd.Series(['A', 'A', 'A'], index=mat.index)
        subjects = pd.Series(['s0', 's1', 's2'], index=mat.index)
        with pytest.raises(ValueError, match='2'):
            decode_labels(mat, labels, subjects, penalty='l1')


class TestFeatureUniqueContribution:

    def test_penalty_reaches_full_data_fit(self):
        """At a tiny C, L1 zeroes every coefficient (chance) while L2 still
        separates the planted means."""
        from iblnm.analysis import feature_unique_contribution
        mat, labels, groups = _planted_means_data()
        l1 = feature_unique_contribution(mat, labels, groups, penalty='l1', C=1e-3)
        l2 = feature_unique_contribution(mat, labels, groups, penalty='l2', C=1e-3)
        assert l1['full_accuracy'].iloc[0] == 0.5
        assert l2['full_accuracy'].iloc[0] > 0.8

    def test_shape_and_columns(self):
        from iblnm.analysis import feature_unique_contribution
        n_feat = 4
        mat = _make_response_matrix(n_recordings=6, n_features=n_feat)
        labels = pd.Series(['A', 'A', 'A', 'B', 'B', 'B'], index=mat.index)
        subjects = pd.Series(['s0', 's1', 's2', 's0', 's1', 's2'], index=mat.index)
        result = feature_unique_contribution(mat, labels, subjects, penalty='l1')
        assert len(result) == n_feat
        assert set(result.columns) == {'feature', 'full_accuracy', 'reduced_accuracy', 'delta'}

    def test_informative_feature_has_positive_delta(self):
        from iblnm.analysis import feature_unique_contribution
        # Class A: feat_0 high, Class B: feat_0 low. Other features are noise.
        # Use enough samples that removing f0 hurts full-data accuracy.
        rng = np.random.default_rng(0)
        n_per_class = 20
        n = 2 * n_per_class
        n_feat = 5
        data = rng.standard_normal((n, n_feat))
        data[:n_per_class, 0] += 3.0   # class A: f0 shifted up
        data[n_per_class:, 0] -= 3.0   # class B: f0 shifted down
        index = pd.MultiIndex.from_tuples(
            [(f'e{i}', f'r{i}') for i in range(n)],
            names=['eid', 'brain_region'],
        )
        mat = pd.DataFrame(data, index=index, columns=[f'f{i}' for i in range(n_feat)])
        labels = pd.Series(['A'] * n_per_class + ['B'] * n_per_class, index=index)
        subjects = pd.Series([f's{i % 5}' for i in range(n)], index=index)
        result = feature_unique_contribution(mat, labels, subjects, penalty='l1', C=1.0)
        f0_delta = result[result['feature'] == 'f0']['delta'].iloc[0]
        assert f0_delta > 0, f"Informative feature f0 should have positive delta, got {f0_delta}"


class TestGroupLabelPermutation:

    units = np.array(['m1', 'm1', 'm2', 'm3', 'm3', 'm3', 'm4', 'm5', 'm6'])
    labels = np.array(['A', 'A', 'A', 'B', 'B', 'B', 'B', 'C', 'C'])

    def _unit_labels(self, labels):
        return {unit: set(labels[self.units == unit]) for unit in np.unique(self.units)}

    def test_rows_of_a_unit_share_one_label(self):
        rng = np.random.default_rng(0)
        for _ in range(20):
            permuted = group_label_permutation(self.units, self.labels, rng)
            assert all(len(s) == 1 for s in self._unit_labels(permuted).values())

    def test_unit_label_multiset_preserved(self):
        rng = np.random.default_rng(0)
        original = sorted(s.pop() for s in self._unit_labels(self.labels).values())
        draws = [group_label_permutation(self.units, self.labels, rng) for _ in range(20)]
        for permuted in draws:
            assert sorted(s.pop() for s in self._unit_labels(permuted).values()) == original
        assert any(not np.array_equal(d, self.labels) for d in draws)


class TestPermutationNull:

    def test_statistic_of_each_draw(self):
        labels = np.arange(5.0)
        null = permutation_null(
            statistic=lambda y: y[0],
            permute=lambda rng: rng.permutation(labels),
            n_permutations=50, rng=np.random.default_rng(1),
        )
        assert null.shape == (50,)
        assert set(null) == set(labels)


# =============================================================================
# Decoder Tests
# =============================================================================

def _make_separable_data(n_per_class=3, n_feat=5):
    """Helper: perfectly separable two-class data with 3 subjects per class."""
    n = n_per_class * 2
    data = np.zeros((n, n_feat))
    data[:n_per_class, 0] = 5.0   # class A
    data[n_per_class:, 1] = 5.0   # class B
    index = pd.MultiIndex.from_tuples(
        [(f'e{i}', f'r{i}') for i in range(n)],
        names=['eid', 'brain_region'],
    )
    mat = pd.DataFrame(data, index=index, columns=[f'f{i}' for i in range(n_feat)])
    labels = pd.Series(['A'] * n_per_class + ['B'] * n_per_class, index=index)
    subjects = pd.Series(
        [f's{i}' for i in range(n_per_class)] * 2, index=index,
    )
    return mat, labels, subjects


def _make_unit_data(signal, n_units=12, rows_per_unit=2, seed=0):
    """Helper: two classes of units (mice), each unit one label; feature f0
    carries ``signal`` times the class offset plus unit-level noise."""
    rng = np.random.default_rng(seed)
    units = np.repeat([f'm{i}' for i in range(n_units)], rows_per_unit)
    unit_class = np.repeat([0, 1], n_units // 2)
    row_class = np.repeat(unit_class, rows_per_unit)
    data = rng.normal(size=(len(units), 3))
    data[:, 0] += signal * row_class
    index = pd.RangeIndex(len(units), name='row')
    mat = pd.DataFrame(data, index=index, columns=['f0', 'f1', 'f2'])
    labels = pd.Series(np.where(row_class, 'B', 'A'), index=index)
    return mat, labels, pd.Series(units, index=index)


def _null_decoder(signal, n_permutations=19, seed=0, C=1.0):
    from iblnm.analysis import Decoder
    mat, labels, units = _make_unit_data(signal)
    permute = partial(group_label_permutation, units.to_numpy(), labels.to_numpy())
    return Decoder(
        mat, labels, units, penalty='l2', C=C, permute=permute,
        n_permutations=n_permutations, seed=seed,
    ).fit()


class TestDecoder:

    def test_fit_stores_attributes(self):
        from iblnm.analysis import Decoder
        mat, labels, subjects = _make_separable_data()
        decoder = Decoder(mat, labels, subjects, penalty='l1')
        decoder.fit()
        assert hasattr(decoder, 'accuracy')
        assert hasattr(decoder, 'balanced_accuracy')
        assert hasattr(decoder, 'per_class_accuracy')
        assert hasattr(decoder, 'confusion')
        assert hasattr(decoder, 'coefficients')
        assert hasattr(decoder, 'predictions')

    def test_fit_perfect_accuracy(self):
        from iblnm.analysis import Decoder
        mat, labels, subjects = _make_separable_data()
        decoder = Decoder(mat, labels, subjects, penalty='l1')
        decoder.fit()
        assert decoder.accuracy == 1.0

    def test_no_permute_leaves_no_null(self):
        from iblnm.analysis import Decoder
        mat, labels, subjects = _make_separable_data()
        decoder = Decoder(mat, labels, subjects, penalty='l1').fit()
        assert decoder.null is None
        assert decoder.p_value is None

    def test_null_without_signal(self):
        decoder = _null_decoder(signal=0.0)
        assert len(decoder.null) == 19
        assert decoder.p_value > 0.05

    def test_null_with_planted_signal_floors_p(self):
        decoder = _null_decoder(signal=6.0)
        assert decoder.balanced_accuracy == 1.0
        assert decoder.p_value == pytest.approx(1 / 20)

    def test_same_seed_same_null(self):
        first = _null_decoder(signal=0.0, n_permutations=5, seed=3)
        second = _null_decoder(signal=0.0, n_permutations=5, seed=3)
        np.testing.assert_array_equal(first.null, second.null)

    def test_unique_contribution_returns_dataframe(self):
        from iblnm.analysis import Decoder
        mat, labels, subjects = _make_separable_data()
        decoder = Decoder(mat, labels, subjects, penalty='l1')
        decoder.fit()
        contrib = decoder.unique_contribution()
        assert isinstance(contrib, pd.DataFrame)
        assert len(contrib) == mat.shape[1]
        assert 'delta' in contrib.columns

    def test_unique_contribution_stored_as_attribute(self):
        from iblnm.analysis import Decoder
        mat, labels, subjects = _make_separable_data()
        decoder = Decoder(mat, labels, subjects, penalty='l1')
        decoder.fit()
        decoder.unique_contribution()
        assert hasattr(decoder, 'contributions')
        assert isinstance(decoder.contributions, pd.DataFrame)


class TestFullDataCoefficients:
    """Coefficients should come from a single full-data refit, not fold averages."""

    def test_coefficients_from_full_data_not_fold_average(self):
        """Coefficients should differ from fold-averaged coefficients.

        We verify this indirectly: coefficients from decode_labels should
        match a manual full-data refit with the same C, not the fold average.
        """
        from iblnm.analysis import decode_labels
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import LabelEncoder, StandardScaler

        mat, labels, subjects = _make_separable_data()
        result = decode_labels(mat, labels, subjects, penalty='l1')

        # Manually refit on all data with best_C
        X = mat.values
        le = LabelEncoder()
        y_enc = le.fit_transform(labels)
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        clf = LogisticRegression(
            penalty='l1', solver='saga', max_iter=5000,
            class_weight='balanced', C=result['best_C'],
        )
        clf.fit(X_scaled, y_enc)

        # Result coefficients should match full-data refit
        coef_df = result['coefficients']
        assert coef_df.shape == (len(le.classes_), X.shape[1])
        # Binary case: sklearn returns (1, n_features), expanded to (2, n_features)
        expected = clf.coef_
        if expected.shape[0] == 1 and len(le.classes_) == 2:
            expected = np.vstack([expected, -expected])
        np.testing.assert_allclose(coef_df.values, expected, atol=1e-2)

    def test_unique_contribution_uses_full_data_accuracy(self):
        """Unique contribution's full_accuracy should be full-data accuracy,
        not CV accuracy."""
        from iblnm.analysis import feature_unique_contribution
        mat, labels, subjects = _make_separable_data()
        contrib = feature_unique_contribution(mat, labels, subjects, penalty='l1', C=1.0)
        # full_accuracy should be from a full-data fit (generally >= CV accuracy)
        assert contrib['full_accuracy'].iloc[0] >= 0.0
        # All rows should have the same full_accuracy
        assert contrib['full_accuracy'].nunique() == 1


class TestCTuning:
    """Tests for C (regularization) tuning in decode_labels."""

    def test_decode_returns_best_C(self):
        """decode_labels should return a 'best_C' key."""
        from iblnm.analysis import decode_labels
        mat, labels, subjects = _make_separable_data()
        result = decode_labels(mat, labels, subjects, penalty='l1')
        assert 'best_C' in result
        assert isinstance(result['best_C'], float)
        assert result['best_C'] > 0

    def test_decoder_default_C_is_one(self):
        from iblnm.analysis import Decoder
        mat, labels, subjects = _make_separable_data()
        decoder = Decoder(mat, labels, subjects, penalty='l1').fit()
        assert decoder.best_C_ == 1.0

    def test_decoder_searches_C_grid_in_fit_and_every_shuffle(self, monkeypatch):
        import sklearn.linear_model
        searched = []

        class RecordingCV(sklearn.linear_model.LogisticRegressionCV):
            def fit(self, X, y):
                searched.append(list(self.Cs))
                return super().fit(X, y)

        monkeypatch.setattr(sklearn.linear_model, 'LogisticRegressionCV', RecordingCV)
        _, _, units = _make_unit_data(signal=0.0)
        _null_decoder(signal=0.0, n_permutations=3, C=[0.01, 100.0])
        assert len(searched) == 4 * units.nunique()
        assert all(grid == [0.01, 100.0] for grid in searched)

    def test_unique_contribution_uses_best_C(self):
        """unique_contribution should use best_C_ from fit, not retune."""
        from iblnm.analysis import Decoder
        mat, labels, subjects = _make_separable_data()
        decoder = Decoder(mat, labels, subjects, penalty='l1')
        decoder.fit()
        decoder.unique_contribution()
        # full_accuracy in contributions should match decoder.accuracy
        # (same C used, same data)
        assert decoder.contributions['full_accuracy'].iloc[0] == decoder.accuracy

    def test_default_C_is_fixed_at_one(self):
        from iblnm.analysis import decode_labels
        mat, labels, subjects = _make_separable_data()
        result = decode_labels(mat, labels, subjects, penalty='l1')
        assert result['best_C'] == 1.0

    def test_float_C_is_used_as_given(self):
        from iblnm.analysis import decode_labels
        mat, labels, subjects = _make_separable_data()
        result = decode_labels(mat, labels, subjects, penalty='l1', C=0.3)
        assert result['best_C'] == 0.3

    def test_sequence_C_is_searched(self):
        from iblnm.analysis import decode_labels
        mat, labels, subjects = _make_separable_data()
        result = decode_labels(mat, labels, subjects, penalty='l1', C=[0.01, 100.0])
        assert result['best_C'] in [0.01, 100.0]

    def test_repeated_tuned_decodes_are_identical(self):
        """saga shuffles its updates; the solver seed makes a rerun exact."""
        from iblnm.analysis import decode_labels
        mat, labels, groups = _planted_means_data()
        runs = [decode_labels(mat, labels, groups, penalty='l2', C=None)
                for _ in range(5)]
        assert len({run['best_C'] for run in runs}) == 1
        for run in runs[1:]:
            pd.testing.assert_frame_equal(run['coefficients'],
                                          runs[0]['coefficients'])

    def test_none_C_searches_default_grid(self, monkeypatch):
        import sklearn.linear_model
        from iblnm.analysis import DECODER_C_GRID, decode_labels
        searched = []

        class RecordingCV(sklearn.linear_model.LogisticRegressionCV):
            def fit(self, X, y):
                searched.append(self.Cs)
                return super().fit(X, y)

        monkeypatch.setattr(sklearn.linear_model, 'LogisticRegressionCV', RecordingCV)
        mat, labels, groups = _planted_means_data()
        decode_labels(mat, labels, groups, penalty='l2', C=None)
        assert searched
        for grid in searched:
            np.testing.assert_array_equal(grid, DECODER_C_GRID)


class TestLeaveOneSubjectOutGrouping:
    """LOSO groups by subject to prevent information leakage."""

    def test_subject_grouping_holds_out_all_targets(self):
        """Holding out s0 removes all of s0's recordings (both A and B).

        s0 is the only subject with class B data. With leave-one-subject-out,
        holding out s0 removes all class B from training → fold skipped,
        n_valid = 2 (only s1 and s2 get predictions).
        """
        from iblnm.analysis import decode_labels
        # 4 recordings: class A = [s0, s1, s2], class B = [s0]
        n_feat = 3
        data = np.zeros((4, n_feat))
        data[:3, 0] = 5.0   # class A
        data[3:, 1] = 5.0   # class B
        index = pd.MultiIndex.from_tuples(
            [(f'e{i}', f'r{i}') for i in range(4)],
            names=['eid', 'target_NM'],
        )
        mat = pd.DataFrame(data, index=index, columns=[f'f{i}' for i in range(n_feat)])
        labels = pd.Series(['A', 'A', 'A', 'B'], index=index)
        subjects = pd.Series(['s0', 's1', 's2', 's0'], index=index)

        result = decode_labels(mat, labels, subjects, penalty='l1')

        # With leave-one-subject-out: s0 fold removes both s0-A and s0-B →
        # no class B in training → fold skipped. n_valid = 2 (s1, s2).
        assert result['n_valid'] == 2


class TestMeanSimilarityByTarget:

    def _make_sim_and_labels(self):
        """4 recordings: 2×A, 2×B with known pairwise similarities."""
        from iblnm.analysis import cosine_similarity_matrix
        # A recordings are [1,0], B recordings are [0,1] → orthogonal
        index = pd.MultiIndex.from_tuples(
            [('e0', 'A'), ('e1', 'A'), ('e2', 'B'), ('e3', 'B')],
            names=['eid', 'target_NM'],
        )
        df = pd.DataFrame(
            [[1, 0], [1, 0.1], [0, 1], [0.1, 1]],
            index=index, columns=['f0', 'f1'],
        )
        sim = cosine_similarity_matrix(df)
        labels = pd.Series(['A', 'A', 'B', 'B'], index=sim.index)
        return sim, labels

    def test_returns_square_dataframe(self):
        from iblnm.analysis import mean_similarity_by_target
        sim, labels = self._make_sim_and_labels()
        result = mean_similarity_by_target(sim, labels)
        assert result.shape == (2, 2)
        assert list(result.index) == ['A', 'B']
        assert list(result.columns) == ['A', 'B']

    def test_symmetric(self):
        from iblnm.analysis import mean_similarity_by_target
        sim, labels = self._make_sim_and_labels()
        result = mean_similarity_by_target(sim, labels)
        np.testing.assert_allclose(result.values, result.values.T, atol=1e-10)

    def test_within_greater_than_between(self):
        """Within-target similarity should exceed between-target."""
        from iblnm.analysis import mean_similarity_by_target
        sim, labels = self._make_sim_and_labels()
        result = mean_similarity_by_target(sim, labels)
        assert result.loc['A', 'A'] > result.loc['A', 'B']
        assert result.loc['B', 'B'] > result.loc['A', 'B']

    def test_single_recording_per_target_gives_nan_diagonal(self):
        """One recording per target → no within-target pairs → NaN on diagonal."""
        from iblnm.analysis import mean_similarity_by_target, cosine_similarity_matrix
        index = pd.MultiIndex.from_tuples(
            [('e0', 'A'), ('e1', 'B')], names=['eid', 'target_NM'],
        )
        df = pd.DataFrame([[1, 0], [0, 1]], index=index, columns=['f0', 'f1'])
        sim = cosine_similarity_matrix(df)
        labels = pd.Series(['A', 'B'], index=sim.index)
        result = mean_similarity_by_target(sim, labels)
        assert np.isnan(result.loc['A', 'A'])
        assert np.isnan(result.loc['B', 'B'])

    def test_loso_excludes_same_subject_pairs(self):
        """With subjects, same-subject pairs are excluded."""
        from iblnm.analysis import mean_similarity_by_target, cosine_similarity_matrix
        # 4 recordings, 2 subjects, 2 targets
        # s0 has one A and one B, s1 has one A and one B
        index = pd.MultiIndex.from_tuples(
            [('e0', 'A'), ('e1', 'A'), ('e2', 'B'), ('e3', 'B')],
            names=['eid', 'target_NM'],
        )
        df = pd.DataFrame(
            [[1, 0], [1, 0.1], [0, 1], [0.1, 1]],
            index=index, columns=['f0', 'f1'],
        )
        sim = cosine_similarity_matrix(df)
        labels = pd.Series(['A', 'A', 'B', 'B'], index=sim.index)
        subjects = pd.Series(['s0', 's1', 's0', 's1'], index=sim.index)

        full = mean_similarity_by_target(sim, labels)
        loso = mean_similarity_by_target(sim, labels, subjects=subjects)

        # Within-target: full uses 1 pair (e0-e1), loso also uses 1 pair
        # (e0-e1 are different subjects) → same for A-A
        # Between-target: full uses all 4 pairs, loso excludes
        # (e0,e2)=same subject and (e1,e3)=same subject → only 2 cross-subject pairs
        # The cross-subject between pairs (e0,e3) and (e1,e2) should differ
        # from the full set
        assert not np.isclose(full.loc['A', 'B'], loso.loc['A', 'B'])

    def test_loso_all_same_subject_gives_nan(self):
        """If all recordings of a target pair share a subject, result is NaN."""
        from iblnm.analysis import mean_similarity_by_target, cosine_similarity_matrix
        index = pd.MultiIndex.from_tuples(
            [('e0', 'A'), ('e1', 'B')], names=['eid', 'target_NM'],
        )
        df = pd.DataFrame([[1, 0], [0, 1]], index=index, columns=['f0', 'f1'])
        sim = cosine_similarity_matrix(df)
        labels = pd.Series(['A', 'B'], index=sim.index)
        subjects = pd.Series(['s0', 's0'], index=sim.index)
        result = mean_similarity_by_target(sim, labels, subjects=subjects)
        # Only between pair is (e0, e1) which are same subject → excluded → NaN
        assert np.isnan(result.loc['A', 'B'])

    def test_loso_symmetric(self):
        from iblnm.analysis import mean_similarity_by_target, cosine_similarity_matrix
        index = pd.MultiIndex.from_tuples(
            [('e0', 'A'), ('e1', 'A'), ('e2', 'B'), ('e3', 'B')],
            names=['eid', 'target_NM'],
        )
        df = pd.DataFrame(
            [[1, 0], [1, 0.1], [0, 1], [0.1, 1]],
            index=index, columns=['f0', 'f1'],
        )
        sim = cosine_similarity_matrix(df)
        labels = pd.Series(['A', 'A', 'B', 'B'], index=sim.index)
        subjects = pd.Series(['s0', 's1', 's0', 's1'], index=sim.index)
        result = mean_similarity_by_target(sim, labels, subjects=subjects)
        np.testing.assert_allclose(result.values, result.values.T, atol=1e-10)


# =============================================================================
# LMM Tests
# =============================================================================


def _make_lmm_data(n_per_cell=20, seed=42):
    """Synthetic trial data with known contrast effect for LMM testing.

    3 subjects, 2 sides, 2 rewards, 5 contrasts. Response has a known
    linear relationship with log(contrast).
    """
    rng = np.random.default_rng(seed)
    subjects = ['s0', 's1', 's2']
    sides = ['contra', 'ipsi']
    rewards = [1, -1]
    contrasts = [0.0, 0.0625, 0.125, 0.25, 1.0]

    rows = []
    for subj in subjects:
        subj_intercept = rng.normal(0, 0.3)
        for side in sides:
            for reward in rewards:
                for contrast in contrasts:
                    for _ in range(n_per_cell):
                        log_c = contrast_transform(contrast)
                        response = (
                            1.0                              # intercept
                            + 0.5 * log_c                    # contrast effect
                            + 0.3 * (1 if side == 'ipsi' else 0)  # side effect
                            + 0.2 * (1 if reward == 1 else 0)     # reward effect
                            + subj_intercept
                            + rng.normal(0, 0.5)
                        )
                        rows.append({
                            'contrast': contrast,
                            'side': side,
                            'feedbackType': reward,
                            'subject': subj,
                            'response': response,
                        })
    return pd.DataFrame(rows)


# =============================================================================


class TestFitCCA:

    def test_perfect_correlation(self):
        """When Y is a linear function of X, canonical correlation should be ~1."""
        from iblnm.analysis import fit_cca
        rng = np.random.default_rng(42)
        n, k, p = 50, 5, 2
        X = pd.DataFrame(rng.standard_normal((n, k)), columns=[f'x{i}' for i in range(k)])
        W = rng.standard_normal((2, p))
        Y = pd.DataFrame(X.iloc[:, :2].values @ W + 0.01 * rng.standard_normal((n, p)),
                          columns=[f'y{i}' for i in range(p)])
        result = fit_cca(X, Y)
        assert result.correlations[0] > 0.95

    def test_returns_cca_result(self):
        from iblnm.analysis import fit_cca, CCAResult
        rng = np.random.default_rng(0)
        n, k, p = 30, 4, 2
        X = pd.DataFrame(rng.standard_normal((n, k)), columns=[f'x{i}' for i in range(k)])
        Y = pd.DataFrame(rng.standard_normal((n, p)), columns=[f'y{i}' for i in range(p)])
        result = fit_cca(X, Y)
        assert isinstance(result, CCAResult)

    def test_result_shapes(self):
        from iblnm.analysis import fit_cca
        rng = np.random.default_rng(0)
        n, k, p = 40, 6, 3
        X = pd.DataFrame(rng.standard_normal((n, k)), columns=[f'x{i}' for i in range(k)])
        Y = pd.DataFrame(rng.standard_normal((n, p)), columns=[f'y{i}' for i in range(p)])
        result = fit_cca(X, Y, n_components=2)
        assert result.x_weights.shape == (k, 2)
        assert result.y_weights.shape == (p, 2)
        assert result.x_scores.shape == (n, 2)
        assert result.y_scores.shape == (n, 2)
        assert result.correlations.shape == (2,)

    def test_weight_column_names_preserved(self):
        from iblnm.analysis import fit_cca
        rng = np.random.default_rng(0)
        X = pd.DataFrame(rng.standard_normal((20, 3)),
                          columns=['stim_c0_contra', 'stim_c25_ipsi', 'fb_correct'])
        Y = pd.DataFrame(rng.standard_normal((20, 2)),
                          columns=['threshold', 'bias'])
        result = fit_cca(X, Y)
        assert list(result.x_weights.index) == ['stim_c0_contra', 'stim_c25_ipsi', 'fb_correct']
        assert list(result.y_weights.index) == ['threshold', 'bias']

    def test_n_components_capped(self):
        """n_components should not exceed min(K, P, n)."""
        from iblnm.analysis import fit_cca
        rng = np.random.default_rng(0)
        X = pd.DataFrame(rng.standard_normal((20, 10)), columns=[f'x{i}' for i in range(10)])
        Y = pd.DataFrame(rng.standard_normal((20, 2)), columns=['y0', 'y1'])
        result = fit_cca(X, Y, n_components=5)
        assert result.correlations.shape == (2,)

    def test_no_permutation_by_default(self):
        from iblnm.analysis import fit_cca
        rng = np.random.default_rng(0)
        X = pd.DataFrame(rng.standard_normal((20, 3)), columns=[f'x{i}' for i in range(3)])
        Y = pd.DataFrame(rng.standard_normal((20, 2)), columns=[f'y{i}' for i in range(2)])
        result = fit_cca(X, Y)
        assert result.p_values is None

    def test_drops_nan_rows(self):
        from iblnm.analysis import fit_cca
        rng = np.random.default_rng(0)
        X = pd.DataFrame(rng.standard_normal((22, 3)), columns=[f'x{i}' for i in range(3)])
        Y = pd.DataFrame(rng.standard_normal((22, 2)), columns=[f'y{i}' for i in range(2)])
        X.iloc[0, 0] = np.nan
        Y.iloc[1, 1] = np.nan
        result = fit_cca(X, Y)
        assert result.n_recordings == 20

    def test_too_few_recordings_raises(self):
        from iblnm.analysis import fit_cca
        X = pd.DataFrame({'x0': [1.0, 2.0]})
        Y = pd.DataFrame({'y0': [3.0, 4.0]})
        with pytest.raises(ValueError, match='at least 3'):
            fit_cca(X, Y)

    def test_constant_y_column_dropped(self):
        """A constant Y column should be dropped, not crash."""
        from iblnm.analysis import fit_cca
        rng = np.random.default_rng(0)
        n = 30
        X = pd.DataFrame(rng.standard_normal((n, 4)), columns=[f'x{i}' for i in range(4)])
        Y = pd.DataFrame({
            'varying': rng.standard_normal(n),
            'constant': np.ones(n),
        })
        result = fit_cca(X, Y)
        assert result.y_weights.shape[0] == 1  # constant column removed
        assert result.correlations.shape == (1,)

    def test_variance_explained_populated(self):
        """fit_cca reports per-variate variance extracted for both blocks."""
        from iblnm.analysis import fit_cca
        rng = np.random.default_rng(0)
        n, k, p = 40, 6, 3
        X = pd.DataFrame(rng.standard_normal((n, k)),
                         columns=[f'x{i}' for i in range(k)])
        Y = pd.DataFrame(rng.standard_normal((n, p)),
                         columns=[f'y{i}' for i in range(p)])
        result = fit_cca(X, Y, n_components=2)
        assert result.x_variance_explained.shape == (2,)
        assert result.y_variance_explained.shape == (2,)
        assert np.all((result.x_variance_explained >= 0)
                      & (result.x_variance_explained <= 1))
        assert np.all((result.y_variance_explained >= 0)
                      & (result.y_variance_explained <= 1))


class TestCCAVarianceExtracted:

    def test_score_equals_feature_block(self):
        """All features equal (up to scale) to the variate -> full extraction."""
        from iblnm.analysis import cca_variance_extracted
        rng = np.random.default_rng(1)
        score = rng.standard_normal((50, 1))
        data = np.column_stack([score[:, 0], 2 * score[:, 0], -3 * score[:, 0]])
        ve = cca_variance_extracted(data, score)
        assert ve.shape == (1,)
        assert np.isclose(ve[0], 1.0)

    def test_orthogonal_score(self):
        """A variate uncorrelated with every feature extracts ~0 variance."""
        from iblnm.analysis import cca_variance_extracted
        rng = np.random.default_rng(2)
        n = 200
        data = rng.standard_normal((n, 4))
        score = rng.standard_normal((n, 1))
        ve = cca_variance_extracted(data, score)
        assert ve[0] < 0.05

    def test_constant_feature_contributes_zero(self):
        """A constant feature has no shared variance and is not a div-by-zero."""
        from iblnm.analysis import cca_variance_extracted
        rng = np.random.default_rng(3)
        score = rng.standard_normal((30, 1))
        data = np.column_stack([score[:, 0], np.ones(30)])
        ve = cca_variance_extracted(data, score)
        # feature 0 loads 1.0, constant feature loads 0 -> mean of [1, 0]
        assert np.isclose(ve[0], 0.5)


class TestCCAPermutation:

    def test_permutation_returns_p_values(self):
        from iblnm.analysis import fit_cca
        rng = np.random.default_rng(42)
        n, k, p = 50, 5, 2
        X = pd.DataFrame(rng.standard_normal((n, k)), columns=[f'x{i}' for i in range(k)])
        Y = pd.DataFrame(rng.standard_normal((n, p)), columns=[f'y{i}' for i in range(p)])
        result = fit_cca(X, Y, n_permutations=100, seed=0)
        assert result.p_values is not None
        assert result.p_values.shape == result.correlations.shape
        assert result.n_permutations == 100

    def test_random_data_not_significant(self):
        """Uncorrelated X and Y should yield p > 0.05 for all components."""
        from iblnm.analysis import fit_cca
        rng = np.random.default_rng(42)
        n = 80
        X = pd.DataFrame(rng.standard_normal((n, 5)), columns=[f'x{i}' for i in range(5)])
        Y = pd.DataFrame(rng.standard_normal((n, 3)), columns=[f'y{i}' for i in range(3)])
        result = fit_cca(X, Y, n_permutations=200, seed=0)
        assert all(p > 0.01 for p in result.p_values)

    def test_correlated_data_significant(self):
        """Strongly correlated X and Y should yield p < 0.05 for first component."""
        from iblnm.analysis import fit_cca
        rng = np.random.default_rng(42)
        n = 80
        X = pd.DataFrame(rng.standard_normal((n, 5)), columns=[f'x{i}' for i in range(5)])
        Y = pd.DataFrame(X.iloc[:, :2].values + 0.1 * rng.standard_normal((n, 2)),
                          columns=['y0', 'y1'])
        result = fit_cca(X, Y, n_permutations=200, seed=0)
        assert result.p_values[0] < 0.05

    @staticmethod
    def _grouped_cells(within, seed=0):
        """12 mice × 2 fibers × 3 states, each block with random mouse means.
        If ``within``, Y tracks X within mice; otherwise Y is independent of
        X within mice and shares X's mouse means instead."""
        rng = np.random.default_rng(seed)
        n_mice, n_fibers, n_states = 12, 2, 3
        groups = np.repeat(np.arange(n_mice), n_fibers * n_states)
        units = np.repeat(np.arange(n_mice * n_fibers), n_states)
        levels = np.tile(np.arange(n_states), n_mice * n_fibers)
        offset = rng.standard_normal((n_mice, 2))[groups]
        x_within = rng.standard_normal((len(groups), 2))
        y_within = x_within if within else rng.standard_normal((len(groups), 2))
        X = pd.DataFrame(offset + x_within, columns=['x0', 'x1'])
        Y = pd.DataFrame(rng.standard_normal((n_mice, 2))[groups]
                         + y_within + 0.3 * rng.standard_normal((len(groups), 2)),
                         columns=['y0', 'y1'])
        if not within:
            Y += offset
        return X, Y, partial(within_group_permutation, units, groups, levels)

    def test_within_group_permutation_detects_within_group_coupling(self):
        """Y tracks X within mice, mouse means of Y random: significant."""
        from iblnm.analysis import fit_cca
        X, Y, permute = self._grouped_cells(within=True)
        result = fit_cca(X, Y, n_components=1, n_permutations=200,
                         permute=permute, seed=0)
        assert result.p_values[0] < 0.05

    def test_within_group_permutation_ignores_between_group_coupling(self):
        """X and Y share only mouse offsets: a full shuffle calls it
        significant, the within-mouse permutation does not."""
        from iblnm.analysis import fit_cca
        X, Y, permute = self._grouped_cells(within=False)
        full = fit_cca(X, Y, n_components=1, n_permutations=200, seed=0)
        grouped = fit_cca(X, Y, n_components=1, n_permutations=200,
                          permute=permute, seed=0)
        assert full.p_values[0] < 0.05
        assert grouped.p_values[0] > 0.01

    def test_reproducible_with_seed(self):
        from iblnm.analysis import fit_cca
        rng = np.random.default_rng(42)
        X = pd.DataFrame(rng.standard_normal((30, 3)), columns=[f'x{i}' for i in range(3)])
        Y = pd.DataFrame(rng.standard_normal((30, 2)), columns=[f'y{i}' for i in range(2)])
        r1 = fit_cca(X, Y, n_permutations=50, seed=99)
        r2 = fit_cca(X, Y, n_permutations=50, seed=99)
        np.testing.assert_array_equal(r1.p_values, r2.p_values)


class TestWithinGroupPermutation:
    """Rows are (unit, level) cells; a draw reassigns levels within groups."""

    # mouse m1 has fibers a and b, both with states 0-2; fiber c of mouse m2
    # has states 0 and 1, fiber d of m2 lacks state 1
    UNITS = np.array(['a', 'a', 'a', 'b', 'b', 'b', 'c', 'c', 'c', 'd', 'd'])
    GROUPS = np.array(['m1'] * 6 + ['m2'] * 5)
    LEVELS = np.array([0, 1, 2, 2, 0, 1, 0, 1, 2, 0, 2])

    def _draw(self, seed):
        return within_group_permutation(
            self.UNITS, self.GROUPS, self.LEVELS, np.random.default_rng(seed))

    def test_output_is_permutation_within_units(self):
        for seed in range(20):
            idx = self._draw(seed)
            np.testing.assert_array_equal(np.sort(idx), np.arange(len(self.UNITS)))
            np.testing.assert_array_equal(self.UNITS[idx], self.UNITS)

    def test_units_of_a_group_share_the_level_mapping(self):
        for seed in range(20):
            mapped = self.LEVELS[self._draw(seed)]
            a = dict(zip(self.LEVELS[:3], mapped[:3]))
            b = dict(zip(self.LEVELS[3:6], mapped[3:6]))
            assert a == b

    def test_unit_missing_a_level_maps_among_its_own(self):
        draws = [self.LEVELS[self._draw(seed)][9:] for seed in range(20)]
        assert all(set(d) == {0, 2} for d in draws)
        assert any(d[0] == 2 for d in draws)

    def test_same_seed_same_output(self):
        np.testing.assert_array_equal(self._draw(3), self._draw(3))


# =============================================================================
# fit_cca scale parameter
# =============================================================================


class TestFitCCAScale:

    def test_scale_false_skips_standardization(self):
        """Pre-scaled data with scale=False gives same result as scale=True."""
        from iblnm.analysis import fit_cca
        from sklearn.preprocessing import StandardScaler
        rng = np.random.default_rng(42)
        n, k, p = 50, 5, 2
        X = pd.DataFrame(rng.standard_normal((n, k)),
                          columns=[f'x{i}' for i in range(k)])
        W = rng.standard_normal((2, p))
        Y = pd.DataFrame(
            X.iloc[:, :2].values @ W + 0.01 * rng.standard_normal((n, p)),
            columns=[f'y{i}' for i in range(p)])
        r1 = fit_cca(X, Y, scale=True)
        Xz = pd.DataFrame(StandardScaler().fit_transform(X),
                           columns=X.columns, index=X.index)
        Yz = pd.DataFrame(StandardScaler().fit_transform(Y),
                           columns=Y.columns, index=Y.index)
        r2 = fit_cca(Xz, Yz, scale=False)
        np.testing.assert_allclose(
            abs(r1.correlations[0]), abs(r2.correlations[0]), atol=0.01)

    def test_scale_true_is_default(self):
        """Default behavior unchanged — scale=True."""
        from iblnm.analysis import fit_cca
        import inspect
        sig = inspect.signature(fit_cca)
        assert sig.parameters['scale'].default is True


class TestAlignCCASigns:

    def _make_results(self):
        from iblnm.analysis import fit_cca
        from sklearn.preprocessing import StandardScaler
        rng = np.random.default_rng(42)
        n, k, p = 50, 6, 4
        X = pd.DataFrame(rng.standard_normal((n, k)),
                          columns=[f'x{i}' for i in range(k)])
        W = rng.standard_normal((2, p))
        Y = pd.DataFrame(
            X.iloc[:, :2].values @ W + 0.1 * rng.standard_normal((n, p)),
            columns=[f'y{i}' for i in range(p)])
        Xz = pd.DataFrame(StandardScaler().fit_transform(X),
                           columns=X.columns)
        Yz = pd.DataFrame(StandardScaler().fit_transform(Y),
                           columns=Y.columns)
        return fit_cca(Xz, Yz, scale=False)

    def test_flipped_result_gets_aligned(self):
        from iblnm.analysis import align_cca_signs
        result = self._make_results()
        # Create a flipped copy
        from iblnm.analysis import CCAResult
        flipped = CCAResult(
            x_weights=-result.x_weights.copy(),
            y_weights=-result.y_weights.copy(),
            x_scores=-result.x_scores.copy(),
            y_scores=-result.y_scores.copy(),
            correlations=result.correlations.copy(),
            p_values=result.p_values,
            n_recordings=result.n_recordings,
            n_permutations=result.n_permutations,
        )
        results = {'A': result, 'B': flipped}
        aligned = align_cca_signs(results, reference='A')
        # After alignment, neural weights should point same direction
        cos = np.dot(
            aligned['A'].x_weights['CC1'].values,
            aligned['B'].x_weights['CC1'].values,
        )
        assert cos > 0

    def test_already_aligned_unchanged(self):
        from iblnm.analysis import align_cca_signs
        result = self._make_results()
        results = {'A': result, 'B': result}
        aligned = align_cca_signs(results, reference='A')
        np.testing.assert_array_equal(
            aligned['A'].x_weights.values, result.x_weights.values)
        np.testing.assert_array_equal(
            aligned['B'].x_weights.values, result.x_weights.values)

    def test_default_reference_is_first_sorted(self):
        from iblnm.analysis import align_cca_signs
        result = self._make_results()
        results = {'Z': result, 'A': result}
        aligned = align_cca_signs(results)
        assert list(aligned.keys()) == ['Z', 'A']


class TestComputeRecordingProjection:
    """Tests for compute_recording_projection."""

    from datetime import date

    def test_basic_projection(self):
        from iblnm.analysis import compute_recording_projection
        from datetime import date

        n_ready = {'VTA-DA': 3, 'SNc-DA': 5}
        n_total = {'VTA-DA': 10, 'SNc-DA': 10}
        result = compute_recording_projection(
            n_ready, n_total, target_n=5,
            deadline=date(2026, 7, 31), capacity_per_day=16,
            today=date(2026, 3, 31),
        )
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 2
        assert set(result.columns) >= {
            'target_NM', 'n_analysis_ready', 'n_total', 'yield_rate',
            'shortfall', 'effective_sessions_needed', 'recording_days_needed',
        }
        # VTA-DA: yield=0.3, shortfall=2, effective=ceil(2/0.3)=7
        vta = result.set_index('target_NM').loc['VTA-DA']
        assert vta['yield_rate'] == 0.3
        assert vta['shortfall'] == 2
        assert vta['effective_sessions_needed'] == 7
        # SNc-DA: already at target, no additional sessions needed
        snc = result.set_index('target_NM').loc['SNc-DA']
        assert snc['shortfall'] == 0
        assert snc['effective_sessions_needed'] == 0

    def test_zero_yield_returns_inf(self):
        from iblnm.analysis import compute_recording_projection
        from datetime import date

        n_ready = {'VTA-DA': 0}
        n_total = {'VTA-DA': 5}
        result = compute_recording_projection(
            n_ready, n_total, target_n=5,
            deadline=date(2026, 7, 31), capacity_per_day=16,
            today=date(2026, 3, 31),
        )
        vta = result.set_index('target_NM').loc['VTA-DA']
        assert vta['yield_rate'] == 0.0
        assert np.isinf(vta['effective_sessions_needed'])
        assert np.isinf(vta['recording_days_needed'])

    def test_no_recordings_yet(self):
        """Target with zero total recordings gets NaN yield."""
        from iblnm.analysis import compute_recording_projection
        from datetime import date

        n_ready = {'VTA-DA': 0}
        n_total = {'VTA-DA': 0}
        result = compute_recording_projection(
            n_ready, n_total, target_n=5,
            deadline=date(2026, 7, 31), capacity_per_day=16,
            today=date(2026, 3, 31),
        )
        vta = result.set_index('target_NM').loc['VTA-DA']
        assert np.isnan(vta['yield_rate'])

    def test_recording_days_uses_capacity(self):
        """Total effective sessions divided by capacity_per_day."""
        from iblnm.analysis import compute_recording_projection
        from datetime import date

        # 2 targets, each needs 10 effective sessions = 20 total, at 16/day = 2 days
        n_ready = {'A': 0, 'B': 0}
        n_total = {'A': 10, 'B': 10}
        result = compute_recording_projection(
            n_ready, n_total, target_n=5,
            deadline=date(2026, 7, 31), capacity_per_day=16,
            today=date(2026, 3, 31),
        )
        total_effective = result['effective_sessions_needed'].sum()
        total_days = result['recording_days_needed'].sum()
        assert total_days == np.ceil(total_effective / 16)

    def test_days_available(self):
        from iblnm.analysis import compute_recording_projection
        from datetime import date

        result = compute_recording_projection(
            {'A': 3}, {'A': 10}, target_n=5,
            deadline=date(2026, 7, 31), capacity_per_day=16,
            today=date(2026, 3, 31),
        )
        # 122 days from March 31 to July 31
        assert result['days_available'].iloc[0] == 122


class TestAnovaRM:
    """Tests for anova_rm."""

    @staticmethod
    def _balanced_df(n_subjects=4, seed=42):
        """Fully balanced subject × contrast × side × feedback dataset."""
        rng = np.random.default_rng(seed)
        rows = []
        for subj in range(n_subjects):
            for contrast in [0.0, 0.25, 1.0]:
                for side in ['contra', 'ipsi']:
                    for fb in [1, -1]:
                        rows.append({
                            'subject': f's{subj}',
                            'contrast': contrast,
                            'side': side,
                            'feedbackType': fb,
                            'response': rng.normal(0, 1),
                        })
        return pd.DataFrame(rows)

    def test_returns_dataframe(self):
        from iblnm.analysis import anova_rm
        df = self._balanced_df()
        result = anova_rm(df, 'response', 'subject',
                          ['contrast', 'side', 'feedbackType'])
        assert isinstance(result, pd.DataFrame)

    def test_has_expected_columns(self):
        from iblnm.analysis import anova_rm
        df = self._balanced_df()
        result = anova_rm(df, 'response', 'subject',
                          ['contrast', 'side', 'feedbackType'])
        for col in ['Source', 'F', 'Num DF', 'Den DF', 'Pr(>F)',
                    'n_subjects', 'n_subjects_dropped']:
            assert col in result.columns, f"Missing column: {col}"

    def test_all_main_effects_and_interactions(self):
        """3 factors → 7 terms (3 main + 3 two-way + 1 three-way)."""
        from iblnm.analysis import anova_rm
        df = self._balanced_df()
        result = anova_rm(df, 'response', 'subject',
                          ['contrast', 'side', 'feedbackType'])
        assert len(result) == 7

    def test_balanced_data_keeps_every_subject(self):
        from iblnm.analysis import anova_rm
        df = self._balanced_df(n_subjects=4)
        result = anova_rm(df, 'response', 'subject',
                          ['contrast', 'side', 'feedbackType'])
        assert (result['n_subjects'] == 4).all()
        assert (result['n_subjects_dropped'] == 0).all()

    def test_raises_when_fewer_than_two_complete_subjects(self):
        """Two of three subjects incomplete leaves one — no test to run."""
        from iblnm.analysis import anova_rm
        df = self._balanced_df(n_subjects=3)
        incomplete = (
            df['subject'].isin(['s0', 's1']) & (df['contrast'] == 1.0)
        )
        with pytest.raises(ValueError):
            anova_rm(df[~incomplete], 'response', 'subject',
                     ['contrast', 'side', 'feedbackType'])

    def test_drops_incomplete_subject(self):
        """A subject missing one cell is dropped; the rest are fitted."""
        from iblnm.analysis import anova_rm
        df = self._balanced_df()
        # Remove s0's contra/correct/1.0 row → s0 is incomplete
        mask = (
            (df['subject'] == 's0') &
            (df['side'] == 'contra') &
            (df['feedbackType'] == 1) &
            (df['contrast'] == 1.0)
        )
        result = anova_rm(df[~mask], 'response', 'subject',
                          ['contrast', 'side', 'feedbackType'])
        assert (result['n_subjects'] == 3).all()
        assert (result['n_subjects_dropped'] == 1).all()
        # Identical to fitting the three complete subjects directly
        complete = anova_rm(df[df['subject'] != 's0'], 'response', 'subject',
                            ['contrast', 'side', 'feedbackType'])
        assert np.allclose(result['F'], complete['F'])

    def test_single_factor(self):
        """Works with a single within-subject factor."""
        from iblnm.analysis import anova_rm
        rng = np.random.default_rng(0)
        rows = []
        for subj in ['a', 'b', 'c']:
            for level in ['x', 'y', 'z']:
                rows.append({'sub': subj, 'cond': level,
                             'dv': rng.normal()})
        df = pd.DataFrame(rows)
        result = anova_rm(df, 'dv', 'sub', ['cond'])
        assert len(result) == 1  # one main effect
        assert result['Source'].iloc[0] == 'cond'

    def test_p_values_in_range(self):
        from iblnm.analysis import anova_rm
        df = self._balanced_df()
        result = anova_rm(df, 'response', 'subject',
                          ['contrast', 'side', 'feedbackType'])
        assert (result['Pr(>F)'] >= 0).all()
        assert (result['Pr(>F)'] <= 1).all()


# =============================================================================
# kruskal_wallis_groups
# =============================================================================

class TestKruskalWallisGroups:

    def test_matches_scipy_directly(self):
        from iblnm.analysis import kruskal_wallis_groups
        from scipy.stats import kruskal
        rng = np.random.default_rng(0)
        df = pd.DataFrame({
            'group': ['A'] * 30 + ['B'] * 30 + ['C'] * 30,
            'value': np.concatenate([
                rng.normal(0, 1, 30),
                rng.normal(2, 1, 30),
                rng.normal(0, 1, 30),
            ]),
        })
        H, p, groups = kruskal_wallis_groups(df, 'group', 'value')
        H_expected, p_expected = kruskal(groups['A'], groups['B'], groups['C'])
        assert np.isclose(H, H_expected)
        assert np.isclose(p, p_expected)

    def test_returns_groups_dict(self):
        from iblnm.analysis import kruskal_wallis_groups
        df = pd.DataFrame({
            'g': ['x', 'x', 'y', 'y'],
            'v': [1.0, 2.0, 3.0, 4.0],
        })
        _, _, groups = kruskal_wallis_groups(df, 'g', 'v')
        assert set(groups.keys()) == {'x', 'y'}
        assert list(groups['x']) == [1.0, 2.0]

    def test_single_group_returns_nan(self):
        from iblnm.analysis import kruskal_wallis_groups
        df = pd.DataFrame({'g': ['a', 'a'], 'v': [1.0, 2.0]})
        H, p, groups = kruskal_wallis_groups(df, 'g', 'v')
        assert np.isnan(H)
        assert np.isnan(p)

    def test_drops_nan_values(self):
        from iblnm.analysis import kruskal_wallis_groups
        df = pd.DataFrame({
            'g': ['a', 'a', 'b', 'b', 'b'],
            'v': [1.0, np.nan, 3.0, 4.0, np.nan],
        })
        _, _, groups = kruskal_wallis_groups(df, 'g', 'v')
        assert len(groups['a']) == 1
        assert len(groups['b']) == 2


# =============================================================================
# pairwise_mannwhitney
# =============================================================================

class TestPairwiseMannwhitney:

    def test_bonferroni_correction(self):
        from iblnm.analysis import pairwise_mannwhitney
        from scipy.stats import mannwhitneyu
        rng = np.random.default_rng(42)
        groups = {
            'A': rng.normal(0, 1, 20),
            'B': rng.normal(3, 1, 20),
            'C': rng.normal(0, 1, 20),
        }
        results = pairwise_mannwhitney(groups)
        # 3 pairs: A-B, A-C, B-C
        assert len(results) == 3
        # Check Bonferroni: p_corrected = min(p_raw * 3, 1.0)
        for ga, gb, U, p_corr in results:
            _, p_raw = mannwhitneyu(groups[ga], groups[gb],
                                    alternative='two-sided')
            assert np.isclose(p_corr, min(p_raw * 3, 1.0))

    def test_p_capped_at_one(self):
        from iblnm.analysis import pairwise_mannwhitney
        # Two identical groups — p_raw ~ 1.0, corrected should not exceed 1.0
        groups = {'A': np.ones(10), 'B': np.ones(10) + 1e-12}
        results = pairwise_mannwhitney(groups)
        for _, _, _, p_corr in results:
            assert p_corr <= 1.0

    def test_two_groups_no_correction_inflation(self):
        from iblnm.analysis import pairwise_mannwhitney
        from scipy.stats import mannwhitneyu
        rng = np.random.default_rng(0)
        groups = {'X': rng.normal(0, 1, 30), 'Y': rng.normal(0, 1, 30)}
        results = pairwise_mannwhitney(groups)
        assert len(results) == 1
        # With 1 comparison, correction factor is 1
        _, p_raw = mannwhitneyu(groups['X'], groups['Y'],
                                alternative='two-sided')
        assert np.isclose(results[0][3], p_raw)


# =============================================================================
# Movement Encoding LMM
# =============================================================================

def _make_movement_lmm_df(n_per_cell=40, seed=0, subjects=('s1', 's2', 's3', 's4'),
                          slope_sd=0.0):
    """Synthetic trial-level data for movement LMM tests.

    Creates data where contrast and timing both influence the response,
    so both should show non-zero delta-R². ``slope_sd`` adds subject-specific
    variability to the timing slope (for random-slope tests).
    """
    rng = np.random.default_rng(seed)
    rows = []
    for subj in subjects:
        subj_intercept = rng.normal(0, 0.5)
        subj_slope = 0.4 + rng.normal(0, slope_sd)
        for contrast in [0.0, 25.0, 100.0]:
            for side_label, side_val in [('contra', 0.5), ('ipsi', -0.5)]:
                for fb, reward_val in [(1, 0.5), (-1, -0.5)]:
                    for _ in range(n_per_cell):
                        log_rt = rng.normal(-0.7, 0.3)
                        response = (
                            subj_intercept
                            + 0.3 * (contrast / 100)  # contrast effect
                            + 0.2 * side_val
                            + 0.1 * reward_val
                            + subj_slope * log_rt  # timing effect (random slope)
                            + rng.normal(0, 0.5)
                        )
                        rows.append({
                            'subject': subj,
                            'contrast': contrast,
                            'side': side_label,
                            'feedbackType': fb,
                            'response': response,
                            'log_reaction_time': log_rt,
                        })
    return pd.DataFrame(rows)


class TestCrossvalLmm:
    FORMULAS = {
        'full': 'response ~ contrast * side * reward',
        'interactions': 'response ~ contrast + side + reward',
    }

    def test_required_columns(self):
        from iblnm.analysis import crossval_lmm
        coded = _code_task(_make_task_lmm_df())
        result = crossval_lmm(coded, self.FORMULAS, 'response')
        assert list(result.columns) == ['fold', 'predictor', 'n_trials', 'r2',
                                         'delta_r2']

    def test_fold_below_min_test_excluded(self):
        from iblnm.analysis import crossval_lmm
        df = _make_task_lmm_df()
        coded = _code_task(df)
        # Shrink one subject to fewer than min_test trials.
        small = coded[coded['subject'] == 's0'].iloc[:3]
        coded = pd.concat([small, coded[coded['subject'] != 's0']])
        result = crossval_lmm(coded, self.FORMULAS, 'response', min_test=5)
        folds = result[result['fold'] != 'aggregate']['fold']
        assert 's0' not in set(folds)

    def test_too_few_subjects_returns_empty(self):
        from iblnm.analysis import crossval_lmm
        coded = _code_task(_make_task_lmm_df())
        coded['subject'] = 's0'
        result = crossval_lmm(coded, self.FORMULAS, 'response', min_subjects=3)
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 0
        assert list(result.columns) == ['fold', 'predictor', 'n_trials', 'r2',
                                         'delta_r2']

    def test_non_default_reference_no_full_key(self):
        """With reference='additive' and no 'full' key, ΔR² is measured against
        the named additive baseline; only the dropped predictor is reported."""
        from iblnm.analysis import crossval_lmm
        formulas = {
            'additive': 'response ~ contrast + side + reward',
            'contrast': 'response ~ side + reward',
        }
        coded = _code_task(_make_task_lmm_df())
        new = crossval_lmm(coded, formulas, 'response', reference='additive')
        assert set(new['predictor']) == {'contrast'}
        # r2 column is the reference (additive) model's held-out R².
        assert new['r2'].notna().all()


class TestJackknifeLmm:
    FORMULAS = {
        'full': 'response ~ contrast * side * reward',
        'interactions': 'response ~ contrast + side + reward',
    }

    def test_required_columns(self):
        from iblnm.analysis import jackknife_lmm
        coded = _code_task(_make_task_lmm_df())
        result = jackknife_lmm(coded, self.FORMULAS, 'response')
        assert list(result.columns) == ['fold', 'predictor', 'n_trials', 'r2',
                                         'delta_r2']

    def test_delta_matches_insample_recompute(self):
        """A fold's delta_r2 equals r2(full) − r2(predictor model) recomputed
        directly on that fold's N−1 training subset."""
        from iblnm.analysis import jackknife_lmm, fit_lmm
        coded = _code_task(_make_task_lmm_df())
        result = jackknife_lmm(coded, self.FORMULAS, 'response')

        fold = result[result['fold'] != 'aggregate']['fold'].iloc[0]
        train = coded[coded['subject'] != fold]
        r2 = {name: fit_lmm(f, train, groups=train['subject'],
                            re_formula='1', reml=False
                            ).variance_explained['marginal']
              for name, f in self.FORMULAS.items()}

        row = result[(result['fold'] == fold)
                     & (result['predictor'] == 'interactions')].iloc[0]
        assert row['r2'] == pytest.approx(r2['full'])
        assert row['delta_r2'] == pytest.approx(r2['full'] - r2['interactions'])
        assert row['n_trials'] == len(train)

    def test_aggregate_row_per_predictor(self):
        from iblnm.analysis import jackknife_lmm
        coded = _code_task(_make_task_lmm_df())
        result = jackknife_lmm(coded, self.FORMULAS, 'response')
        agg = result[result['fold'] == 'aggregate']
        assert list(agg['predictor']) == ['interactions']
        fold_delta = result[(result['fold'] != 'aggregate')
                            & (result['predictor'] == 'interactions')]['delta_r2']
        assert agg['delta_r2'].iloc[0] == pytest.approx(fold_delta.mean())

    def test_too_few_subjects_returns_empty(self):
        from iblnm.analysis import jackknife_lmm
        coded = _code_task(_make_task_lmm_df())
        coded['subject'] = 's0'
        result = jackknife_lmm(coded, self.FORMULAS, 'response', min_subjects=3)
        assert isinstance(result, pd.DataFrame)
        assert len(result) == 0
        assert list(result.columns) == ['fold', 'predictor', 'n_trials', 'r2',
                                         'delta_r2']

    def test_non_default_reference_no_full_key(self):
        """With reference='additive' and no 'full' key, ΔR² is measured against
        the named additive baseline, recomputed in sample on each training set."""
        from iblnm.analysis import jackknife_lmm, fit_lmm
        formulas = {
            'additive': 'response ~ contrast + side + reward',
            'contrast': 'response ~ side + reward',
        }
        coded = _code_task(_make_task_lmm_df())
        result = jackknife_lmm(coded, formulas, 'response', reference='additive')

        assert set(result['predictor']) == {'contrast'}
        fold = result[result['fold'] != 'aggregate']['fold'].iloc[0]
        train = coded[coded['subject'] != fold]
        r2 = {name: fit_lmm(f, train, groups=train['subject'],
                            re_formula='1', reml=False
                            ).variance_explained['marginal']
              for name, f in formulas.items()}
        row = result[(result['fold'] == fold)
                     & (result['predictor'] == 'contrast')].iloc[0]
        assert row['r2'] == pytest.approx(r2['additive'])
        assert row['delta_r2'] == pytest.approx(r2['additive'] - r2['contrast'])


class TestFormulaColumns:
    def test_returns_referenced_columns_only(self):
        from iblnm.analysis import formula_columns
        cols = ['response', 'contrast', 'side', 'reward',
                'reaction_time', 'log_reaction_time']
        got = formula_columns('response ~ contrast + log_reaction_time', cols)
        assert got == ['response', 'contrast', 'log_reaction_time']

    def test_word_boundaries_and_wrapping(self):
        from iblnm.analysis import formula_columns
        cols = ['contrast', 'relative_contrast', 'reaction_time',
                'log_reaction_time']
        # C(contrast) names contrast; the bare log column does not pull in
        # reaction_time, nor does contrast pull in relative_contrast.
        got = formula_columns(
            'response ~ C(contrast) * side + log_reaction_time', cols)
        assert got == ['contrast', 'log_reaction_time']

    def test_union_across_formulas_ordered_by_columns(self):
        from iblnm.analysis import formula_union_columns
        cols = ['response', 'contrast', 'side', 'reward', 'log_reaction_time']
        formulas = ['response ~ contrast + log_reaction_time',
                    'response ~ reward + side']
        got = formula_union_columns(formulas, cols)
        # Union of all referenced columns, deduplicated, in cols order.
        assert got == ['response', 'contrast', 'side', 'reward',
                       'log_reaction_time']


class TestAggregateConditions:
    def _frame(self):
        # Two contrasts; subject 'A' contributes 4 trials over two recordings,
        # subject 'B' contributes 1 trial, so pooling and per-subject weighting
        # differ.
        return pd.DataFrame({
            'subject': ['A'] * 4 + ['B'],
            'eid': ['e1', 'e1', 'e2', 'e2', 'e3'],
            'brain_region': ['VTA'] * 5,
            'contrast': [0.0, 0.0, 0.0, 0.0, 0.0],
            'response': [1.0, 3.0, 5.0, 7.0, 10.0],
        })

    def test_pool_matches_raw_mean_and_sem(self):
        from iblnm.analysis import aggregate_conditions
        df = self._frame()
        out = aggregate_conditions(df, 'response', ['contrast'])
        row = out.iloc[0]
        assert row['contrast'] == 0.0
        assert row['mean'] == pytest.approx(df['response'].mean())
        assert row['sem'] == pytest.approx(scipy_sem(df['response']))
        assert row['n'] == 5

    def test_unit_cols_weight_units_equally(self):
        from iblnm.analysis import aggregate_conditions
        out = aggregate_conditions(
            self._frame(), 'response', ['contrast'], unit_cols=['subject'])
        row = out.iloc[0]
        # Subject A means 4.0 (of 4 trials), subject B means 10.0 (of 1 trial).
        assert row['mean'] == pytest.approx(7.0)
        assert row['sem'] == pytest.approx(scipy_sem([4.0, 10.0]))
        assert row['n'] == 2

    def _two_subject_frame(self):
        # Two recordings per subject, one row per recording x contrast.
        # Subject B sits 10 above A, and the contrast effect is 1 in A and 3
        # in B; the recordings of a subject differ by 0.2.
        return pd.DataFrame({
            'subject': ['A'] * 4 + ['B'] * 4,
            'eid': ['e1', 'e1', 'e2', 'e2', 'e3', 'e3', 'e4', 'e4'],
            'brain_region': ['VTA'] * 8,
            'contrast': [0.0, 1.0] * 4,
            'response': [0.0, 1.0, 0.2, 1.2, 10.0, 13.0, 10.2, 13.2],
        })

    def test_center_across_balanced_equals_mean_of_unit_means(self):
        """With every mouse in every condition, centering leaves the means at
        the plain mean of mouse means; the SEM is the within-mouse one (Morey
        factor sqrt(2 / 1) for two conditions) and ``n`` counts mice."""
        from iblnm.analysis import aggregate_conditions
        out = aggregate_conditions(
            self._two_subject_frame(), 'response', ['contrast'],
            unit_cols=['subject'], center_across=['contrast'],
        ).set_index('contrast')
        # Mouse means 0.1, 1.1 (A) and 10.1, 13.1 (B); over both contrasts
        # 0.6 and 11.6.
        assert out['mean'].tolist() == pytest.approx([5.1, 7.1])
        assert out.loc[0.0, 'sem'] == pytest.approx(
            scipy_sem([-0.5, -1.5]) * np.sqrt(2))
        assert out['n'].tolist() == [2, 2]

    def test_center_across_unbalanced_removes_unit_offsets(self):
        """A mouse missing a condition: the lone mouse at that condition
        contributes its centered value plus the grand mean, not its raw
        value."""
        from iblnm.analysis import aggregate_conditions
        df = self._two_subject_frame()
        df = df[~((df['subject'] == 'B') & (df['contrast'] == 1.0))]
        centered = aggregate_conditions(
            df, 'response', ['contrast'], unit_cols=['subject'],
            center_across=['contrast']).set_index('contrast')
        plain = aggregate_conditions(
            df, 'response', ['contrast'],
            unit_cols=['subject']).set_index('contrast')
        # Mouse means: A 0.1 and 1.1, B 10.1 at contrast 0 only. Mouse means
        # over contrasts 0.6 (A) and 10.1 (B); grand mean over the three unit
        # values 11.3 / 3. A's centered value at contrast 1 is 0.5.
        grand = (0.1 + 1.1 + 10.1) / 3
        assert centered.loc[1.0, 'mean'] == pytest.approx(0.5 + grand)
        assert centered.loc[0.0, 'mean'] == pytest.approx(
            (-0.5 + 0.0) / 2 + grand)
        assert plain.loc[1.0, 'mean'] == pytest.approx(1.1)

    def test_center_across_with_a_multi_column_unit(self):
        """A unit named by several columns is centered on its own mean: each
        (subject, eid) recording loses its mean over both contrasts."""
        from iblnm.analysis import aggregate_conditions
        out = aggregate_conditions(
            self._two_subject_frame(), 'response', ['contrast'],
            unit_cols=['subject', 'eid'], center_across=['contrast'],
        ).set_index('contrast')
        # Recording means over contrasts 0.5, 0.7, 11.5, 11.7.
        assert out['mean'].tolist() == pytest.approx([5.1, 7.1])
        assert out.loc[0.0, 'sem'] == pytest.approx(
            scipy_sem([-0.5, -0.5, -1.5, -1.5]) * np.sqrt(2))
        assert out['n'].tolist() == [4, 4]

    def test_center_across_requires_unit_cols(self):
        from iblnm.analysis import aggregate_conditions
        with pytest.raises(ValueError, match='unit_cols'):
            aggregate_conditions(
                self._two_subject_frame(), 'response', ['contrast'],
                center_across=['contrast'])

    def test_all_nan_group_yields_nan(self):
        from iblnm.analysis import aggregate_conditions
        df = pd.DataFrame({
            'contrast': [0.0, 0.0, 1.0, 1.0],
            'response': [1.0, 3.0, np.nan, np.nan],
        })
        out = aggregate_conditions(df, 'response', ['contrast']).set_index(
            'contrast')
        assert np.isnan(out.loc[1.0, 'mean'])
        assert np.isnan(out.loc[1.0, 'sem'])
        assert out.loc[1.0, 'n'] == 0
        assert out.loc[0.0, 'mean'] == pytest.approx(2.0)

    def test_input_frame_not_mutated(self):
        from iblnm.analysis import aggregate_conditions
        df = self._two_subject_frame()
        before = df.copy(deep=True)
        aggregate_conditions(df, 'response', ['contrast'],
                             unit_cols=['subject'], center_across=['contrast'])
        pd.testing.assert_frame_equal(df, before)


    def _cells(self):
        """``_frame`` pre-aggregated: subject A's four trials as a cell of
        three and a cell of one, subject B's single trial as a cell of one.

        The two A cells hold different counts, so weighting by them (4.0, the
        trial mean) and ignoring them (5.0) give different answers.
        """
        return pd.DataFrame({
            'subject': ['A', 'A', 'B'],
            'eid': ['e1', 'e2', 'e3'],
            'brain_region': ['VTA'] * 3,
            'contrast': [0.0] * 3,
            'response': [3.0, 7.0, 10.0],
            'n_trials': [3, 1, 1],
        })

    def test_count_col_without_units_is_rejected(self):
        """Cell counts weight cells into unit means, so with no unit there is
        nothing to weight them into."""
        from iblnm.analysis import aggregate_conditions
        with pytest.raises(ValueError, match='unit_cols'):
            aggregate_conditions(self._cells(), 'response', ['contrast'],
                                 count_col='n_trials')

    def test_count_col_weights_cells_into_unit_means(self):
        """A unit mean over pre-aggregated cells weights each cell by its trial
        count, so it equals the unit mean over the trials themselves."""
        from iblnm.analysis import aggregate_conditions
        out = aggregate_conditions(
            self._cells(), 'response', ['contrast'], unit_cols=['subject'],
            count_col='n_trials').iloc[0]
        reference = aggregate_conditions(
            self._frame(), 'response', ['contrast'],
            unit_cols=['subject']).iloc[0]

        assert out['mean'] == pytest.approx(reference['mean'])
        assert out['sem'] == pytest.approx(reference['sem'])
        assert out['n'] == reference['n']


class TestFitLMMNaNHandling:
    def test_drops_nan_rows_in_formula_columns(self):
        """A NaN in a formula column must not misalign statsmodels' groups
        array; fit_lmm drops those rows and fits the complete cases."""
        from iblnm.analysis import fit_lmm
        df = _make_movement_lmm_df()
        df.loc[df.index[::5], 'log_reaction_time'] = np.nan
        fit = fit_lmm('response ~ log_reaction_time', df, groups=df['subject'])
        assert fit is not None
        assert len(fit.model.endog) == int(df['log_reaction_time'].notna().sum())


class TestFitLMMFailLoud:
    def test_missing_column_propagates(self):
        """A formula referencing a column that does not exist is a coding bug,
        not a numerical failure: it must propagate, not be swallowed as None."""
        from iblnm.analysis import fit_lmm
        df = _make_movement_lmm_df()
        with pytest.raises(Exception):
            fit_lmm('response ~ nonexistent_col', df, groups=df['subject'])

    def test_singular_fit_returns_none_and_warns(self):
        """A degenerate fit whose lazy BLUP evaluation raises ValueError returns
        None and emits a warning, so a dropped fit is never silent."""
        from unittest.mock import patch
        from iblnm import analysis
        df = _make_movement_lmm_df()
        df_c = df[df['contrast'] == 25.0]
        coded = df_c.assign(
            side=np.where(df_c['side'] == 'contra', 0.5, -0.5),
            reward=np.where(df_c['feedbackType'] == 1, 0.5, -0.5),
        )
        with patch.object(analysis, '_variance_explained',
                          side_effect=ValueError('singular covariance')):
            with pytest.warns(UserWarning):
                result = analysis.fit_lmm(
                    'response ~ side + reward + log_reaction_time', coded,
                    groups=coded['subject'])
        assert result is None


def _fit_for_emm(seed=0):
    """A converged ``response ~ contrast * side * reward`` fit on coded data."""
    from iblnm.analysis import fit_lmm
    rng = np.random.default_rng(seed)
    rows = []
    for subj in ['s1', 's2', 's3', 's4']:
        b = rng.normal(0, 0.3)
        for contrast in [-1.0, 0.0, 1.0]:
            for side in [-0.5, 0.5]:
                for reward in [-0.5, 0.5]:
                    for _ in range(20):
                        resp = (b + 0.5 * contrast + 0.2 * side + 0.3 * reward
                                + rng.normal(0, 0.5))
                        rows.append({'subject': subj, 'contrast': contrast,
                                     'side': side, 'reward': reward,
                                     'response': resp})
    df = pd.DataFrame(rows)
    return fit_lmm('response ~ contrast * side * reward', df,
                   groups=df['subject'])


class TestComputeMarginalMeans:
    def test_single_factor_one_row_per_level(self):
        from iblnm.analysis import compute_marginal_means
        emm = compute_marginal_means(_fit_for_emm(), ['reward'])
        assert set(emm.columns) == {'reward', 'predicted', 'ci_lower',
                                    'ci_upper'}
        assert sorted(emm['reward']) == [-0.5, 0.5]

    def test_two_factors_give_interaction_grid(self):
        from iblnm.analysis import compute_marginal_means
        emm = compute_marginal_means(_fit_for_emm(), ['contrast', 'reward'])
        # 3 contrast levels x 2 reward levels.
        assert len(emm) == 6
        assert {'contrast', 'reward'}.issubset(emm.columns)

    def test_ci_brackets_the_mean(self):
        from iblnm.analysis import compute_marginal_means
        emm = compute_marginal_means(_fit_for_emm(), ['side'])
        assert (emm['ci_lower'] <= emm['predicted']).all()
        assert (emm['predicted'] <= emm['ci_upper']).all()

    def test_positive_reward_effect_recovered(self):
        from iblnm.analysis import compute_marginal_means
        emm = compute_marginal_means(_fit_for_emm(), ['reward']).set_index('reward')
        assert emm.loc[0.5, 'predicted'] > emm.loc[-0.5, 'predicted']

    def test_categorical_factor_recovers_level_means(self, cohort_fit):
        """A string factor wrapped in ``C()``: one row per level, each at its
        planted mean."""
        from iblnm.analysis import compute_marginal_means
        emm = compute_marginal_means(cohort_fit, ['cohort']).set_index('cohort')
        np.testing.assert_allclose(emm.loc[['a', 'b', 'c'], 'predicted'],
                                   COHORT_MEANS, atol=0.3)
        assert (emm['ci_lower'] < emm['predicted']).all()


class TestPairwiseMarginalDifferences:
    def test_planted_pair_differs_and_null_pair_does_not(self, cohort_fit):
        from iblnm.analysis import pairwise_marginal_differences
        pairs = pairwise_marginal_differences(cohort_fit, 'cohort').set_index(
            ['level_a', 'level_b'])
        assert pairs.index.tolist() == [('a', 'b'), ('a', 'c'), ('b', 'c')]
        np.testing.assert_allclose(pairs['difference'], [0, -3, -3], atol=0.3)
        assert pairs.loc[('a', 'b'), 'p_value'] > 0.05
        assert (pairs.loc[[('a', 'c'), ('b', 'c')], 'p_value'] < 1e-6).all()


class TestNestedLmmTest:
    FORMULAS = ('y ~ C(cohort)', 'y ~ 1')

    def test_ratio_and_chi2_p_of_the_two_ml_fits(self, cohort_fit):
        from scipy.stats import chi2
        from iblnm.analysis import fit_lmm, likelihood_ratio, nested_lmm_test
        df = cohort_fit.result.model.data.frame
        full, lr, p = nested_lmm_test(self.FORMULAS, df, 'subject')
        reduced = fit_lmm('y ~ 1', df, df['subject'], reml=False)
        assert full.result.llf == pytest.approx(cohort_fit.result.llf)
        assert lr == pytest.approx(
            likelihood_ratio(full.result.llf, reduced.result.llf))
        assert p == pytest.approx(chi2.sf(lr, 2))
        assert p < 0.05

    def test_failed_fit_gives_nan(self, cohort_fit):
        from iblnm.analysis import nested_lmm_test
        df = cohort_fit.result.model.data.frame.assign(y=1.0)
        full, lr, p = nested_lmm_test(self.FORMULAS, df, 'subject')
        assert full is None and np.isnan(lr) and np.isnan(p)


COHORT_MEANS = [0.0, 0.0, 3.0]


@pytest.fixture
def cohort_fit():
    """ML fit of ``y ~ C(cohort)``: thirty subjects in three string cohorts,
    cohort ``c`` planted 3 above the other two."""
    from iblnm.analysis import fit_lmm
    rng = np.random.default_rng(0)
    subjects = np.repeat(np.arange(30), 4)
    df = pd.DataFrame({'subject': subjects,
                       'cohort': np.array(['a', 'b', 'c'])[subjects % 3]})
    df['y'] = (np.array(COHORT_MEANS)[subjects % 3]
               + rng.normal(0, 0.3, 30)[subjects] + rng.normal(0, 0.3, len(df)))
    return fit_lmm('y ~ C(cohort)', df, df['subject'], reml=False)


def _make_task_lmm_df(n_per_cell=20, seed=0,
                      subjects=('s0', 's1', 's2', 's3')):
    """Synthetic task-model trial data: contrast x side x reward x subject."""
    rng = np.random.default_rng(seed)
    rows = []
    for subj in subjects:
        subj_intercept = rng.normal(0, 0.3)
        for side in ['contra', 'ipsi']:
            for reward in [1, -1]:
                for contrast in [0.0, 6.25, 12.5, 25.0, 100.0]:
                    for _ in range(n_per_cell):
                        log_c = np.log2(contrast) if contrast > 0 else 0.0
                        sv = 0.5 if side == 'contra' else -0.5
                        rv = 0.5 if reward == 1 else -0.5
                        response = (1.0 + 0.5 * log_c + 0.3 * sv + 0.2 * rv
                                    + 0.25 * log_c * rv + subj_intercept
                                    + rng.normal(0, 0.5))
                        rows.append({'contrast': contrast, 'side': side,
                                     'feedbackType': reward, 'subject': subj,
                                     'response': response})
    return pd.DataFrame(rows)


def _code_task(df):
    """Code task predictors for the resampling tests: contrast log2-floored and
    mean-centered, side and reward deviation-coded (±0.5)."""
    from iblnm.util import get_contrast_coding
    transform, _ = get_contrast_coding('log2')
    df = df.dropna(subset=['response']).copy()
    coded = transform(df['contrast'])
    df['contrast'] = coded - float(np.mean(coded))
    df['side'] = np.where(df['side'] == 'contra', 0.5, -0.5)
    df['reward'] = np.where(df['feedbackType'] == 1, 0.5, -0.5)
    return df


class TestPermutationPvalue:
    def test_observed_above_null(self):
        """Null entirely below observed: minimal greater-tail, maximal less-tail."""
        from iblnm.analysis import permutation_pvalue
        null = np.zeros(999)
        observed = 1.0
        assert permutation_pvalue(observed, null, 'greater') == 1 / 1000
        assert permutation_pvalue(observed, null, 'less') == 1.0
        assert permutation_pvalue(observed, null, 'two-sided') == 2 / 1000

    def test_two_sided_symmetric_null(self):
        """Two-sided equals 2 * smaller tail when below 1, capped at 1."""
        from iblnm.analysis import permutation_pvalue
        null = np.arange(-500, 501)  # symmetric around 0
        observed = 250.0
        n = len(null)
        p_greater = (np.sum(null >= observed) + 1) / (n + 1)
        p_less = (np.sum(null <= observed) + 1) / (n + 1)
        p = permutation_pvalue(observed, null, 'two-sided')
        assert 0 < p <= 1
        assert p == min(1.0, 2 * min(p_greater, p_less))

    def test_floor_at_one_over_n_plus_one(self):
        """Every returned p is at least 1 / (n + 1)."""
        from iblnm.analysis import permutation_pvalue
        rng = np.random.default_rng(0)
        null = rng.standard_normal(99)
        floor = 1 / (len(null) + 1)
        for alt in ('greater', 'less', 'two-sided'):
            assert permutation_pvalue(5.0, null, alt) >= floor
            assert permutation_pvalue(-5.0, null, alt) >= floor

    def test_bogus_alternative_raises(self):
        from iblnm.analysis import permutation_pvalue
        with pytest.raises(ValueError):
            permutation_pvalue(1.0, np.zeros(10), 'bogus')

    def test_nan_draws_dropped(self):
        """Failed (NaN) null draws are excluded, not counted as non-exceeding.

        A null padded with NaNs must yield the same p-value as the clean null;
        otherwise NaNs inflate the denominator and bias p downward.
        """
        from iblnm.analysis import permutation_pvalue
        rng = np.random.default_rng(0)
        clean = rng.standard_normal(200)
        padded = np.concatenate([clean, np.full(50, np.nan)])
        for alt in ('greater', 'less', 'two-sided'):
            assert permutation_pvalue(0.5, padded, alt) == \
                permutation_pvalue(0.5, clean, alt)


class TestParametricBootstrapLikelihoodRatio:
    FORMULAS = ('y ~ C(cohort)', 'y ~ 1')

    @pytest.fixture
    def null_frame(self):
        """Three cohorts of twenty subjects, four rows each, no cohort effect.

        Sixty subjects, because the cohort effect is between subjects: with
        few of them the ML ratio's mean sits well above its χ² df.
        """
        rng = np.random.default_rng(0)
        subjects = np.repeat(np.arange(60), 4)
        df = pd.DataFrame({'subject': subjects, 'cohort': subjects % 3})
        df['y'] = (rng.normal(0, 1, 60)[subjects]
                   + rng.normal(0, 1, len(df)))
        return df

    def _null(self, df, seed, n_sim=100):
        from iblnm.analysis import parametric_bootstrap_likelihood_ratio
        return parametric_bootstrap_likelihood_ratio(
            self.FORMULAS, df, 'subject', n_sim, np.random.default_rng(seed))

    def test_null_matches_chi2_and_does_not_reject(self, null_frame):
        """With no cohort effect the null centres on its χ² df (2) and the
        observed ratio is not significant against it."""
        from iblnm.analysis import fit_lmm, likelihood_ratio, permutation_pvalue
        full, reduced = (
            fit_lmm(formula, null_frame, null_frame['subject'], reml=False)
            for formula in self.FORMULAS)
        observed = likelihood_ratio(full.result.llf, reduced.result.llf)
        null = self._null(null_frame, seed=1)
        assert len(null) > 90
        assert abs(null.mean() - 2) < 0.6
        assert permutation_pvalue(observed, null, 'greater') >= 0.05

    def test_same_seed_same_null(self, null_frame):
        np.testing.assert_array_equal(self._null(null_frame, 3, n_sim=5),
                                      self._null(null_frame, 3, n_sim=5))


class TestBootstrapPooledPvalue:
    def test_observed_value_is_the_reduction_over_values_and_groups(self):
        """Two mice, 50 and 3 recordings, effect only in the 50-recording
        mouse: the returned observed value is the reduction applied to the
        observed values and their group labels directly."""
        from iblnm.analysis import (bootstrap_pooled_pvalue,
                                    random_effects_pooled_value)
        rng = np.random.default_rng(1)
        observed = np.concatenate([5 + rng.standard_normal(50),
                                   rng.standard_normal(3)])
        groups = ['big'] * 50 + ['small'] * 3
        nulls = [rng.standard_normal(20) for _ in observed]
        observed_stat, _ = bootstrap_pooled_pvalue(
            observed, nulls, groups, random_effects_pooled_value,
            rng=np.random.default_rng(0), n_bootstrap=50)
        assert observed_stat == pytest.approx(
            random_effects_pooled_value(observed, groups))

    def test_p_floor_set_by_n_bootstrap(self):
        """Every observed value above its whole null: p hits its floor
        1 / (n_bootstrap + 1)."""
        from iblnm.analysis import (bootstrap_pooled_pvalue,
                                    random_effects_pooled_value)
        rng = np.random.default_rng(0)
        _, p_value = bootstrap_pooled_pvalue(
            np.full(6, 10.0) + rng.random(6),
            [rng.random(n) for n in (4, 2, 7, 3, 5, 6)],
            ['a', 'a', 'b', 'b', 'c', 'c'], random_effects_pooled_value,
            rng=rng, n_bootstrap=999)
        assert p_value == pytest.approx(1 / 1000)

    def test_effect_carried_by_one_mouse_is_not_significant(self):
        """Five mice of ten recordings; only mouse 0 beats its nulls, by far.
        Pooled over all five mice the observed value clears every null draw,
        but about a third of mouse resamples leave mouse 0 out, and there the
        observed value is no larger than the null, so p stays well above
        0.05."""
        from iblnm.analysis import (bootstrap_pooled_pvalue,
                                    random_effects_pooled_value)
        rng = np.random.default_rng(0)
        groups = np.repeat(np.arange(5), 10)
        nulls = [rng.chisquare(1, size=30) for _ in groups]
        observed = np.array([rng.choice(null) for null in nulls])
        observed[groups == 0] += 10
        _, p_value = bootstrap_pooled_pvalue(
            observed, nulls, groups, random_effects_pooled_value,
            rng=rng, n_bootstrap=500)
        assert p_value > 0.05

    def test_p_roughly_uniform_when_observed_drawn_from_own_null(self):
        """Observed values drawn from their own nulls: p falls below 0.05 in
        no more than ~10% of 200 seeds."""
        from iblnm.analysis import (bootstrap_pooled_pvalue,
                                    random_effects_pooled_value)
        groups = np.repeat(['a', 'b', 'c', 'd'], [5, 3, 4, 2])
        p_values = []
        for seed in range(200):
            rng = np.random.default_rng(seed)
            nulls = [rng.chisquare(1, size=30) for _ in groups]
            observed = [rng.choice(null) for null in nulls]
            _, p_value = bootstrap_pooled_pvalue(
                observed, nulls, groups, random_effects_pooled_value,
                rng=rng, n_bootstrap=200)
            p_values.append(p_value)
        assert np.mean(np.array(p_values) < 0.05) <= 0.10


class TestHierarchicalBootstrap:
    def test_identical_values_resample_to_that_value(self):
        """Three groups all holding 2.0: every resample, whichever groups and
        values it draws, reduces to 2.0, so the interval has zero width."""
        from iblnm.analysis import hierarchical_bootstrap, random_effects_pooled_value
        resampled = hierarchical_bootstrap(
            np.full(7, 2.0), np.repeat(['a', 'b', 'c'], [3, 2, 2]),
            random_effects_pooled_value, rng=np.random.default_rng(0),
            n_bootstrap=50)
        assert resampled.shape == (50,)
        np.testing.assert_allclose(resampled, 2.0)
        assert np.ptp(np.percentile(resampled, [2.5, 97.5])) == pytest.approx(0)

    @staticmethod
    def _interval(group_means, seed=0):
        """2.5th-97.5th percentile of the random-effects pooled value over five
        groups of four values each, spread ±0.05 around ``group_means``."""
        from iblnm.analysis import hierarchical_bootstrap, random_effects_pooled_value
        values = np.repeat(group_means, 4) + np.tile([-0.05, -0.02, 0.02, 0.05], 5)
        resampled = hierarchical_bootstrap(
            values, np.repeat(np.arange(5), 4), random_effects_pooled_value,
            rng=np.random.default_rng(seed), n_bootstrap=500)
        return np.percentile(resampled, [2.5, 97.5])

    def test_one_distant_group_widens_the_interval_over_zero(self):
        """One group at 5 and four near zero average 1, the same as five groups
        at 1: resampling the groups sometimes leaves the distant one out, so its
        interval reaches zero, while the consistent groups' interval does not."""
        low, high = self._interval([5.0, 0.0, 0.0, 0.0, 0.0])
        assert low <= 0 <= high
        low, high = self._interval([0.9, 0.95, 1.0, 1.05, 1.1])
        assert low > 0

    def test_fixed_seed_reproduces_the_resamples(self):
        np.testing.assert_array_equal(
            self._interval([5.0, 0.0, 0.0, 0.0, 0.0], seed=3),
            self._interval([5.0, 0.0, 0.0, 0.0, 0.0], seed=3))


class TestPauleMandelTau2:
    def test_equal_variances_give_the_closed_form(self):
        """With one sampling variance v shared by every group the weights are
        equal, so the defining equation reduces to SS / (v + τ²) = k - 1 and
        τ² is the sample variance of the means less v. Five means 0..4 have
        sample variance 2.5; with v = 0.5, τ² = 2.0."""
        from iblnm.analysis import paule_mandel_tau2
        tau2 = paule_mandel_tau2([0., 1., 2., 3., 4.], np.full(5, 0.5))
        assert tau2 == pytest.approx(2.0)

    def test_unequal_variances_solve_the_defining_equation(self):
        """Hand-worked five-group example with unequal sampling variances: at
        the returned τ² the weighted squared deviations of the means from
        their weighted mean sum to k - 1 = 4."""
        from iblnm.analysis import paule_mandel_tau2
        means = np.array([0.2, 1.5, -0.7, 2.4, 0.9])
        variances = np.array([0.05, 0.10, 0.02, 0.40, 0.20])
        tau2 = paule_mandel_tau2(means, variances)
        weights = 1 / (variances + tau2)
        weighted_mean = np.sum(weights * means) / np.sum(weights)
        assert tau2 > 0
        assert np.sum(weights * (means - weighted_mean) ** 2) == pytest.approx(4.0)

    def test_means_closer_than_their_sampling_variance_give_zero(self):
        """Means that differ by less than their sampling variances explain put
        the weighted sum below k - 1 at τ² = 0, and τ² is clamped there rather
        than going negative."""
        from iblnm.analysis import paule_mandel_tau2
        assert paule_mandel_tau2([1.0, 1.1, 0.9], np.full(3, 1.0)) == 0.0

    def test_one_group_gives_zero(self):
        """One group has no between-group variance. Its mean, 7.0, is where
        the weighted mean's round-off once left a positive sum to solve for
        with zero degrees of freedom."""
        from iblnm.analysis import paule_mandel_tau2
        assert paule_mandel_tau2([7.0], [20 / 12]) == 0.0


class TestRandomEffectsWeights:
    def test_weights_rise_with_group_size_and_stay_below_one_over_tau2(self):
        """Six groups of sizes 49, 44, 11, 4, 4, 3 drawn with between-group and
        within-group standard deviation both 1 (τ²/σ² = 1). A larger group has
        a smaller sampling variance and so a larger weight, equal sizes weigh
        the same, and no group outweighs 1 / τ² however large it is."""
        from iblnm.analysis import paule_mandel_tau2, random_effects_weights
        rng = np.random.default_rng(0)
        sizes = np.array([49, 44, 11, 4, 4, 3])
        groups = np.repeat(np.arange(6), sizes)
        values = rng.normal(0, 1, 6)[groups] + rng.normal(0, 1, sizes.sum())

        means, weights = random_effects_weights(values, groups)

        expected_means = np.array([values[groups == g].mean() for g in range(6)])
        np.testing.assert_allclose(means, expected_means)
        assert np.all(np.diff(weights) <= 0)
        assert weights[0] > weights[1] > weights[2] > weights[3] > weights[5]
        assert weights[3] == pytest.approx(weights[4])
        pooled_variance = (
            np.sum((values - expected_means[groups]) ** 2) / (sizes.sum() - 6)
        )
        tau2 = paule_mandel_tau2(expected_means, pooled_variance / sizes)
        assert tau2 > 0
        assert np.all(weights < 1 / tau2)


class TestRandomEffectsPooledValue:
    def test_identical_group_means_give_the_flat_mean(self):
        """Three groups of sizes 4, 2 and 6, each with mean 2: nothing varies
        between groups, so τ² = 0, each group weighs in proportion to its size
        and the pooled value is the mean of all twelve values."""
        from iblnm.analysis import random_effects_pooled_value, random_effects_weights
        values = np.array([1., 3., 1., 3., 0., 4., 2., 2., 1., 3., 0., 4.])
        groups = np.repeat(['a', 'b', 'c'], [4, 2, 6])
        _, weights = random_effects_weights(values, groups)
        np.testing.assert_allclose(weights / weights.sum(), [4 / 12, 2 / 12, 6 / 12])
        assert random_effects_pooled_value(values, groups) == pytest.approx(values.mean())

    def test_distant_group_means_weigh_nearly_equally(self):
        """Groups of 50 and 3 values whose means sit 10 apart with unit spread
        within: τ² dwarfs both sampling variances, so the pooled value lies
        within 5% of the plain mean of the two group means, not at the
        size-weighted mean the large group would dominate."""
        from iblnm.analysis import random_effects_pooled_value
        rng = np.random.default_rng(1)
        large, small = rng.normal(0, 1, 50), rng.normal(10, 1, 3)
        pooled = random_effects_pooled_value(
            np.concatenate([large, small]), np.repeat([0, 1], [50, 3]))
        mean_of_means = (large.mean() + small.mean()) / 2
        assert pooled == pytest.approx(mean_of_means, rel=0.05)

    def test_one_group_returns_its_mean(self):
        from iblnm.analysis import random_effects_pooled_value
        assert random_effects_pooled_value([1., 2., 6.], ['a'] * 3) == pytest.approx(3.0)

    def test_groups_of_one_value_weigh_equally(self):
        """With one value per group there is no within-group variance to pool,
        so the groups weigh equally and the pooled value is the plain mean."""
        from iblnm.analysis import random_effects_pooled_value
        pooled = random_effects_pooled_value([1., 2., 6.], ['a', 'b', 'c'])
        assert pooled == pytest.approx(3.0)

    def test_zero_within_group_variance_weighs_groups_equally(self):
        """Groups whose values are all equal — one value drawn repeatedly by a
        bootstrap — pool to zero variance; the groups then weigh equally
        whatever their sizes."""
        from iblnm.analysis import random_effects_pooled_value
        values = [1., 1., 1., 1., 5., 5., 9.]
        groups = np.repeat(['a', 'b', 'c'], [4, 2, 1])
        assert random_effects_pooled_value(values, groups) == pytest.approx(5.0)

    def test_group_repeated_verbatim_gives_a_finite_value(self):
        """A bootstrap draws one group twice; under two labels its values are
        two groups with identical means, and the pooled value stays finite."""
        from iblnm.analysis import random_effects_pooled_value
        values = [1., 2., 4., 1., 2., 4., 7., 9.]
        groups = np.repeat(['a', 'a_again', 'b'], [3, 3, 2])
        assert np.isfinite(random_effects_pooled_value(values, groups))


class TestFitOls:
    def test_recovers_high_r2_on_linear_signal(self):
        """y = 2x + small noise: the fit's R² is high and params are exposed."""
        from iblnm.analysis import fit_ols
        rng = np.random.default_rng(0)
        x = rng.normal(0, 1, 200)
        df = pd.DataFrame({'x': x, 'y': 2 * x + rng.normal(0, 0.1, 200)})
        fit = fit_ols('y ~ x', df)
        assert fit.rsquared > 0.95
        assert fit.params['x'] == pytest.approx(2.0, abs=0.1)

    def test_singular_design_returns_none(self):
        """A rank-deficient design (a duplicated column) returns None rather
        than raising, matching fit_lmm's None-on-failure contract."""
        from iblnm.analysis import fit_ols
        rng = np.random.default_rng(1)
        x = rng.normal(0, 1, 50)
        df = pd.DataFrame({'x': x, 'x2': x, 'y': x + rng.normal(0, 0.1, 50)})
        # Drop the intercept so the two identical columns alias exactly.
        assert fit_ols('y ~ x + x2 - 1', df) is None


class TestDroponeFormulas:
    """One (reference, reduced) formula pair per dropped-term label."""

    _FULL = '{response} ~ a + b + c + a:b + a:c'
    _MAINS = '{response} ~ a + b + c'
    _DROPPED = {'a': (_MAINS, ['a']), 'a:b': (_FULL, ['a:b']),
                'a:*': (_FULL, ['a:b', 'a:c'])}

    def test_each_label_carries_its_own_reference_unchanged(self):
        from iblnm.analysis import dropone_formulas
        family = dropone_formulas(self._DROPPED)
        assert family['a'][0] == self._MAINS
        assert family['a:b'][0] == self._FULL

    def test_a_label_drops_exactly_its_terms_in_its_references_order(self):
        from iblnm.analysis import dropone_formulas
        family = dropone_formulas(self._DROPPED)
        assert family['a'][1] == '{response} ~ b + c'
        assert family['a:b'][1] == '{response} ~ a + b + c + a:c'
        assert family['a:*'][1] == '{response} ~ a + b + c'


class TestDroponeDeltaR2:
    _COLUMNS = ['predictor', 'r2', 'r2_adj', 'delta_r2', 'delta_r2_adj',
                'likelihood_ratio']

    def test_each_label_is_differenced_off_its_own_reference(self):
        """One row per label; delta_r2 = its reference − its reduced model; the
        r2 column carries that label's reference R²."""
        from iblnm.analysis import dropone_delta_r2
        out = dropone_delta_r2(
            {'contrast': ((0.4, 6, 60.0), (0.1, 5, 90.0)),
             'contrast:side': ((0.5, 18, 50.0), (0.45, 17, 55.0))},
            n_obs=100)
        assert list(out.columns) == self._COLUMNS
        out = out.set_index('predictor')
        assert list(out.index) == ['contrast', 'contrast:side']
        assert out.loc['contrast', 'delta_r2'] == pytest.approx(0.3)
        assert out.loc['contrast:side', 'delta_r2'] == pytest.approx(0.05)
        assert out['r2'].tolist() == [0.4, 0.5]

    def test_adjusted_delta_matches_hand_computed_difference(self):
        """delta_r2_adj differences the two models' adjusted R², each penalized
        by its own parameter count: 1 − (1−R²)(n−1)/(n−p−1)."""
        from iblnm.analysis import dropone_delta_r2
        n = 100
        out = dropone_delta_r2(
            {'contrast': ((0.5, 8, 50.0), (0.3, 4, 70.0))}, n_obs=n
        ).set_index('predictor')
        adj_full = 1 - (1 - 0.5) * (n - 1) / (n - 8 - 1)
        adj_reduced = 1 - (1 - 0.3) * (n - 1) / (n - 4 - 1)
        assert out.loc['contrast', 'r2_adj'] == pytest.approx(adj_full)
        assert out.loc['contrast', 'delta_r2_adj'] == pytest.approx(
            adj_full - adj_reduced)

    def test_no_parameters_leaves_raw_and_adjusted_equal(self):
        """With p = 0 the penalty term is 1, so the adjusted values collapse
        onto the raw ones."""
        from iblnm.analysis import dropone_delta_r2
        out = dropone_delta_r2(
            {'contrast': ((0.5, 0, 50.0), (0.3, 0, 70.0))}, n_obs=100
        ).set_index('predictor')
        assert out.loc['contrast', 'r2_adj'] == pytest.approx(0.5)
        assert out.loc['contrast', 'delta_r2_adj'] == pytest.approx(
            out.loc['contrast', 'delta_r2'])

    def test_extra_parameters_are_penalized_at_zero_raw_delta(self):
        """A reduced model with fewer parameters and the same R² is the pure
        bias case: the raw delta is 0 but the adjusted delta is negative."""
        from iblnm.analysis import dropone_delta_r2
        out = dropone_delta_r2(
            {'contrast': ((0.3, 18, 70.0), (0.3, 12, 70.0))}, n_obs=200
        ).set_index('predictor')
        assert out.loc['contrast', 'delta_r2'] == pytest.approx(0.0)
        assert out.loc['contrast', 'delta_r2_adj'] < 0

    def test_no_labels_gives_empty_frame(self):
        """No labels → an empty frame that still carries the columns."""
        from iblnm.analysis import dropone_delta_r2
        out = dropone_delta_r2({}, n_obs=100)
        assert len(out) == 0
        assert list(out.columns) == self._COLUMNS

    def test_nested_ols_fits_give_nonnegative_delta(self):
        """For genuinely nested OLS fits, the reduced model's R² cannot exceed
        the full model's, so every drop-one delta_r2 is >= 0."""
        from iblnm.analysis import dropone_delta_r2, fit_ols
        rng = np.random.default_rng(2)
        x1 = rng.normal(0, 1, 200)
        x2 = rng.normal(0, 1, 200)
        df = pd.DataFrame(
            {'x1': x1, 'x2': x2,
             'y': 0.7 * x1 + 0.4 * x2 + rng.normal(0, 0.5, 200)})
        full = fit_ols('y ~ x1 + x2', df)
        reduced = {'x1': fit_ols('y ~ x2', df), 'x2': fit_ols('y ~ x1', df)}
        out = dropone_delta_r2(
            {label: ((full.rsquared, full.df_model, full.llf),
                     (fit.rsquared, fit.df_model, fit.llf))
             for label, fit in reduced.items()},
            n_obs=len(df))
        assert (out['delta_r2'] >= 0).all()

    def test_likelihood_ratio_is_twice_the_log_likelihood_gap(self):
        """likelihood_ratio = 2 · (log L reference − log L reduced), each
        label against its own reference."""
        from iblnm.analysis import dropone_delta_r2
        out = dropone_delta_r2(
            {'contrast': ((0.4, 6, -120.0), (0.1, 5, -135.0)),
             'contrast:side': ((0.5, 18, -110.0), (0.45, 17, -112.5))},
            n_obs=100).set_index('predictor')
        assert out.loc['contrast', 'likelihood_ratio'] == pytest.approx(30.0)
        assert out.loc['contrast:side', 'likelihood_ratio'] == pytest.approx(
            5.0)

    def test_likelihood_ratio_of_ols_fits_is_n_log_of_the_rss_ratio(self):
        """For nested least-squares fits the log-likelihood gap is the
        profile form n · log(RSS reduced / RSS reference)."""
        from iblnm.analysis import fit_ols, likelihood_ratio
        rng = np.random.default_rng(4)
        df = pd.DataFrame(rng.normal(0, 1, (150, 2)), columns=['a', 'b'])
        df['y'] = 0.5 * df['a'] + rng.normal(0, 1, 150)
        reference, reduced = fit_ols('y ~ a + b', df), fit_ols('y ~ b', df)
        assert likelihood_ratio(reference.llf, reduced.llf) == pytest.approx(
            len(df) * np.log(reduced.ssr / reference.ssr))

    def test_likelihood_ratio_ranks_labels_of_one_reference_as_delta_r2(self):
        """Labels sharing a reference differ only in their reduced model, so
        the likelihood ratio and ΔR² order them identically."""
        from iblnm.analysis import dropone_delta_r2, fit_ols
        rng = np.random.default_rng(5)
        df = pd.DataFrame(rng.normal(0, 1, (300, 3)), columns=['a', 'b', 'c'])
        df['y'] = (0.9 * df['a'] + 0.4 * df['b'] + 0.1 * df['c']
                   + rng.normal(0, 1, 300))
        full = fit_ols('y ~ a + b + c', df)
        reduced = {'a': fit_ols('y ~ b + c', df), 'b': fit_ols('y ~ a + c', df),
                   'c': fit_ols('y ~ a + b', df)}
        out = dropone_delta_r2(
            {label: ((full.rsquared, full.df_model, full.llf),
                     (fit.rsquared, fit.df_model, fit.llf))
             for label, fit in reduced.items()},
            n_obs=len(df))
        assert (out.sort_values('likelihood_ratio')['predictor'].tolist()
                == out.sort_values('delta_r2')['predictor'].tolist()
                == ['c', 'b', 'a'])


class TestSubstitutableOLS:
    @staticmethod
    def _frame(n, rng):
        """Frame with two continuous predictors and a linear-plus-interaction
        response, the design SubstitutableOLS is built to refit."""
        x = rng.normal(0, 1, n)
        s = rng.normal(0, 1, n)
        return pd.DataFrame(
            {'x': x, 's': s,
             'response': 2 * x + 0.5 * s + 0.7 * x * s + rng.normal(0, 0.1, n)})

    def test_matches_fit_ols_rsquared(self):
        """With no substitution or truncation, r2() equals statsmodels'
        .rsquared on the same formula and frame."""
        from iblnm.analysis import SubstitutableOLS, fit_ols
        rng = np.random.default_rng(0)
        df = self._frame(200, rng)
        formula = 'response ~ x + s + x:s'
        assert (SubstitutableOLS(formula, df).r2()
                == pytest.approx(fit_ols(formula, df).rsquared, abs=1e-10))

    def test_blank_row_is_refused_not_dropped(self):
        """patsy drops rows with a blank by default, which would leave the
        design matrix shorter than the raw factor columns kept beside it —
        the two would then describe different trials and every substitution
        would land on the wrong rows. Refuse the frame instead.
        """
        from iblnm.analysis import SubstitutableOLS
        rng = np.random.default_rng(0)
        df = self._frame(50, rng)
        df.loc[7, 'x'] = np.nan

        with pytest.raises(patsy.PatsyError):
            SubstitutableOLS('response ~ x + s + x:s', df)

    def test_r2_without_an_intercept_matches_statsmodels(self):
        """A no-intercept design has nothing to centre against, so R² is
        measured from zero rather than from the mean — statsmodels makes the
        same switch, and no formula in the response family is fitted without
        an intercept today.
        """
        from iblnm.analysis import SubstitutableOLS, fit_ols
        rng = np.random.default_rng(5)
        df = self._frame(200, rng)
        formula = 'response ~ x + s + x:s - 1'
        assert (SubstitutableOLS(formula, df).r2()
                == pytest.approx(fit_ols(formula, df).rsquared, abs=1e-10))

    def test_fit_matches_statsmodels_on_every_read_quantity(self):
        """The four things the response pipeline reads off a fitted model,
        against statsmodels on the same design. This is what lets the real
        fits and the permutation null share one implementation.
        """
        from iblnm.analysis import SubstitutableOLS, fit_ols
        rng = np.random.default_rng(6)
        df = self._frame(200, rng)
        formula = 'response ~ x + s + x:s'

        got = SubstitutableOLS(formula, df).fit()
        want = fit_ols(formula, df)

        assert got.rsquared == pytest.approx(want.rsquared, abs=1e-10)
        assert got.df_model == want.df_model
        assert list(got.params.index) == list(want.params.index)
        assert got.params.to_numpy() == pytest.approx(
            want.params.to_numpy(), abs=1e-10)
        assert got.bse.to_numpy() == pytest.approx(
            want.bse.to_numpy(), abs=1e-10)

    def test_fit_matches_statsmodels_on_every_response_formula(self):
        """Every model the response analysis fits, on a frame shaped like a
        real recording's. The reference models' coefficients and standard
        errors reach the results table, and every model's R² reaches the
        drop-one difference, so all fourteen have to agree: two for the
        baseline, five for stimulus onset and seven for feedback, whose
        interaction's reduced model is its main-effects model."""
        from iblnm.analysis import SubstitutableOLS, dropone_formulas, fit_ols
        from iblnm.config import RESPONSE_DROPPED_TERMS
        rng = np.random.default_rng(7)
        n = 400
        reward = rng.choice([-0.5, 0.5], n)
        df = pd.DataFrame({
            'log_iti': rng.normal(0, 1, n),
            'contrast': rng.normal(0, 1, n),
            'side': rng.choice([-0.5, 0.5], n),
            'reward': reward,
            'choice_side': rng.choice([-0.5, 0.5], n),
            'mean_speed': rng.normal(0, 1, n),
            'log_response_time': rng.normal(0, 1, n),
            'trial_number': np.arange(n) - (n - 1) / 2,
        })
        df['contrast_correct'] = df['contrast'].where(reward > 0, 0.0)
        df['contrast_error'] = df['contrast'].where(reward < 0, 0.0)
        df['response'] = (2 * df['contrast'] + 0.5 * df['side']
                          + 0.3 * df['contrast'] * df['side']
                          + rng.normal(0, 0.5, n))

        templates = {template for table in RESPONSE_DROPPED_TERMS.values()
                     for pair in dropone_formulas(table).values()
                     for template in pair}
        assert len(templates) == 14
        for name in templates:
            formula = name.format(response='response')
            got, want = SubstitutableOLS(formula, df).fit(), fit_ols(formula, df)
            assert got.rsquared == pytest.approx(want.rsquared, abs=1e-10), name
            assert got.df_model == want.df_model, name
            assert got.nobs == want.nobs, name
            assert list(got.params.index) == list(want.params.index), name
            assert got.params.to_numpy() == pytest.approx(
                want.params.to_numpy(), abs=1e-8), name
            assert got.bse.to_numpy() == pytest.approx(
                want.bse.to_numpy(), abs=1e-8), name

    def test_substitution_recomputes_interaction(self):
        """Swapping x matches a fit_ols on the frame with x overwritten,
        proving the x:s interaction column was recomputed from swapped x."""
        from iblnm.analysis import SubstitutableOLS, fit_ols
        rng = np.random.default_rng(1)
        df = self._frame(200, rng)
        vals = rng.normal(0, 1, 200)
        formula = 'response ~ x + s + x:s'
        got = SubstitutableOLS(formula, df).r2(substitution={'x': vals})
        swapped = df.copy()
        swapped['x'] = vals
        assert got == pytest.approx(fit_ols(formula, swapped).rsquared, abs=1e-10)

    def test_term_scoped_substitution_rebuilds_only_that_term(self):
        """Swapping `b` within the `b:C(c)` term alone: the two interaction
        columns become donor `b` times the focal contrast dummies, while the
        focal `b` and `C(c)` columns stay, so the fit matches an OLS with those
        two products written in as separate columns."""
        from iblnm.analysis import SubstitutableOLS, fit_ols
        rng = np.random.default_rng(14)
        n = 150
        df = pd.DataFrame({'c': rng.choice([0.0, 6.25, 12.5], n),
                           'b': rng.normal(0, 1, n)})
        df['response'] = df['b'] * df['c'] + rng.normal(0, 1, n)
        donor_b = rng.normal(0, 1, n)

        got = SubstitutableOLS('response ~ C(c) + b + b:C(c)', df).fit(
            substitution={'b': donor_b}, terms=['b:C(c)'])
        want = fit_ols('response ~ C(c) + b + d1 + d2', df.assign(
            d1=donor_b * (df['c'] == 6.25), d2=donor_b * (df['c'] == 12.5)))

        assert got.rsquared == pytest.approx(want.rsquared, abs=1e-10)
        assert got.params['b'] == pytest.approx(want.params['b'], abs=1e-10)
        assert got.params['b:C(c)[T.6.25]'] == pytest.approx(
            want.params['d1'], abs=1e-10)

    def test_fit_ssr_matches_statsmodels(self):
        """`fit` reports statsmodels' residual sum of squares under its own
        name."""
        from iblnm.analysis import SubstitutableOLS, fit_ols
        rng = np.random.default_rng(13)
        df = self._frame(200, rng)
        formula = 'response ~ x + s + x:s'
        assert SubstitutableOLS(formula, df).fit().ssr == pytest.approx(
            fit_ols(formula, df).ssr)

    def test_llf_matches_statsmodels(self):
        """`fit().llf` is statsmodels' Gaussian log-likelihood for the same
        design."""
        from iblnm.analysis import SubstitutableOLS, fit_ols
        rng = np.random.default_rng(13)
        df = self._frame(200, rng)
        formula = 'response ~ x + s + x:s'
        assert SubstitutableOLS(formula, df).fit().llf == pytest.approx(
            fit_ols(formula, df).llf)

    def test_rank_deficient_substitution_returns_none(self):
        """A constant substituted column collapses x and x:s, making the design
        rank-deficient; r2 returns None rather than raising."""
        from iblnm.analysis import SubstitutableOLS
        rng = np.random.default_rng(3)
        df = self._frame(120, rng)
        engine = SubstitutableOLS('response ~ x + s + x:s', df)
        assert engine.r2(substitution={'x': np.ones(120)}) is None

    def test_rank_deficient_term_scoped_substitution_returns_none(self):
        """A constant s written into the x:s term alone makes that column a
        copy of x, so the design is rank-deficient; the term-scoped swap
        returns None like any other degenerate refit rather than raising out
        of the solver."""
        from iblnm.analysis import SubstitutableOLS
        rng = np.random.default_rng(10)
        df = self._frame(120, rng)
        engine = SubstitutableOLS('response ~ x + s + x:s', df)
        assert engine.r2(substitution={'s': np.ones(120)},
                         terms=['x:s']) is None

    def test_substituting_unknown_key_raises(self):
        """A key that names neither a design column nor a stored factor has
        nothing to replace; silently ignoring it would return the unswapped
        R² as if the swap had happened."""
        from iblnm.analysis import SubstitutableOLS
        rng = np.random.default_rng(9)
        df = self._frame(100, rng)
        engine = SubstitutableOLS('response ~ x + s + x:s', df)
        with pytest.raises(ValueError):
            engine.r2(substitution={'nonexistent': rng.normal(0, 1, 100)})

    def test_substituting_transform_token_raises(self):
        """A predictor whose interaction partner is an in-formula transform
        with no main-effect column of its own is neither a data column nor a
        design column, so substituting the raw predictor raises."""
        from iblnm.analysis import SubstitutableOLS
        rng = np.random.default_rng(4)
        df = self._frame(100, rng)
        df['z'] = rng.uniform(1, 5, 100)
        engine = SubstitutableOLS('response ~ x + x:np.log(z)', df)
        with pytest.raises(ValueError):
            engine.r2(substitution={'x': rng.normal(0, 1, 100)})


class TestSubstitutableLogit:
    @staticmethod
    def _frame(n, rng):
        """Frame with two continuous predictors and a binary response drawn
        from a logistic model of them, with no separation."""
        x = rng.normal(0, 1, n)
        s = rng.normal(0, 1, n)
        p = 1 / (1 + np.exp(-(0.3 + 0.8 * x - 0.5 * s)))
        return pd.DataFrame({'x': x, 's': s,
                             'response': (rng.uniform(size=n) < p).astype(float)})

    def test_matches_firthmodels_and_statsmodels_logit(self):
        """Coefficients are firthmodels' Firth estimates
        (`FirthLogisticRegression.coef_` / `.intercept_`, firthmodels 0.8.2),
        and on 500 unseparated trials lie close to the unpenalized maximum
        likelihood ones, since the Firth shrinkage is of order 1/n."""
        import statsmodels.formula.api as smf
        from firthmodels import FirthLogisticRegression
        from iblnm.analysis import SubstitutableLogit
        rng = np.random.default_rng(0)
        df = self._frame(500, rng)

        got = SubstitutableLogit('response ~ x + s', df).fit()
        firth = FirthLogisticRegression(
            backend='numpy', max_iter=100, gtol=1e-10, xtol=1e-10,
        ).fit(df[['x', 's']].to_numpy(), df['response'].to_numpy())
        logit = smf.logit('response ~ x + s', df).fit(disp=0)

        assert got.params.to_numpy() == pytest.approx(
            [firth.intercept_, *firth.coef_], abs=1e-4)
        assert got.llf == pytest.approx(firth.loglik_, abs=1e-6)
        assert got.params.to_numpy() == pytest.approx(
            logit.params.to_numpy(), abs=0.05)

    def test_all_correct_level_gives_finite_estimates(self):
        """A contrast level where every trial is correct separates the
        outcome: maximum likelihood runs its coefficient off to infinity, and
        the Firth penalty holds it finite — what lets contrast stay
        categorical in the accuracy models."""
        import statsmodels.formula.api as smf
        from statsmodels.tools.sm_exceptions import ConvergenceWarning
        from iblnm.analysis import SubstitutableLogit
        rng = np.random.default_rng(1)
        n = 300
        df = pd.DataFrame({'c': rng.choice([0.0, 0.25, 1.0], n),
                           'x': rng.normal(0, 1, n)})
        df['response'] = (rng.uniform(size=n) < 0.6).astype(float)
        df.loc[df['c'] == 1.0, 'response'] = 1.0

        got = SubstitutableLogit('response ~ C(c) + x', df).fit()

        assert np.isfinite(got.params).all()
        assert np.isfinite(got.bse).all()
        with pytest.warns(ConvergenceWarning):
            unpenalized = smf.logit('response ~ C(c) + x', df).fit(
                disp=0, maxiter=100)
        assert (abs(unpenalized.params['C(c)[T.1.0]'])
                > 5 * abs(got.params['C(c)[T.1.0]']))

    def test_delta_r2_is_deviance_explained(self):
        """Fed two nested fits, `dropone_delta_r2`'s ΔR² is the penalized
        log-likelihood gain over minus the intercept-only one — the deviance
        explained the causal tables report in the `delta_r2` column."""
        from iblnm.analysis import SubstitutableLogit, dropone_delta_r2
        rng = np.random.default_rng(2)
        df = self._frame(400, rng)
        reference = SubstitutableLogit('response ~ x + s', df).fit()
        reduced = SubstitutableLogit('response ~ s', df).fit()
        null = SubstitutableLogit('response ~ 1', df).fit()

        out = dropone_delta_r2(
            {'x': ((reference.rsquared, reference.df_model, reference.llf),
                   (reduced.rsquared, reduced.df_model, reduced.llf))},
            n_obs=len(df))

        assert out['delta_r2'].iloc[0] == pytest.approx(
            (reference.llf - reduced.llf) / -null.llf, rel=1e-10)

    def test_rank_deficient_substitution_returns_none(self):
        """A constant swapped in for x duplicates the intercept; the refit
        returns None, as SubstitutableOLS does, rather than raising."""
        from iblnm.analysis import SubstitutableLogit
        rng = np.random.default_rng(3)
        df = self._frame(120, rng)
        engine = SubstitutableLogit('response ~ x + s', df)
        assert engine.fit(substitution={'x': np.ones(120)}) is None


class TestPermutationNullLikelihoodRatio:
    @staticmethod
    def _focal_frame(n, rng):
        """Focal frame where response is a strong linear function of x."""
        x = rng.normal(0, 1, n)
        z = rng.normal(0, 1, n)
        return pd.DataFrame(
            {'x': x, 'z': z, 'response': 2 * x + 0.3 * z + rng.normal(0, 0.1, n)})

    @staticmethod
    def _donor_frame(n, rng):
        """Donor frame carrying both predictor columns, unrelated to the focal."""
        return pd.DataFrame({'x': rng.normal(0, 1, n), 'z': rng.normal(0, 1, n)})

    @staticmethod
    def _scorable_ratios(focal, donors, predictor='x',
                         full='response ~ x + z', reduced='response ~ z'):
        """Hand-built scorable-donor likelihood ratios: for each donor, swap
        the first ``len(focal)`` values of its ``predictor`` into the focal
        frame and take n · log(RSS reduced / RSS full) from two statsmodels
        fits."""
        from iblnm.analysis import fit_ols
        ratios = []
        for donor in donors:
            swapped = focal.copy()
            swapped[predictor] = donor[predictor].iloc[:len(focal)].to_numpy()
            ratios.append(len(focal) * np.log(
                fit_ols(reduced, swapped).ssr / fit_ols(full, swapped).ssr))
        return ratios

    def test_null_is_one_entry_per_donor(self):
        """Two scorable donors give a length-2 null holding those two donors'
        likelihood ratios in donor order — the pool as computed, unresampled."""
        from iblnm.analysis import permutation_null_likelihood_ratio
        rng = np.random.default_rng(0)
        focal = self._focal_frame(100, rng)
        donors = [pd.DataFrame({'x': rng.normal(0, 1, 100)}) for _ in range(2)]
        expected = self._scorable_ratios(focal, donors)
        nulls, _ = permutation_null_likelihood_ratio(
            focal, donors, {'x': ('{response} ~ x + z', '{response} ~ z')},
            rng=np.random.default_rng(5))
        assert nulls['x'] == pytest.approx(expected)

    def test_null_delta_r2_is_swapped_reference_r2_less_reduced_r2(self):
        """Beside the ratios, each donor's null ΔR² is the R² of the reference
        refit with that donor's x swapped in, less the reduced model's R²,
        which the swap does not touch."""
        from iblnm.analysis import fit_ols, permutation_null_likelihood_ratio
        rng = np.random.default_rng(0)
        focal = self._focal_frame(100, rng)
        donors = [pd.DataFrame({'x': rng.normal(0, 1, 100)}) for _ in range(2)]
        reduced_r2 = fit_ols('response ~ z', focal).rsquared
        expected = [fit_ols('response ~ x + z', focal.assign(
            x=donor['x'].to_numpy())).rsquared - reduced_r2 for donor in donors]
        _, delta_r2 = permutation_null_likelihood_ratio(
            focal, donors, {'x': ('{response} ~ x + z', '{response} ~ z')},
            rng=np.random.default_rng(5))
        assert delta_r2['x'] == pytest.approx(expected)

    def test_returns_one_null_per_predictor(self):
        """Two dropped predictors scored over one donor list: one key each,
        each holding that predictor's own three donor ratios."""
        from iblnm.analysis import permutation_null_likelihood_ratio
        rng = np.random.default_rng(6)
        focal = self._focal_frame(100, rng)
        donors = [self._donor_frame(100, rng) for _ in range(3)]
        nulls, _ = permutation_null_likelihood_ratio(
            focal, donors,
            {'x': ('{response} ~ x + z', '{response} ~ z'),
             'z': ('{response} ~ x + z', '{response} ~ x')},
            rng=np.random.default_rng(0))
        assert set(nulls) == {'x', 'z'}
        for predictor, reduced in [('x', 'response ~ z'), ('z', 'response ~ x')]:
            assert nulls[predictor] == pytest.approx(self._scorable_ratios(
                focal, donors, predictor, reduced=reduced))

    def test_degenerate_donor_is_skipped_per_predictor(self):
        """A donor whose x is constant is rank-deficient for the dropped x and
        skipped there, while its z still donates to the dropped z."""
        from iblnm.analysis import permutation_null_likelihood_ratio
        rng = np.random.default_rng(7)
        focal = self._focal_frame(120, rng)
        donors = [self._donor_frame(120, rng),
                  self._donor_frame(120, rng).assign(x=np.ones(120)),
                  self._donor_frame(120, rng)]
        nulls, _ = permutation_null_likelihood_ratio(
            focal, donors,
            {'x': ('{response} ~ x + z', '{response} ~ z'),
             'z': ('{response} ~ x + z', '{response} ~ x')},
            rng=np.random.default_rng(0))
        assert nulls['x'].shape == (2,)
        assert nulls['z'].shape == (3,)

    def test_predictor_without_scorable_donor_is_empty_alone(self):
        """Every donor's x is constant, so the dropped x gets an empty null
        while the dropped z, scorable on the same donors, is filled."""
        from iblnm.analysis import permutation_null_likelihood_ratio
        rng = np.random.default_rng(8)
        focal = self._focal_frame(120, rng)
        donors = [self._donor_frame(120, rng).assign(x=np.full(120, fill))
                  for fill in (1.0, 3.0)]
        nulls, _ = permutation_null_likelihood_ratio(
            focal, donors,
            {'x': ('{response} ~ x + z', '{response} ~ z'),
             'z': ('{response} ~ x + z', '{response} ~ x')},
            rng=np.random.default_rng(0))
        assert nulls['x'].shape == (0,)
        assert nulls['z'].shape == (2,)

    def test_engines_built_once_each(self, monkeypatch):
        """One engine per distinct formula, however many labels name it and
        however many donors are scored: the shared reference and two reduced
        models."""
        from iblnm import analysis
        rng = np.random.default_rng(9)
        focal = self._focal_frame(100, rng)
        donors = [self._donor_frame(100, rng) for _ in range(4)]
        built = []
        real_init = analysis.SubstitutableOLS.__init__

        def counting_init(self, formula, df):
            built.append(formula)
            real_init(self, formula, df)

        monkeypatch.setattr(analysis.SubstitutableOLS, '__init__',
                            counting_init)
        analysis.permutation_null_likelihood_ratio(
            focal, donors,
            {'x': ('{response} ~ x + z', '{response} ~ z'),
             'z': ('{response} ~ x + z', '{response} ~ x')},
            rng=np.random.default_rng(0))
        assert len(built) == 3

    def test_every_swapped_fit_uses_all_focal_rows(self):
        """Donors of 200, 300 and 400 rows against a 300-row focal frame: the
        200-row donor cannot cover the focal trials and is not used, and each
        of the other two is a fit on all 300 focal rows with the donor's first
        300 values swapped in."""
        from iblnm.analysis import permutation_null_likelihood_ratio
        rng = np.random.default_rng(1)
        focal = self._focal_frame(300, rng)
        donors = [pd.DataFrame({'x': rng.normal(0, 1, n)})
                  for n in (200, 300, 400)]
        expected = self._scorable_ratios(focal, donors[1:])
        nulls, _ = permutation_null_likelihood_ratio(
            focal, donors, {'x': ('{response} ~ x + z', '{response} ~ z')},
            rng=np.random.default_rng(0))
        assert nulls['x'].shape == (2,)
        assert nulls['x'] == pytest.approx(expected)

    def test_unrelated_donors_give_small_null_well_below_focal(self):
        """Donors whose x is unrelated to the focal response yield a null whose
        every value is far below the focal in-sample likelihood ratio."""
        from iblnm.analysis import fit_ols, permutation_null_likelihood_ratio
        rng = np.random.default_rng(0)
        focal = self._focal_frame(200, rng)
        donors = [pd.DataFrame({'x': rng.normal(0, 1, 200)}) for _ in range(3)]
        focal_ratio = len(focal) * np.log(
            fit_ols('response ~ z', focal).ssr
            / fit_ols('response ~ x + z', focal).ssr)
        nulls, _ = permutation_null_likelihood_ratio(
            focal, donors, {'x': ('{response} ~ x + z', '{response} ~ z')},
            rng=np.random.default_rng(0))
        assert nulls['x'].shape == (3,)
        assert (nulls['x'] < 0.1 * focal_ratio).all()

    def test_degenerate_donor_adds_no_value(self):
        """A donor whose swapped predictor column is constant is rank-deficient
        and dropped, so the null holds the two scorable donors alone."""
        from iblnm.analysis import permutation_null_likelihood_ratio
        rng = np.random.default_rng(2)
        focal = self._focal_frame(120, rng)
        scorable = [pd.DataFrame({'x': rng.normal(0, 1, 120)}) for _ in range(2)]
        donors = [scorable[0], pd.DataFrame({'x': np.ones(120)}), scorable[1]]
        expected = self._scorable_ratios(focal, scorable)
        nulls, _ = permutation_null_likelihood_ratio(
            focal, donors, {'x': ('{response} ~ x + z', '{response} ~ z')},
            rng=np.random.default_rng(0))
        assert nulls['x'] == pytest.approx(expected)

    def test_no_scorable_donor_returns_empty(self):
        """When every donor's swapped column is constant (all rank-deficient),
        no donor is scorable and the returned vector is empty."""
        from iblnm.analysis import permutation_null_likelihood_ratio
        rng = np.random.default_rng(2)
        focal = self._focal_frame(120, rng)
        donors = [pd.DataFrame({'x': np.ones(120)}),
                  pd.DataFrame({'x': np.full(120, 3.0)})]
        nulls, _ = permutation_null_likelihood_ratio(
            focal, donors, {'x': ('{response} ~ x + z', '{response} ~ z')},
            rng=np.random.default_rng(0))
        assert nulls['x'].shape == (0,)

    def test_interaction_key_scores_like_a_main_effect_key(self):
        """A `formulas` key naming an interaction term is scorable: its donor
        values are built from the term's constituent columns, so the returned
        null has the same length as a main-effect key's."""
        from iblnm.analysis import permutation_null_likelihood_ratio
        rng = np.random.default_rng(3)
        focal = self._focal_frame(120, rng)
        donors = [self._donor_frame(120, rng) for _ in range(3)]
        nulls, _ = permutation_null_likelihood_ratio(
            focal, donors,
            {'x': ('{response} ~ x + z', '{response} ~ z'),
             'x:z': ('{response} ~ x + z + x:z', '{response} ~ x + z')},
            rng=np.random.default_rng(0))
        assert nulls['x:z'].shape == nulls['x'].shape == (3,)

    def test_interaction_key_swaps_the_donor_product(self):
        """The values swapped in for an interaction key are the elementwise
        product of the donor's constituent columns, cut to the focal length:
        the null matches a ratio hand-built by writing that product into the
        focal design's `x:z` column."""
        from iblnm.analysis import fit_ols, permutation_null_likelihood_ratio
        rng = np.random.default_rng(4)
        focal = self._focal_frame(100, rng)
        donor = self._donor_frame(140, rng)
        hand = focal.assign(
            xz=(donor['x'] * donor['z']).to_numpy()[:len(focal)])
        expected = len(focal) * np.log(
            fit_ols('response ~ x + z', hand).ssr
            / fit_ols('response ~ x + z + xz', hand).ssr)
        nulls, _ = permutation_null_likelihood_ratio(
            focal, [donor],
            {'x:z': ('{response} ~ x + z + x:z', '{response} ~ x + z')},
            rng=np.random.default_rng(0))
        assert nulls['x:z'] == pytest.approx(expected)

    def test_swapped_names_the_donor_variables_of_a_label(self):
        """`swapped=['b']` on the `b:C(c)` label: the donor supplies `b` alone,
        written into the interaction columns against the focal contrast
        dummies, and the focal `b` main effect stays — the null matches a
        ratio hand-built from those two products."""
        from iblnm.analysis import fit_ols, permutation_null_likelihood_ratio
        rng = np.random.default_rng(15)
        n = 150
        focal = pd.DataFrame({'c': rng.choice([0.0, 6.25, 12.5], n),
                              'b': rng.normal(0, 1, n)})
        focal['response'] = focal['b'] * focal['c'] + rng.normal(0, 1, n)
        donor = pd.DataFrame({'b': rng.normal(0, 1, n)})
        hand = focal.assign(d1=donor['b'] * (focal['c'] == 6.25),
                            d2=donor['b'] * (focal['c'] == 12.5))
        expected = 2 * (fit_ols('response ~ C(c) + b + d1 + d2', hand).llf
                        - fit_ols('response ~ C(c) + b', focal).llf)
        nulls, _ = permutation_null_likelihood_ratio(
            focal, [donor],
            {'b:C(c)': ('{response} ~ C(c) + b + b:C(c)',
                        '{response} ~ C(c) + b')},
            rng=np.random.default_rng(0), swapped=['b'])
        assert nulls['b:C(c)'] == pytest.approx([expected])

    def test_logit_engine_scores_a_binary_outcome(self):
        """`engine=SubstitutableLogit` refits a 0/1 outcome by Firth logistic
        regression: each donor's ratio is twice the penalized log-likelihood
        gain of the swapped reference over the reduced model, finite and
        non-negative."""
        from iblnm.analysis import (SubstitutableLogit,
                                    permutation_null_likelihood_ratio)
        rng = np.random.default_rng(16)
        n = 200
        focal = pd.DataFrame({'x': rng.normal(0, 1, n), 'z': rng.normal(0, 1, n)})
        focal['response'] = (rng.uniform(size=n)
                             < 1 / (1 + np.exp(-2 * focal['x']))).astype(float)
        donors = [self._donor_frame(n, rng) for _ in range(3)]
        reduced_llf = SubstitutableLogit('response ~ z', focal).fit().llf
        expected = [
            2 * (SubstitutableLogit('response ~ x + z', focal.assign(
                x=donor['x'].to_numpy())).fit().llf - reduced_llf)
            for donor in donors]

        nulls, _ = permutation_null_likelihood_ratio(
            focal, donors, {'x': ('{response} ~ x + z', '{response} ~ z')},
            rng=np.random.default_rng(0), engine=SubstitutableLogit)

        assert nulls['x'] == pytest.approx(expected)
        assert np.isfinite(nulls['x']).all() and (nulls['x'] >= 0).all()

    def test_reduced_fit_is_computed_once_per_label(self, monkeypatch):
        """The reduced fit ignores the donor, so it is one donor-free `fit`
        call however many donors are scored."""
        from iblnm import analysis
        rng = np.random.default_rng(11)
        focal = self._focal_frame(100, rng)
        donors = [self._donor_frame(n, rng) for n in (100, 100, 140)]
        donor_free = []
        real_fit = analysis.SubstitutableOLS.fit

        def counting_fit(self, substitution=None, terms=None):
            if substitution is None:
                donor_free.append(self)
            return real_fit(self, substitution, terms)

        monkeypatch.setattr(analysis.SubstitutableOLS, 'fit', counting_fit)
        analysis.permutation_null_likelihood_ratio(
            focal, donors,
            {'x:z': ('{response} ~ x + z + x:z', '{response} ~ x + z')},
            rng=np.random.default_rng(0))
        assert len(donor_free) == 1

    def test_each_label_is_swapped_into_its_own_reference(self):
        """Two labels naming different references: `x` is scored in the
        interaction-free model, so its null matches a ratio hand-built there
        and not one built in the model `x:z` names."""
        from iblnm.analysis import permutation_null_likelihood_ratio
        rng = np.random.default_rng(12)
        focal = self._focal_frame(100, rng)
        donors = [self._donor_frame(100, rng) for _ in range(3)]
        nulls, _ = permutation_null_likelihood_ratio(
            focal, donors,
            {'x': ('{response} ~ x + z', '{response} ~ z'),
             'x:z': ('{response} ~ x + z + x:z', '{response} ~ x + z')},
            rng=np.random.default_rng(0))
        assert nulls['x'] == pytest.approx(self._scorable_ratios(focal, donors))
        assert nulls['x'] != pytest.approx(self._scorable_ratios(
            focal, donors, full='response ~ x + z + x:z'))


class TestMakeTimeGrid:
    def test_spans_half_open_interval(self):
        from iblnm.analysis import make_time_grid
        tvec = make_time_grid(0.0, 1.0, 0.25)
        np.testing.assert_allclose(tvec, [0.0, 0.25, 0.5, 0.75])


class TestMakeLags:
    def test_integer_centred_length(self):
        from iblnm.analysis import make_lags
        lags = make_lags(50)
        assert np.issubdtype(lags.dtype, np.integer)
        assert len(lags) == 50
        assert lags[0] == -25
        assert lags[-1] == 24


class TestTimesToIndices:
    def test_nearest_bin(self):
        from iblnm.analysis import times_to_indices
        tvec = np.arange(0.0, 1.0, 0.1)
        # 0.34 rounds to bin 3 (0.3), 0.66 rounds to bin 7 (0.7)
        idx = times_to_indices(np.array([0.34, 0.66]), tvec)
        np.testing.assert_array_equal(idx, [3, 7])

    def test_clip_bounds(self):
        from iblnm.analysis import times_to_indices
        tvec = np.arange(0.0, 1.0, 0.1)
        idx = times_to_indices(np.array([-5.0, 5.0]), tvec, clip=True)
        np.testing.assert_array_equal(idx, [0, tvec.size])


class TestMakeEventRegressor:
    def test_event_lands_on_nearest_bin(self):
        from iblnm.analysis import make_event_regressor
        tvec = np.arange(0.0, 1.0, 0.1)
        reg = make_event_regressor(np.array([0.52]), tvec)
        assert reg.shape == (tvec.size,)
        assert reg[5] == 1.0
        assert reg.sum() == 1.0

    def test_events_outside_grid_dropped(self):
        from iblnm.analysis import make_event_regressor
        tvec = np.arange(0.0, 1.0, 0.1)
        reg = make_event_regressor(np.array([-1.0, 0.3, 2.0]), tvec)
        assert reg.sum() == 1.0
        assert reg[3] == 1.0


class TestLagExpand:
    def test_impulse_shifts_by_lag(self):
        from iblnm.analysis import lag_expand
        reg = np.zeros(10)
        reg[5] = 1.0
        lags = np.array([-2, 0, 3])
        out = lag_expand(reg, lags)
        assert out.shape == (10, 3)
        # positive lag shifts the 1.0 later in time
        assert out[3, 0] == 1.0   # lag -2 -> index 3
        assert out[5, 1] == 1.0   # lag 0 -> index 5
        assert out[8, 2] == 1.0   # lag +3 -> index 8
        # exactly one nonzero per column, vacated entries zero
        np.testing.assert_array_equal(out.sum(axis=0), [1.0, 1.0, 1.0])

    def test_positive_lag_drops_off_grid(self):
        from iblnm.analysis import lag_expand
        reg = np.zeros(6)
        reg[5] = 1.0
        out = lag_expand(reg, np.array([2]))
        # impulse shifted past the end is zero-filled away
        assert out.sum() == 0.0


class TestRaisedCosineBasis:
    def test_shape_and_nonnegative(self):
        from iblnm.analysis import raised_cosine_basis
        n_basis, duration, dt = 5, 1.0, 0.1
        basis = raised_cosine_basis(n_basis, duration, 0.05, dt)
        assert basis.shape == (int(np.ceil(duration / dt)), n_basis)
        assert (basis >= 0).all()

    def test_nonpositive_offset_raises(self):
        from iblnm.analysis import raised_cosine_basis
        with pytest.raises(ValueError):
            raised_cosine_basis(5, 1.0, 0.0, 0.1)


class TestMakeTrialConstant:
    def test_value_held_inside_interval_zero_outside(self):
        from iblnm.analysis import make_trial_constant
        tvec = np.arange(0.0, 1.0, 0.1)
        trials = pd.DataFrame(
            {"intervals_0": [0.2, 0.6], "intervals_1": [0.4, 0.8], "x": [5.0, 9.0]}
        )
        values = make_trial_constant(trials, "x", tvec)
        assert values.shape == (tvec.size,)
        # bins inside trial 0's interval [0.2, 0.4) carry its value
        assert values[2] == 5.0
        assert values[3] == 5.0
        # bins inside trial 1's interval [0.6, 0.8) carry its value
        assert values[6] == 9.0
        assert values[7] == 9.0
        # bins outside any interval are zero
        assert values[0] == 0.0
        assert values[5] == 0.0
        assert values[9] == 0.0


class TestInterpolateToGrid:
    def test_linear_series_recovered_interior_nan_outside(self):
        from iblnm.analysis import interpolate_to_grid
        src_t = np.linspace(0.0, 1.0, 6)
        series = pd.Series(2.0 * src_t + 1.0, index=src_t)
        # grid extends past the source support on both ends
        tvec = np.array([-0.2, 0.25, 0.5, 0.75, 1.3])
        out = interpolate_to_grid(series, tvec)
        assert out.shape == (tvec.size,)
        # a linear input is reproduced exactly by quadratic interpolation
        np.testing.assert_allclose(out[1:4], 2.0 * tvec[1:4] + 1.0)
        # samples outside [0, 1] have no support
        assert np.isnan(out[0])
        assert np.isnan(out[-1])


class TestBuildContinuousBlock:
    def test_unlagged_matches_resampled_signal(self):
        from iblnm.analysis import build_continuous_block, interpolate_to_grid
        src_t = np.linspace(0.0, 1.0, 6)
        series = pd.Series(2.0 * src_t + 1.0, index=src_t)
        tvec = np.array([0.25, 0.5, 0.75])
        out = build_continuous_block(series, tvec, lags=None)
        assert out.shape == (tvec.size,)
        np.testing.assert_allclose(out, interpolate_to_grid(series, tvec))

    def test_lagged_shifts_resampled_signal_per_column(self):
        from iblnm.analysis import build_continuous_block, interpolate_to_grid
        src_t = np.linspace(0.0, 2.0, 21)
        series = pd.Series(src_t**2, index=src_t)
        tvec = np.linspace(0.2, 1.8, 9)
        lags = np.array([-2, 0, 3])
        resampled = interpolate_to_grid(series, tvec)
        out = build_continuous_block(series, tvec, lags=lags)
        assert out.shape == (tvec.size, lags.size)
        # column j is the resampled signal shifted by lags[j] (zero-padded)
        np.testing.assert_allclose(out[:3, 0], resampled[2:5])   # lag -2
        np.testing.assert_allclose(out[:, 1], resampled)         # lag 0
        np.testing.assert_allclose(out[3:, 2], resampled[:-3])   # lag +3
        np.testing.assert_array_equal(out[-2:, 0], 0.0)          # vacated tail
        np.testing.assert_array_equal(out[:3, 2], 0.0)           # vacated head


class TestRaisedCosineExpand:
    def test_single_impulse_superposes_to_basis(self):
        from iblnm.analysis import raised_cosine_basis, raised_cosine_expand
        n_basis, duration, offset, dt = 4, 1.0, 0.05, 0.1
        tvec = np.arange(0.0, 3.0, dt)
        impulse_idx = 5
        regressor = np.zeros(tvec.size)
        regressor[impulse_idx] = 1.0
        block = raised_cosine_expand(regressor, tvec, n_basis, duration, offset)
        assert block.shape == (tvec.size, n_basis)
        # column superposition equals the basis placed at the impulse (truncated)
        basis = raised_cosine_basis(n_basis, duration, offset, dt)
        n_kernel = basis.shape[0]
        expected = np.zeros(tvec.size)
        expected[impulse_idx:impulse_idx + n_kernel] = basis.sum(axis=1)
        np.testing.assert_allclose(block.sum(axis=1), expected)


class TestBuildDesignMatrix:
    def test_spans_and_block_recovery(self):
        from iblnm.analysis import build_design_matrix
        n_rows = 4
        a = np.arange(n_rows * 3).reshape(n_rows, 3).astype(float)
        b = np.arange(n_rows).astype(float)  # 1-D, promoted to one column
        c = np.arange(n_rows * 2).reshape(n_rows, 2).astype(float)
        matrix, slices = build_design_matrix({'a': a, 'b': b, 'c': c})
        assert matrix.shape == (n_rows, 6)
        assert slices == {'a': slice(0, 3), 'b': slice(3, 4), 'c': slice(4, 6)}
        # each block is recoverable by its span
        np.testing.assert_array_equal(matrix[:, slices['a']], a)
        np.testing.assert_array_equal(matrix[:, slices['b']], b[:, None])
        np.testing.assert_array_equal(matrix[:, slices['c']], c)


class TestDeviationCode:
    def test_two_levels_map_to_plus_minus_half(self):
        from iblnm.analysis import deviation_code
        codes = deviation_code(['contra', 'ipsi', 'contra'], 'contra')
        np.testing.assert_array_equal(codes, [0.5, -0.5, 0.5])


class TestBuildEventBlocks:
    def _identity_expander(self):
        # expander that returns the 1-D event train as a single column, so block
        # heights are directly readable at event bins
        return lambda regressor: regressor[:, None]

    def test_baseline_unit_heights_and_modulator_values(self):
        from iblnm.analysis import build_event_blocks
        tvec = np.arange(0.0, 1.0, 0.1)
        event_times = np.array([0.2, 0.5])
        contrast = np.array([0.25, -0.75])  # already mean-centered by the caller
        blocks = build_event_blocks(
            event_times, tvec, self._identity_expander(),
            modulators={'contrast': contrast}, name='stimOnTrigger_times',
        )
        assert set(blocks) == {'stimOnTrigger_times|baseline', 'stimOnTrigger_times|contrast'}
        baseline = blocks['stimOnTrigger_times|baseline'][:, 0]
        # unit height at each event bin (0.2 -> 2, 0.5 -> 5), zero elsewhere
        assert baseline[2] == 1.0 and baseline[5] == 1.0
        assert baseline.sum() == 2.0
        mod = blocks['stimOnTrigger_times|contrast'][:, 0]
        assert mod[2] == 0.25 and mod[5] == -0.75

    def test_interaction_block_is_product_of_modulators(self):
        from iblnm.analysis import build_event_blocks
        tvec = np.arange(0.0, 1.0, 0.1)
        event_times = np.array([0.2, 0.5])
        side = np.array([0.5, -0.5])
        contrast = np.array([0.25, -0.75])
        blocks = build_event_blocks(
            event_times, tvec, self._identity_expander(),
            modulators={'side': side, 'contrast': contrast},
            interactions=[('side', 'contrast')], name='stimOnTrigger_times',
        )
        assert 'stimOnTrigger_times|side:contrast' in blocks
        inter = blocks['stimOnTrigger_times|side:contrast'][:, 0]
        # height at each event bin equals the product of the two modulators
        assert inter[2] == 0.5 * 0.25
        assert inter[5] == -0.5 * -0.75

    def test_split_replicates_block_set_per_level(self):
        from iblnm.analysis import build_event_blocks
        tvec = np.arange(0.0, 1.0, 0.1)
        event_times = np.array([0.2, 0.5, 0.7])
        contrast = np.array([0.25, -0.75, 0.5])
        split = pd.Series([1, -1, 1], name='feedbackType')
        blocks = build_event_blocks(
            event_times, tvec, self._identity_expander(),
            modulators={'contrast': contrast}, split=split, name='feedback_times',
        )
        assert set(blocks) == {
            'feedback_times|feedbackType=-1|baseline',
            'feedback_times|feedbackType=-1|contrast',
            'feedback_times|feedbackType=1|baseline',
            'feedback_times|feedbackType=1|contrast',
        }
        # the +1 group fires only at its events (0.2 -> bin 2, 0.7 -> bin 7)
        pos = blocks['feedback_times|feedbackType=1|baseline'][:, 0]
        assert pos[2] == 1.0 and pos[7] == 1.0 and pos[5] == 0.0
        # its modulator carries that group's contrasts only
        pos_mod = blocks['feedback_times|feedbackType=1|contrast'][:, 0]
        assert pos_mod[2] == 0.25 and pos_mod[7] == 0.5
        # the -1 group fires only at its single event (0.5 -> bin 5)
        neg = blocks['feedback_times|feedbackType=-1|baseline'][:, 0]
        assert neg[5] == 1.0 and neg.sum() == 1.0


class TestFitEncodingModel:
    def test_recovers_coefficients_and_unit_r2(self):
        from iblnm.analysis import fit_encoding_model
        rng = np.random.default_rng(0)
        n = 400
        design = rng.standard_normal((n, 4))
        b_true = np.array([2.0, -1.0, 0.5, 3.0])
        target = pd.Series(design @ b_true, index=np.arange(n) * 0.1)
        slices = {'a': slice(0, 1), 'b': slice(1, 2),
                  'c': slice(2, 3), 'd': slice(3, 4)}
        fit = fit_encoding_model(design, target, slices, alphas=[1e-6], cv=5)
        recovered = fit.coefficients.flatten() / fit.scaler.scale_
        np.testing.assert_allclose(recovered, b_true, atol=1e-3)
        assert fit.r2 > 0.999

    def test_alpha_selected_from_grid(self):
        from iblnm.analysis import fit_encoding_model
        rng = np.random.default_rng(1)
        n = 300
        design = rng.standard_normal((n, 3))
        signal = design @ np.array([1.0, 0.0, -2.0])
        target = pd.Series(signal + rng.standard_normal(n),
                           index=np.arange(n) * 0.1)
        slices = {'a': slice(0, 1), 'b': slice(1, 2), 'c': slice(2, 3)}
        alphas = [1e-3, 1.0, 1e3]
        fit = fit_encoding_model(design, target, slices, alphas=alphas, cv=5)
        assert fit.alpha in alphas

    def test_kernels_to_frame_structure_and_backtransform(self):
        from iblnm.analysis import fit_encoding_model
        rng = np.random.default_rng(2)
        n, dt = 300, 0.1
        event = rng.standard_normal((n, 3))  # FIR event block, 3 lags
        cont = rng.standard_normal((n, 1))   # continuous block, scalar
        design = np.concatenate([event, cont], axis=1)
        b_true = np.array([1.0, -0.5, 2.0, 0.7])
        target = pd.Series(design @ b_true, index=np.arange(n) * dt)
        slices = {'stimOnTrigger_times|baseline': slice(0, 3),
                  'wheel_velocity': slice(3, 4)}
        fit = fit_encoding_model(design, target, slices, alphas=[1e-6], cv=5)
        frame = fit.kernels_to_frame()
        assert list(frame.columns) == [
            'term', 'level', 'modulator', 'lag', 'time', 'coef']
        # FIR event block: one row per lag, time = lag * dt, baseline modulator
        event_rows = frame[frame['term'] == 'stimOnTrigger_times']
        assert len(event_rows) == 3
        assert event_rows['modulator'].unique().tolist() == ['baseline']
        np.testing.assert_allclose(
            event_rows['time'].values, np.array([0, 1, 2]) * dt)
        np.testing.assert_allclose(event_rows['coef'].values, b_true[:3], atol=1e-3)
        # continuous block: a single scalar row with NaN lag/time
        cont_rows = frame[frame['term'] == 'wheel_velocity']
        assert len(cont_rows) == 1
        assert cont_rows['lag'].isna().all() and cont_rows['time'].isna().all()
        np.testing.assert_allclose(cont_rows['coef'].values, b_true[3:], atol=1e-3)


class TestEncodingConfig:
    """Structural checks on the encoding-model constants and default term spec."""

    def test_scalar_constants(self):
        from iblnm import config
        assert config.ENCODING_DT == 0.1
        assert config.ENCODING_CV == 5
        assert config.ENCODING_POSE_KEYPOINTS == ['paw_l', 'paw_r', 'nose']

    def test_term_spec_events(self):
        from iblnm import config
        assert set(config.ENCODING_TERMS) == {
            'stimOnTrigger_times', 'firstMovement_times', 'response_times',
            'feedback_times', 'goCue_times'}

    def test_stimon_interaction(self):
        from iblnm import config
        assert ('side', 'contrast') in config.ENCODING_TERMS['stimOnTrigger_times']['interactions']

    def test_feedback_split_by(self):
        from iblnm import config
        assert config.ENCODING_TERMS['feedback_times']['split_by'] == 'feedbackType'

    def test_modulator_types(self):
        from iblnm import config
        mods = config.ENCODING_TERMS['stimOnTrigger_times']['modulators']
        assert mods['side'] == 'categorical'
        assert mods['contrast'] == 'continuous'


def _synthetic_encoding_trials(n_trials=24, isi=2.5, seed=0):
    """Synthetic trials table driving the default ENCODING_TERMS coding.

    Trials are evenly spaced by ``isi`` seconds, each carrying the five model
    events plus the categorical/parametric columns the term spec reads. Both
    ``feedbackType`` levels appear so the feedback split yields two kernel sets,
    and ``choice`` is never 0 so ``firstMovement_times`` and ``choice_side`` stay
    defined. Returns the trials DataFrame.
    """
    rng = np.random.default_rng(seed)
    onsets = 2.0 + isi * np.arange(n_trials)
    stim_side = np.where(np.arange(n_trials) % 2 == 0, 'left', 'right')
    contrast = np.tile([0.0, 0.0625, 0.25, 1.0], n_trials // 4 + 1)[:n_trials]
    sign = np.where(stim_side == 'right', 1.0, -1.0)
    return pd.DataFrame({
        'stimOnTrigger_times': onsets,
        'goCue_times': onsets + 0.1,
        'firstMovement_times': onsets + 0.3,
        'response_times': onsets + 0.5,
        'feedback_times': onsets + 0.7,
        'intervals_0': onsets - 0.5,
        'intervals_1': onsets + 2.0,
        'stim_side': stim_side,
        'choice': rng.choice([-1, 1], n_trials),
        'feedbackType': np.where(np.arange(n_trials) % 2 == 0, 1, -1),
        'contrast': contrast,
        'signed_contrast': contrast * sign,
        'probabilityLeft': 0.5,
    })


class TestBuildEncodingDesign:
    """The script's ONE-free build+code step composes the default term spec."""

    def _design(self):
        from scripts.encoding import build_encoding_design
        from iblnm.analysis import make_lags, lag_expand
        from iblnm.config import ENCODING_N_LAGS
        from functools import partial

        trials = _synthetic_encoding_trials()
        t = np.arange(0.0, 60.0, 1 / 30)
        target = pd.Series(np.sin(t) + 0.1 * np.arange(t.size) / t.size, index=t)
        grid = np.arange(0.0, 60.0, 0.1)
        continuous = {
            'wheel_velocity': pd.Series(np.cos(grid), index=grid),
            'paw_l_speed': pd.Series(np.abs(np.sin(grid)), index=grid),
        }
        expander = partial(lag_expand, lags=make_lags(ENCODING_N_LAGS))
        design, slices, target_grid = build_encoding_design(
            trials, target, hemisphere='l', expander=expander,
            continuous=continuous)
        return design, slices, target_grid

    def test_default_spec_composes_finite_design(self):
        from iblnm.config import ENCODING_N_LAGS
        design, slices, target_grid = self._design()

        # 13 event blocks (4 stimOn + 2 firstMovement + 2 response + 4 feedback
        # + 1 goCue), each FIR-expanded to n_lags columns, plus the two unlagged
        # continuous regressors.
        event_blocks = {name for name in slices if '|' in name}
        assert event_blocks == {
            'stimOnTrigger_times|baseline', 'stimOnTrigger_times|side',
            'stimOnTrigger_times|contrast', 'stimOnTrigger_times|side:contrast',
            'firstMovement_times|baseline', 'firstMovement_times|choice',
            'response_times|baseline', 'response_times|choice',
            'feedback_times|feedbackType=1|baseline',
            'feedback_times|feedbackType=1|contrast',
            'feedback_times|feedbackType=-1|baseline',
            'feedback_times|feedbackType=-1|contrast',
            'goCue_times|baseline',
        }
        assert design.shape == (target_grid.size, 13 * ENCODING_N_LAGS + 2)
        assert np.isfinite(design).all()

    def test_fit_returns_finite_r2(self):
        from iblnm.analysis import fit_encoding_model
        from iblnm.config import ENCODING_ALPHAS, ENCODING_CV
        design, slices, target_grid = self._design()
        fit = fit_encoding_model(
            design, target_grid, slices, ENCODING_ALPHAS, ENCODING_CV)
        assert np.isfinite(fit.r2)


class TestStateDwellTimes:
    def test_no_reset_labels_gives_state_runs(self):
        runs = state_dwell_times([1, 1, 2, 2, 2, 1])
        assert list(zip(runs['state'], runs['length'])) == [(1, 2), (2, 3), (1, 1)]

    def test_reset_label_splits_run_at_boundary(self):
        runs = state_dwell_times(
            [1, 1, 2, 2, 2, 1], reset_labels=['a', 'a', 'a', 'b', 'b', 'b'])
        assert list(zip(runs['state'], runs['length'])) == \
            [(1, 2), (2, 1), (2, 2), (1, 1)]


class TestAlignTracesAtTransitions:
    def test_windows_are_centered_and_padded(self):
        # Two state columns, values = row index and 10 * row index, so each
        # sliced window is trivially predictable.
        values = np.column_stack([np.arange(10.0), 10 * np.arange(10.0)])
        windows = align_traces_at_transitions(
            values, transition_idx=[5, 1], window=2)

        # Width 2*window+1 = 5, one window per transition, per state column.
        assert windows.shape == (2, 5, 2)

        # Interior transition (idx=5): rows 3..7, no padding.
        np.testing.assert_array_equal(windows[0, :, 0], [3, 4, 5, 6, 7])
        np.testing.assert_array_equal(windows[0, :, 1], [30, 40, 50, 60, 70])

        # Left-edge transition (idx=1): row -1 is out of range -> NaN at pos 0.
        assert np.isnan(windows[1, 0, 0])
        np.testing.assert_array_equal(windows[1, 1:, 0], [0, 1, 2, 3])

    def test_right_edge_padding(self):
        values = np.arange(6.0)
        windows = align_traces_at_transitions(
            values, transition_idx=[5], window=2)
        # idx=5, window=2: rows 3,4,5,(6),(7) -> last two out of range.
        np.testing.assert_array_equal(windows[0, :3], [3, 4, 5])
        assert np.isnan(windows[0, 3:]).all()


class TestTransitionDeltaStats:
    def test_each_window_is_zeroed_on_its_own_baseline(self):
        # Both windows step 0.2 -> 0.8 at the centre (position 2 of 5), so the
        # baseline-subtracted mean is 0 at the two baseline lags and +0.6 after.
        window = np.array([0.2, 0.2, 0.8, 0.8, 0.8]).reshape(5, 1)
        windows = np.stack([window, window])

        stats = transition_delta_stats(windows, baseline=2)

        assert stats['mean'].shape == (5, 1) and stats['sem'].shape == (5, 1)
        np.testing.assert_allclose(stats['mean'][:2, 0], 0.0)
        assert np.isclose(stats['mean'][2, 0], 0.6)
        np.testing.assert_allclose(stats['sem'], 0.0)

    def test_window_with_an_all_nan_baseline_contributes_nothing(self):
        # Its baseline mean is NaN, so its delta is NaN everywhere and only the
        # finite window survives -- n_valid is 1 at every position, so the SEM
        # (ddof=1) is undefined rather than 0.
        finite = np.array([0.2, 0.2, 0.8, 0.8, 0.8]).reshape(5, 1)
        no_baseline = np.array([np.nan, np.nan, 0.5, 0.5, 0.5]).reshape(5, 1)
        windows = np.stack([finite, no_baseline])

        stats = transition_delta_stats(windows, baseline=2)

        np.testing.assert_allclose(stats['mean'][:, 0], [0.0, 0.0, 0.6, 0.6, 0.6])
        assert np.isnan(stats['sem']).all()


def _one_transition_eid(eid, post=0.8):
    """One eid with a single 0.8->0.2 switch; p_state_1 rises 0.2->``post``."""
    return pd.DataFrame({
        'eid': eid,
        'probabilityLeft': [0.8, 0.8, 0.8, 0.2, 0.2, 0.2],
        'p_state_1': [0.2, 0.2, 0.2, post, post, post],
        'p_state_2': [0.8, 0.8, 0.8, 1 - post, 1 - post, 1 - post],
    })


def _block_indexers():
    """Switches into either biased block; the fixture only steps 0.8 -> 0.2."""
    return switch_indexers('probabilityLeft', [0.2, 0.8])


class TestTransitionTraces:
    def test_traces_are_baseline_deltas_with_sem(self):
        """Traces are Δ from the pre-transition baseline, with a matching SEM.

        Two eids each contribute one identical switch window (window=2,
        baseline=2): p_state_1 sits at 0.2 before the switch and 0.8 after, so
        the baseline-subtracted mean is 0 at the pre-transition lags and +0.6
        at the transition. Identical windows give zero SEM. No switch into 0.8
        occurs, so only 0.2 is returned.
        """
        frame = pd.concat([_one_transition_eid('e1'),
                           _one_transition_eid('e2')], ignore_index=True)

        aligned = transition_traces(frame, ['p_state_1', 'p_state_2'],
                                    _block_indexers(), window=2, baseline=2)

        assert set(aligned) == {0.2}
        mean, sem = aligned[0.2]['mean'], aligned[0.2]['sem']
        assert mean.shape == (5, 2) and sem.shape == (5, 2)
        assert np.allclose(mean[:2, 0], 0.0)
        assert np.isclose(mean[2, 0], 0.6)
        assert np.allclose(sem, 0.0)

    def test_detection_is_per_unit(self):
        """The 0.2 -> 0.8 step at the boundary between the two concatenated eids
        is not a switch: detection runs within each eid, so no group 0.8."""
        frame = pd.concat([_one_transition_eid('e1'),
                           _one_transition_eid('e2')], ignore_index=True)

        aligned = transition_traces(frame, ['p_state_1', 'p_state_2'],
                                    _block_indexers(), window=2, baseline=2)

        assert 0.8 not in aligned

    def test_pool_one_window_per_unit(self):
        """Two eids pool two windows — their own, and nothing from the boundary.

        The eids differ in how far p_state_1 rises at the switch (Δ 0.6 and
        0.4), so the pooled mean at lag 0 is their average and the SEM finite.
        """
        frame = pd.concat([_one_transition_eid('e1', post=0.8),
                           _one_transition_eid('e2', post=0.6)],
                          ignore_index=True)

        aligned = transition_traces(frame, ['p_state_1', 'p_state_2'],
                                    _block_indexers(), window=2, baseline=2)

        mean, sem = aligned[0.2]['mean'], aligned[0.2]['sem']
        assert np.isclose(mean[2, 0], 0.5)  # (0.6 + 0.4) / 2
        assert np.isclose(sem[2, 0], 0.1)   # std([0.6, 0.4], ddof=1) / sqrt(2)

    def test_no_baseline_keeps_the_raw_values(self):
        """``baseline=None`` averages the windows as sliced, unzeroed."""
        frame = pd.DataFrame({'eid': 'e1', 'value': np.arange(30.0),
                              'block': [0] * 10 + [1] * 20})

        aligned = transition_traces(frame, ['value'],
                                    switch_indexers('block', [1]), window=2)

        np.testing.assert_allclose(aligned[1]['mean'][:, 0],
                                   [8, 9, 10, 11, 12])

    def test_unit_col_names_the_sequences(self):
        """Detection runs within ``unit_col``: one session holding two
        recordings, each switching once, pools two windows, and the step
        between them is no switch."""
        recording = pd.DataFrame({'eid': 'e1', 'value': np.arange(6.0),
                                  'block': [0, 0, 0, 1, 1, 1]})
        frame = pd.concat([recording.assign(recording='a'),
                           recording.assign(recording='b', value=lambda d:
                                            d['value'] + 2)],
                          ignore_index=True)

        aligned = transition_traces(frame, ['value'],
                                    switch_indexers('block', [0, 1]),
                                    window=1, unit_col='recording')

        assert set(aligned) == {1}
        np.testing.assert_allclose(aligned[1]['mean'][:, 0], [3, 4, 5])


class TestNormalizedOutcomeDifference:
    @staticmethod
    def _cell(eid, state, correct, incorrect):
        """One cell's rows: ``correct`` and ``incorrect`` value lists."""
        return pd.DataFrame({
            'eid': eid, 'state': state,
            'feedbackType': [1] * len(correct) + [-1] * len(incorrect),
            'value': [*correct, *incorrect],
        })

    def test_difference_is_scaled_by_the_whole_cell_sd(self):
        # (2 - 0) / std([2]*5 + [0]*5, ddof=1) = 2 / 1.0541 = 1.897. The
        # normalizer is the SD over every row of the cell, not a within-outcome
        # one, which would be zero here.
        frame = self._cell('e1', 1, [2.0] * 5, [0.0] * 5)

        out = normalized_outcome_difference(
            frame, 'value', ['eid', 'state'], 'feedbackType', 1, -1,
            min_trials=5)

        assert list(out.columns) == ['eid', 'state', 'value']
        assert len(out) == 1
        assert out['value'].iloc[0] == pytest.approx(1.8974, abs=1e-4)

    def test_cell_short_of_min_trials_in_one_outcome_is_absent(self):
        # State 2 has 5 correct but only 4 incorrect, so it yields no row.
        frame = pd.concat([self._cell('e1', 1, [2.0] * 5, [0.0] * 5),
                           self._cell('e1', 2, [2.0] * 5, [0.0] * 4)],
                          ignore_index=True)

        out = normalized_outcome_difference(
            frame, 'value', ['eid', 'state'], 'feedbackType', 1, -1,
            min_trials=5)

        assert list(out['state']) == [1]

    def test_nan_values_are_excluded_from_means_and_counts(self):
        # Six correct rows, one NaN: five count, and the mean is of the five.
        frame = self._cell('e1', 1, [2.0] * 5 + [np.nan], [0.0] * 5)

        out = normalized_outcome_difference(
            frame, 'value', ['eid', 'state'], 'feedbackType', 1, -1,
            min_trials=5)

        assert out['value'].iloc[0] == pytest.approx(1.8974, abs=1e-4)
        # One fewer non-NaN correct row and the cell drops out entirely.
        short = self._cell('e1', 1, [2.0] * 4 + [np.nan], [0.0] * 5)
        assert len(normalized_outcome_difference(
            short, 'value', ['eid', 'state'], 'feedbackType', 1, -1,
            min_trials=5)) == 0

    def test_outcome_absent_from_the_whole_frame_yields_no_rows(self):
        # No incorrect trial anywhere: every cell is absent, not a KeyError.
        frame = self._cell('e1', 1, [2.0] * 5, [])

        out = normalized_outcome_difference(
            frame, 'value', ['eid', 'state'], 'feedbackType', 1, -1,
            min_trials=5)

        assert list(out.columns) == ['eid', 'state', 'value']
        assert len(out) == 0


class TestAddFdrQvalues:
    def test_ungrouped_matches_multipletests(self):
        from statsmodels.stats.multitest import multipletests

        p = [0.01, 0.02, 0.03, 0.04, 0.05]
        df = pd.DataFrame({'p_value': p})

        out = add_fdr_qvalues(df)

        expected = multipletests(p, method='fdr_bh')[1]
        np.testing.assert_allclose(out['q_value'].values, expected)

    def test_groups_are_separate_families(self):
        # p=0.04 has rank 2 of 3 in family 'a' (q = 0.04 * 3/2 = 0.06) and rank
        # 1 of 2 in family 'b' (q = 0.04 * 2/1 = 0.08), so the same p-value
        # gets a different q in each family.
        df = pd.DataFrame({
            'event': ['a', 'a', 'a', 'b', 'b'],
            'p_value': [0.01, 0.04, 0.9, 0.04, 0.9],
        })

        out = add_fdr_qvalues(df, group_cols=['event'])

        q_a = out.loc[out['event'] == 'a', 'q_value'].values
        q_b = out.loc[out['event'] == 'b', 'q_value'].values
        assert np.isclose(q_a[1], 0.06)
        assert np.isclose(q_b[0], 0.08)

    def test_interleaved_groups_keep_row_order(self):
        from statsmodels.stats.multitest import multipletests

        df = pd.DataFrame({
            'event': ['a', 'b', 'a', 'b', 'a', 'b'],
            'p_value': [0.01, 0.5, 0.04, 0.002, 0.9, 0.3],
        })

        out = add_fdr_qvalues(df, group_cols=['event'])

        assert list(out['event']) == list(df['event'])
        for group, rows in df.groupby('event'):
            expected = multipletests(rows['p_value'].values, method='fdr_bh')[1]
            np.testing.assert_allclose(out.loc[rows.index, 'q_value'].values, expected)

    def test_nan_pvalue_is_excluded_from_the_family(self):
        from statsmodels.stats.multitest import multipletests

        df = pd.DataFrame({'p_value': [0.01, np.nan, 0.04, 0.9]})

        out = add_fdr_qvalues(df)

        assert np.isnan(out['q_value'].iloc[1])
        # Family size is 3, not 4: q for 0.04 is 0.04 * 3/2, not 0.04 * 4/2.
        expected = multipletests([0.01, 0.04, 0.9], method='fdr_bh')[1]
        np.testing.assert_allclose(
            out['q_value'].iloc[[0, 2, 3]].values, expected)

    def test_singleton_group_keeps_its_pvalue(self):
        df = pd.DataFrame({
            'event': ['a', 'b', 'b'],
            'p_value': [0.03, 0.01, 0.2],
        })

        out = add_fdr_qvalues(df, group_cols=['event'])

        assert np.isclose(out['q_value'].iloc[0], 0.03)

    def test_empty_frame_gets_a_float_qvalue_column(self):
        df = pd.DataFrame({'event': [], 'p_value': []})

        out = add_fdr_qvalues(df, group_cols=['event'])

        assert len(out) == 0
        assert out['q_value'].dtype == float

    def test_input_frame_is_not_modified(self):
        df = pd.DataFrame({'p_value': [0.01, 0.04, 0.9]})
        before = df.copy()

        add_fdr_qvalues(df)

        pd.testing.assert_frame_equal(df, before)


class TestFitLaggedKernels:
    @staticmethod
    def _frame(n=600, seed=0, noise=0.0):
        """Two posterior columns; the value is driven by ``p1`` one trial back."""
        rng = np.random.default_rng(seed)
        p1 = rng.random(n)
        p2 = rng.random(n)
        value = np.full(n, np.nan)
        value[1:] = 2.0 * p1[:-1] + noise * rng.normal(size=n - 1)
        return pd.DataFrame({'eid': 'e1', 'p1': p1, 'p2': p2, 'value': value})

    def test_kernel_peaks_at_the_planted_lag(self):
        stats = fit_lagged_kernels(
            self._frame(), 'value', ['p1', 'p2'], 'eid', window=2, alpha=0.01)

        kernel = stats['mean']
        assert kernel.shape == (5, 2)
        # Lags run -2..2, so the planted lag -1 is row 1 of the p1 column.
        assert np.unravel_index(np.argmax(np.abs(kernel)), kernel.shape) == (1, 0)
        assert kernel[1, 0] > 1.5

    def test_standard_error_covers_the_planted_weight_and_shrinks_with_trials(self):
        kwargs = dict(value='value', regressors=['p1', 'p2'], group_col='eid',
                      window=2, alpha=0.01)
        small = fit_lagged_kernels(self._frame(n=400, noise=1.0), **kwargs)
        large = fit_lagged_kernels(self._frame(n=6400, noise=1.0), **kwargs)

        assert small['sem'].shape == small['mean'].shape
        assert np.all(small['sem'] > 0) and np.all(np.isfinite(small['sem']))
        # Sixteen times as many rows quarters the standard error, give or take
        # the sampling spread of the residual variance itself.
        ratio = small['sem'].mean() / large['sem'].mean()
        assert 3.0 < ratio < 5.0
        # The planted weight of 2.0 sits within a few standard errors of its
        # estimate, so the band is on the scale of the weights it shades.
        planted = abs(large['mean'][1, 0] - 2.0) / large['sem'][1, 0]
        assert planted < 3.0


class TestPrincipalComponentScores:
    def test_scores_follow_the_planted_axis(self):
        # Two correlated columns define the dominant axis; the third is noise.
        rng = np.random.default_rng(0)
        axis = rng.normal(size=200)
        matrix = np.column_stack([axis, axis + 0.01 * rng.normal(size=200),
                                  0.01 * rng.normal(size=200)])

        scores, _ = principal_component_scores(matrix)

        assert scores.shape == (200, 1)
        assert abs(np.corrcoef(scores[:, 0], axis)[0, 1]) > 0.99

    def test_sign_is_fixed_by_the_largest_loading(self):
        """The component's sign is a convention, so pin it down."""
        rng = np.random.default_rng(1)
        axis = rng.normal(size=50)
        matrix = np.column_stack([axis, -axis + 0.01 * rng.normal(size=50)])

        scores, _ = principal_component_scores(matrix)

        assert np.corrcoef(scores[:, 0], matrix[:, 0])[0, 1] > 0

    def test_second_component_follows_the_weaker_axis(self):
        # Columns are standardized, so an axis's variance is the number of
        # columns carrying it: three carry the strong axis, two the weak one,
        # which is negated so PC2's sign has to be fixed by the rule.
        rng = np.random.default_rng(2)
        strong, weak = rng.normal(size=300), rng.normal(size=300)
        matrix = (np.column_stack([strong, strong, strong, -weak, -weak])
                  + 0.05 * rng.normal(size=(300, 5)))

        scores, loadings = principal_component_scores(matrix, n_components=2)

        assert scores.shape == (300, 2)
        assert loadings.shape == (2, 5)
        assert abs(np.corrcoef(scores[:, 1], weak)[0, 1]) > 0.99
        largest = loadings[np.arange(2), np.argmax(np.abs(loadings), axis=1)]
        assert (largest > 0).all()


class TestRepeatedMeasuresSpearman:

    def test_p_value_uses_the_repeated_measures_degrees_of_freedom(self):
        # 10 groups of 3: 30 points lose one mean per group, and one more
        # for the slope, leaving 30 - 10 - 1 = 19 degrees of freedom.
        rng = np.random.default_rng(2)
        groups = np.repeat(np.arange(10), 3)
        x = rng.normal(size=30)
        y = 0.5 * x + rng.normal(size=30)

        rho, p = repeated_measures_spearman(x, y, groups)

        t = rho * np.sqrt(19 / (1 - rho ** 2))
        assert p == pytest.approx(2 * student_t.sf(abs(t), 19))

    def test_planted_within_group_association_is_significant(self):
        rng = np.random.default_rng(1)
        groups = np.repeat(np.arange(10), 3)
        x = rng.normal(size=30)
        y = x + 0.1 * rng.normal(size=30)

        rho, p = repeated_measures_spearman(x, y, groups)

        assert rho > 0.8
        assert p < 0.05

    def test_rho_measures_the_within_group_relationship(self):
        # Within each group y rises with x, but the group with larger x sits
        # lower overall: pooled raw values would correlate negatively.
        groups = np.repeat([0, 1], 3)
        x = np.array([1.0, 2.0, 3.0, 11.0, 12.0, 13.0])
        y = np.array([10.0, 11.0, 12.0, 0.0, 1.0, 2.0])

        rho, _ = repeated_measures_spearman(x, y, groups)

        assert rho == pytest.approx(1.0)

    def test_non_finite_pairs_dropped_with_their_group(self):
        # Groups 0 and 2 concordant, group 1 discordant: centered rho is 1/3.
        # Group 1's infinite y and group 3's NaN x are dropped before centering.
        x = np.array([1.0, 2.0, 3.0, 4.0, 10.0, 5.0, 6.0, 7.0, np.nan])
        y = np.array([1.0, 2.0, 2.0, 1.0, np.inf, 1.0, 2.0, 9.0, 9.0])
        groups = np.array([0, 0, 1, 1, 1, 2, 2, 3, 3])

        rho, _ = repeated_measures_spearman(x, y, groups)

        assert rho == pytest.approx(1 / 3)

    def test_fewer_than_three_finite_pairs_returns_nan(self):
        x = np.array([1.0, 2.0, np.nan, 4.0])
        y = np.array([1.0, 2.0, 3.0, np.nan])
        groups = np.array([0, 0, 1, 1])

        rho, p = repeated_measures_spearman(x, y, groups)

        assert np.isnan(rho)
        assert np.isnan(p)


class TestFitPenalizedLikelihood:
    @staticmethod
    def double_well(x):
        # Local minimum at x = -1 (value 1), global minimum at x = 2 (value 0).
        return min((x[0] + 1) ** 2 + 1, (x[0] - 2) ** 2)

    def test_returns_best_minimum_over_starts(self):
        from iblnm.analysis import fit_penalized_likelihood

        x = fit_penalized_likelihood(self.double_well, starts=[[-1.5], [1.5]],
                                     bounds=[(None, None)])

        assert x[0] == pytest.approx(2.0, abs=1e-4)

    def test_solution_stays_within_bounds(self):
        from iblnm.analysis import fit_penalized_likelihood

        x = fit_penalized_likelihood(lambda x: (x[0] - 3) ** 2, starts=[[0.0]],
                                     bounds=[(0.0, 1.0)])

        assert x[0] == pytest.approx(1.0)

    def test_raises_when_no_start_converges(self):
        from iblnm.analysis import fit_penalized_likelihood

        with pytest.raises(RuntimeError):
            fit_penalized_likelihood(lambda x: np.nan, starts=[[0.0], [1.0]],
                                     bounds=[(None, None)])
