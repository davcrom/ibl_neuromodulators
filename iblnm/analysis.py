import re
import warnings
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
import patsy
from scipy.optimize import brentq
from scipy.stats import rankdata, spearmanr
from scipy.stats import sem as scipy_sem
from tqdm import tqdm

from brainbox.behavior.dlc import get_pupil_diameter, get_smooth_pupil_diameter
from brainbox.behavior.wheel import interpolate_position, velocity_filtered

from iblnm.config import (
    formula_terms,
    TARGET_FS,
    POSE_FS,
    LIKELIHOOD_THRESHOLD,
    MOVEMENT_RESPONSE_WINDOW,
    BASELINE_WINDOW,
    CROSSCORR_FS,
    CROSSCORR_LAG_WINDOW,
    FIRTH_TOL,
    FIRTH_MAX_ITER,
    FIRTH_MAX_HALVINGS,
)


def get_responses(
    photometry: pd.Series,
    events: np.ndarray,
    t0: float = -1.0,
    t1: float | np.ndarray = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract peri-event responses from a time series.

    Every trial sits on one uniform time vector spanning to the longest
    trial; a trial whose window ends earlier is NaN-padded on the right.

    Parameters
    ----------
    photometry : pd.Series
        Signal with time index (seconds).
    events : 1D array
        Alignment event times (seconds, same clock as the signal index).
    t0 : float
        Window start relative to event (seconds).
    t1 : float or 1D array
        Window end. If float, an offset relative to the event, fixed for all
        trials. If array, each trial's endpoint as an absolute time.
        NaN values in the array → no masking (full window).

    Returns
    -------
    responses : 2D array, shape (n_trials, n_samples)
    tpts : 1D array, shape (n_samples,)
        Sample times relative to the event.

    Raises
    ------
    ValueError
        If an array ``t1`` puts any trial's endpoint before ``t0``, which is
        what passing relative offsets where absolute times are expected looks
        like. Without the guard that yields a zero-width matrix and no error.
    """
    times = photometry.index.to_numpy()
    values = photometry.values
    fs = round(1 / np.median(np.diff(times)))

    # Determine effective t1 for window size
    variable_t1 = isinstance(t1, np.ndarray)
    if variable_t1:
        t1_relative = t1 - events
        if np.all(np.isnan(t1_relative)):
            t1_max = abs(t0)
        else:
            t1_min = np.nanmin(t1_relative)
            if t1_min < t0:
                raise ValueError(
                    "An array t1 holds absolute times, not offsets relative to "
                    f"the event: t1 - events reaches {t1_min}, before the "
                    f"window start t0={t0}."
                )
            t1_max = np.nanmax(t1_relative)
    else:
        t1_max = t1

    n_trials = len(events)
    samples = np.arange(round(t0 * fs), round(t1_max * fs))
    tpts = samples / fs
    responses = np.full((n_trials, len(samples)), np.nan)

    valid_events = (events + t0 >= times.min()) & (events + t1_max <= times.max())
    valid_event_times = events[valid_events]
    event_idx = np.searchsorted(times, valid_event_times)

    response_idx = event_idx[:, None] + samples[None, :]
    response_idx = np.clip(response_idx, 0, len(values) - 1)
    responses[valid_events] = values[response_idx]

    # Variable endpoint masking
    if variable_t1:
        valid_t1 = valid_events & ~np.isnan(t1_relative)
        if valid_t1.any():
            mask = tpts[None, :] > t1_relative[valid_t1, None]
            responses[valid_t1] = np.where(mask, np.nan, responses[valid_t1])

    return responses, tpts


def compute_bleaching_tau(signal: pd.Series) -> float:
    """Fit exponential decay to a photometry signal and return the time constant τ.

    Note: iblphotometry.metrics.bleaching_tau has a bug (swapped argument order
    in the fit call). This function calls Regression.fit(t, y) correctly.
    """
    from iblphotometry.processing import Regression, ExponDecay
    reg = Regression(model=ExponDecay())
    reg.fit(signal.index.values, signal.values)
    return float(reg.popt[1])


def compute_iso_correlation(signal: pd.Series, reference: pd.Series,
                             regression_method: str = 'mse') -> float:
    """Compute R² of linear regression of reference onto signal.

    Parameters
    ----------
    signal : pd.Series
        Bleach-corrected GCaMP signal.
    reference : pd.Series
        Bleach-corrected isosbestic reference.
    regression_method : str
        Passed to iblphotometry Regression (default 'mse').
    """
    from iblphotometry.processing import Regression, LinearModel
    reg = Regression(model=LinearModel(), method=regression_method)
    reg.fit(reference.values, signal.values)
    predicted = reg.model.eq(reference.values, *reg.popt)
    ss_res = np.sum((signal.values - predicted) ** 2)
    ss_tot = np.sum((signal.values - np.mean(signal.values)) ** 2)
    return float(1 - ss_res / ss_tot)


def resample_signal(signal, target_fs=TARGET_FS):
    """Resample a photometry signal to a uniform grid using PCHIP interpolation."""
    from scipy.interpolate import PchipInterpolator
    times = signal.index.values
    t_uniform = np.arange(times[0], times[-1], 1 / target_fs)
    interp = PchipInterpolator(times, signal.values)
    return pd.Series(interp(t_uniform), index=t_uniform)


def differentiate(series: pd.Series, fs: float) -> pd.Series:
    """Differentiate an irregularly sampled position series onto a uniform grid.

    The samples are first interpolated onto a uniform `fs` grid, then
    differentiated as the sample-to-sample difference of the low-pass filtered
    signal, following :func:`brainbox.behavior.wheel.velocity_filtered` at its
    default corner frequency and filter order.

    Parameters
    ----------
    series : pandas.Series
        Position indexed by time in seconds. The index may be irregular.
    fs : float
        Rate in Hz of the output grid, which is also the filter's sample rate.

    Returns
    -------
    pandas.Series
        The derivative in units of `series` per second, indexed by the uniform
        grid times (seconds). The grid spans the input's time range, so it is
        shorter than the input whenever the input sampled faster than `fs`.
    """
    position, times = interpolate_position(series.index.to_numpy(),
                                           series.to_numpy(), freq=fs)
    derivative, _ = velocity_filtered(position, fs=fs)
    return pd.Series(derivative, index=times)


def resample_pose(pose: pd.DataFrame, times: np.ndarray,
                  fs: float = POSE_FS) -> tuple[pd.DataFrame, np.ndarray]:
    """Resample LightningPose columns onto a common uniform 1/fs grid.

    Each ``{part}_x``/``_y``/``_likelihood`` column is finite (LP always emits a
    position and a likelihood), so PCHIP interpolation is clean — resample the
    raw columns here, before any likelihood gating, so speeds computed downstream
    share a session-independent time step. Returns the resampled DataFrame and
    its uniform time axis.
    """
    resampled = {col: resample_signal(pd.Series(pose[col].values, index=times), fs)
                 for col in pose.columns}
    df = pd.DataFrame(resampled)
    return df, df.index.values


def compute_response_magnitude(response, tpts, window):
    """Mean response within a time window.

    Parameters
    ----------
    response : np.ndarray
        Shape (n_samples,) or (n_trials, n_samples).
    tpts : np.ndarray
        Shape (n_samples,). Time points corresponding to the last axis.
    window : tuple of float
        (start, end) in seconds.

    Returns
    -------
    float or np.ndarray
        Scalar for 1D input, shape (n_trials,) for 2D input.
    """
    i0 = np.searchsorted(tpts, window[0])
    i1 = np.searchsorted(tpts, window[1])
    return np.nanmean(response[..., i0:i1], axis=-1)


def compute_response_slope(response, tpts, window):
    """Least-squares slope of the response against time within a window.

    Takes the window over exactly the samples :func:`compute_response_magnitude`
    averages, so the two reductions are interchangeable. Each trial is fit on
    its own finite samples, so a masked tail shortens the fit rather than
    voiding it.

    Parameters
    ----------
    response : np.ndarray
        Shape (n_samples,) or (n_trials, n_samples).
    tpts : np.ndarray
        Shape (n_samples,). Time points corresponding to the last axis.
    window : tuple of float
        (start, end) in seconds.

    Returns
    -------
    float or np.ndarray
        Signal units per second — scalar for 1D input, shape (n_trials,) for
        2D. NaN where fewer than two finite samples remain.
    """
    i0 = np.searchsorted(tpts, window[0])
    i1 = np.searchsorted(tpts, window[1])
    y = response[..., i0:i1]
    t = np.where(np.isnan(y), np.nan, tpts[i0:i1])
    dt = t - np.nanmean(t, axis=-1, keepdims=True)
    dy = y - np.nanmean(y, axis=-1, keepdims=True)
    slope = np.nansum(dt * dy, axis=-1) / np.nansum(dt ** 2, axis=-1)
    return np.where(np.isfinite(y).sum(axis=-1) >= 2, slope, np.nan)[()]


def compute_masked_fraction(response, tpts, window):
    """Fraction of a response window that carries no sample.

    The masking diagnostic's per-trial quantity, taken over exactly the samples
    :func:`compute_response_magnitude` averages, so it reports how much of the
    magnitude's support the caller's masking removed. Applied after
    ``PhotometrySession.mask_subsequent_events``, where a NaN sample is one
    past the next event; on an unmasked cut it scores whatever the recording
    itself left empty.

    Parameters
    ----------
    response : np.ndarray
        Shape (n_samples,) or (n_trials, n_samples).
    tpts : np.ndarray
        Shape (n_samples,). Time points corresponding to the last axis.
    window : tuple of float
        (start, end) in seconds.

    Returns
    -------
    float or np.ndarray
        Proportion in [0, 1] — scalar for 1D input, shape (n_trials,) for 2D.
        A window masked end to end scores 1.0, which is the trial whose
        magnitude is NaN.
    """
    i0 = np.searchsorted(tpts, window[0])
    i1 = np.searchsorted(tpts, window[1])
    return np.isnan(response[..., i0:i1]).mean(axis=-1)


def keypoint_speed(x, y, likelihood, threshold=LIKELIHOOD_THRESHOLD):
    """Frame-to-frame keypoint speed, gated by tracking likelihood.

    Parameters
    ----------
    x, y : 1D array
        Keypoint pixel coordinates per frame.
    likelihood : 1D array
        Per-frame tracking confidence, same length as x and y.
    threshold : float
        Frames with likelihood below this are set to NaN.

    Returns
    -------
    speed : 1D array
        Directionless frame-to-frame displacement magnitude, same length as the
        input. The first frame is NaN (no preceding frame to difference).
    """
    speed = np.concatenate(([np.nan], np.hypot(np.diff(x), np.diff(y))))
    speed[likelihood < threshold] = np.nan
    return speed


def _guarded_window_mean(trace, tpts, window, min_valid):
    """NaN-aware mean over a time window, or NaN if too few valid samples."""
    i0 = np.searchsorted(tpts, window[0])
    i1 = np.searchsorted(tpts, window[1])
    block = trace[..., i0:i1]
    if np.isfinite(block).sum() < min_valid:
        return np.nan
    return np.nanmean(block)


def movement_delta(response_trace, baseline_trace, tpts,
                   response_window=MOVEMENT_RESPONSE_WINDOW,
                   baseline_window=BASELINE_WINDOW, min_valid=1):
    """Post-minus-pre movement scalar from two separately event-locked traces.

    Unlike :func:`event_locked_scalar`, the response and baseline are drawn from
    different trace matrices that share a time axis: ``response_trace`` is locked
    to the measure's own event, ``baseline_trace`` to stimulus onset. Returns
    ``mean(response_trace over response_window) - mean(baseline_trace over
    baseline_window)``, NaN-aware; NaN if either window has fewer than
    ``min_valid`` valid samples.
    """
    response = _guarded_window_mean(response_trace, tpts, response_window, min_valid)
    baseline = _guarded_window_mean(baseline_trace, tpts, baseline_window, min_valid)
    return response - baseline


def event_locked_scalar(trace, tpts, response_window=MOVEMENT_RESPONSE_WINDOW,
                        baseline_window=BASELINE_WINDOW, min_valid=1):
    """Trial-averaged post-minus-pre scalar from an event-locked trace matrix.

    Parameters
    ----------
    trace : 2D array, shape (n_trials, n_samples)
        Event-locked trace as returned by ``get_responses``.
    tpts : 1D array, shape (n_samples,)
        Time axis matching the last dimension of ``trace``.
    response_window, baseline_window : tuple of float
        (start, end) seconds for the post-event and pre-event windows.
    min_valid : int
        Minimum non-NaN samples a window must contain across all trials; a
        window with fewer is NaN, which propagates to the scalar.

    Returns
    -------
    float
        Mean over ``response_window`` minus mean over ``baseline_window``,
        pooled over trials and time, NaN-aware. NaN if either window has fewer
        than ``min_valid`` valid samples.
    """
    response = _guarded_window_mean(trace, tpts, response_window, min_valid)
    baseline = _guarded_window_mean(trace, tpts, baseline_window, min_valid)
    return response - baseline


def movement_trace(pose, keypoints, reduction, threshold=LIKELIHOOD_THRESHOLD):
    """Per-frame movement trace for one bodypart from LightningPose columns.

    Parameters
    ----------
    pose : pd.DataFrame
        LightningPose output with columns ``{part}_x``, ``{part}_y``,
        ``{part}_likelihood`` for each keypoint.
    keypoints : list of str
        Keypoint name(s) to reduce into one trace.
    reduction : {'speed', 'sum_speed', 'max_likelihood', 'centroid_speed', 'pupil_diameter'}
        - ``speed``/``sum_speed``: NaN-aware sum of per-keypoint
          likelihood-gated speeds (a frame is NaN only where every keypoint is
          NaN).
        - ``max_likelihood``: per-frame max of the keypoints' tracking
          likelihoods, ungated.
        - ``centroid_speed``: speed of the keypoints' mean position, NaN
          wherever any keypoint is below ``threshold`` (a dropped keypoint
          would otherwise shift the centroid and read as movement). With the
          four pupil keypoints this is eye speed.
        - ``pupil_diameter``: IBL's pupil diameter (pixels), the median of six
          estimates from the four ``pupil_{top,bottom,left,right}_r``
          keypoints, which ``keypoints`` must name. Each keypoint is gated at
          ``threshold``, then the trace is outlier-cleaned and smoothed with
          ``get_smooth_pupil_diameter``, whose window assumes the left
          camera's frame count per second.
    threshold : float
        Likelihood gate for every reduction except ``max_likelihood``.

    Returns
    -------
    1D array
        Per-frame trace, length matching ``pose``.
    """
    likelihoods = np.column_stack([pose[f'{k}_likelihood'].values
                                   for k in keypoints])
    if reduction == 'max_likelihood':
        return np.nanmax(likelihoods, axis=1)
    if reduction == 'pupil_diameter':
        gated = pd.DataFrame({
            f'{k}_{axis}': pose[f'{k}_{axis}'].where(pose[f'{k}_likelihood'] >= threshold)
            for k in keypoints for axis in ('x', 'y')})
        return get_smooth_pupil_diameter(get_pupil_diameter(gated), 'left')
    if reduction == 'centroid_speed':
        centroid = {axis: pose[[f'{k}_{axis}' for k in keypoints]].mean(axis=1).values
                    for axis in ('x', 'y')}
        return keypoint_speed(centroid['x'], centroid['y'],
                              likelihoods.min(axis=1), threshold)
    speeds = np.column_stack([
        keypoint_speed(pose[f'{k}_x'].values, pose[f'{k}_y'].values,
                       pose[f'{k}_likelihood'].values, threshold)
        for k in keypoints])
    trace = np.nansum(speeds, axis=1)
    trace[np.isnan(speeds).all(axis=1)] = np.nan
    return trace


def normalized_crosscorr(a, b, fs, lag_window=CROSSCORR_LAG_WINDOW):
    """Normalized cross-correlation of two equal-rate signals over a lag window.

    Both signals are z-scored before correlating and the result is divided by
    the sample count, so the peak is unit-scaled (≈ 1 for identical signals)
    and comparable across sessions.

    Parameters
    ----------
    a, b : 1D array
        Signals sampled on a common rate ``fs``, same length.
    fs : float
        Common sampling rate (Hz).
    lag_window : float
        Half-width of the returned lag range (seconds).

    Returns
    -------
    cc : 1D array
        Normalized cross-correlation over lags in ``[-lag_window, +lag_window]``.
    lags : 1D array
        Lag axis (seconds), same shape as ``cc``.
    peak_lag : float
        Lag of the maximum. A positive lag means ``a`` leads ``b`` (``a``'s
        features occur earlier in time than the matching features of ``b``).
    """
    from scipy.signal import correlate, correlation_lags
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    n = len(a)
    a_z = (a - a.mean()) / a.std()
    b_z = (b - b.mean()) / b.std()
    cc = correlate(b_z, a_z, mode='full') / n
    lags = correlation_lags(len(b), n, mode='full') / fs
    keep = np.abs(lags) <= lag_window
    cc, lags = cc[keep], lags[keep]
    return cc, lags, lags[np.argmax(cc)]


def per_third_crosscorr(paw_speed, paw_times, wheel_speed, wheel_times,
                        fs=CROSSCORR_FS, lag_window=CROSSCORR_LAG_WINDOW):
    """Per-session-third paw–wheel cross-correlation and timing drift.

    Resamples both traces onto a shared grid at ``fs``, splits the session
    timeline into thirds (early/mid/late by time), and computes the normalized
    cross-correlation of paw vs wheel speed over ±``lag_window`` seconds within
    each third. The cross-correlation is continuous: still periods self-gate
    (wheel speed ~0 contributes ~0), so a third with little movement simply
    yields a flat curve — itself a diagnostic — rather than being masked out.

    Parameters
    ----------
    paw_speed, paw_times : 1D array
        Paw-sum speed and its frame times (camera clock).
    wheel_speed, wheel_times : 1D array
        Wheel speed and its sample times (session clock).
    fs : float
        Common resample rate (Hz).
    lag_window : float
        Half-width of the lag range (seconds).

    Returns
    -------
    functions : 2D array, shape (3, n_lags)
        Normalized cross-correlation per third.
    lags : 1D array, shape (n_lags,)
        Lag axis (seconds). Positive lag means paw leads wheel.
    peak_lags : 1D array, shape (3,)
        Peak lag per third (seconds).
    drift : float
        ``peak_lags[-1] - peak_lags[0]`` (late minus early).
    """
    grid = np.arange(max(paw_times[0], wheel_times[0]),
                     min(paw_times[-1], wheel_times[-1]), 1 / fs)
    paw = np.interp(grid, paw_times, paw_speed)
    wheel = np.interp(grid, wheel_times, wheel_speed)

    edges = np.linspace(grid[0], grid[-1], 4)
    lag_samples = round(lag_window * fs)
    lags = np.arange(-lag_samples, lag_samples + 1) / fs
    functions = np.full((3, lags.size), np.nan)
    peak_lags = np.full(3, np.nan)

    for third, (lo, hi) in enumerate(zip(edges[:-1], edges[1:])):
        in_third = (grid >= lo) & (grid < hi)
        functions[third], _, peak_lags[third] = normalized_crosscorr(
            paw[in_third], wheel[in_third], fs, lag_window)

    drift = peak_lags[-1] - peak_lags[0]
    return functions, lags, peak_lags, drift


def normalize_responses(responses, tpts, bwin=(-0.1, 0), divide=True):
    i0, i1 = tpts.searchsorted(bwin)
    bvals = responses[:, i0:i1].mean(axis=1, keepdims=True)
    resp_norm = responses - bvals
    if divide:
        resp_norm = resp_norm / bvals
    return resp_norm


# =============================================================================
# Response Vector Analysis
# =============================================================================


def split_features_by_event(response_matrix):
    """Split a response feature matrix into per-event sub-matrices.

    Column names follow the pattern ``{event_stem}_c{contrast}_{side}_{fb}``.
    The event stem is everything before the first ``_c`` token.

    Parameters
    ----------
    response_matrix : pd.DataFrame
        Recordings × features, as returned by ``get_response_features``.

    Returns
    -------
    dict[str, pd.DataFrame]
        Event stem → sub-matrix with only that event's columns.
    """
    from collections import defaultdict
    groups = defaultdict(list)
    for col in response_matrix.columns:
        stem = col.split('_c')[0]
        groups[stem].append(col)
    return {stem: response_matrix[cols] for stem, cols in groups.items()}


def cosine_similarity_matrix(response_matrix):
    """Pairwise cosine similarity, dropping rows with any NaN.

    Parameters
    ----------
    response_matrix : pd.DataFrame
        Rows = recordings, columns = features.

    Returns
    -------
    pd.DataFrame
        Symmetric similarity matrix.
    """
    from sklearn.metrics.pairwise import cosine_similarity

    clean = response_matrix.dropna()
    sim = cosine_similarity(clean.values)
    return pd.DataFrame(sim, index=clean.index, columns=clean.index)


def within_between_similarity(sim_matrix, labels):
    """Partition pairwise similarities into within-group and between-group.

    Parameters
    ----------
    sim_matrix : pd.DataFrame
        Symmetric similarity matrix from ``cosine_similarity_matrix``.
    labels : pd.Series
        Group label per recording, aligned to sim_matrix index.

    Returns
    -------
    pd.DataFrame
        Columns: group1, group2, similarity, comparison.
    """
    idx = sim_matrix.index
    rows = []
    for i in range(len(idx)):
        for j in range(i + 1, len(idx)):
            g1, g2 = labels[idx[i]], labels[idx[j]]
            comp = 'within' if g1 == g2 else 'between'
            rows.append({
                'group1': g1, 'group2': g2,
                'similarity': sim_matrix.iloc[i, j],
                'comparison': comp,
            })
    return pd.DataFrame(rows)


def mean_similarity_by_target(sim_matrix, labels, subjects=None):
    """Mean pairwise cosine similarity between targets.

    Parameters
    ----------
    sim_matrix : pd.DataFrame
        Symmetric pairwise similarity matrix.
    labels : pd.Series
        Target-NM label per recording, aligned to sim_matrix index.
    subjects : pd.Series, optional
        Subject label per recording. When provided, pairs from the same
        subject are excluded (leave-one-subject-out structure).

    Returns
    -------
    pd.DataFrame
        Square target × target matrix of mean pairwise similarities.
        Diagonal entries are within-target means (NaN if fewer than 2
        recordings for a target, or no cross-subject pairs when
        subjects is provided).
    """
    targets = sorted(labels.unique())
    result = pd.DataFrame(np.nan, index=targets, columns=targets)
    for i, t1 in enumerate(targets):
        mask1 = labels == t1
        idx1 = labels.index[mask1]
        for j, t2 in enumerate(targets):
            mask2 = labels == t2
            idx2 = labels.index[mask2]
            sub = sim_matrix.loc[idx1, idx2]
            if t1 == t2:
                # Within-target: upper triangle (exclude self-similarity)
                rows, cols = np.triu_indices(len(sub), k=1)
            else:
                rows, cols = np.indices(sub.shape)
                rows, cols = rows.ravel(), cols.ravel()
            # Exclude same-subject pairs when subjects provided
            if subjects is not None:
                subj1 = subjects.loc[idx1].values
                subj2 = subjects.loc[idx2].values
                cross = subj1[rows] != subj2[cols]
                rows, cols = rows[cross], cols[cross]
            vals = sub.values[rows, cols]
            result.iloc[i, j] = np.nanmean(vals) if len(vals) > 0 else np.nan
    return result


def decode_target_nm(response_matrix, labels, subjects, normalize=True,
                     C=None, Cs=None):
    """Decode target-NM from response vectors using L1 logistic regression.

    Parameters
    ----------
    response_matrix : pd.DataFrame
        Rows = recordings, columns = features. NaN rows are dropped.
    labels : pd.Series
        Target-NM label per recording.
    subjects : pd.Series
        Subject identifier per recording, used as group for
        leave-one-subject-out CV.
    normalize : bool
        If True (default), z-score features within each CV fold (fit on
        train, transform both train and test).
    C : float, optional
        Fixed regularization strength. Skips tuning when provided.
    Cs : list of float, optional
        Grid of C values to search via inner CV. Defaults to
        ``np.logspace(-3, 3, 10)``.

    Returns
    -------
    dict
        Keys: 'accuracy', 'confusion', 'coefficients', 'predictions',
        'best_C', 'n_valid'.
    """
    from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
    from sklearn.model_selection import LeaveOneGroupOut
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
    from sklearn.preprocessing import LabelEncoder, StandardScaler

    if Cs is None:
        Cs = np.logspace(-3, 3, 10).tolist()

    clean = response_matrix.dropna()
    y = labels.loc[clean.index]
    subj = subjects.loc[clean.index]
    groups = subj

    if y.nunique() < 2:
        raise ValueError("Need at least 2 target-NM classes for decoding")

    X = clean.values
    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    logo = LeaveOneGroupOut()
    all_preds = np.full(len(y_enc), -1, dtype=int)
    fold_Cs = []

    fixed_C = C is not None

    for train_idx, test_idx in logo.split(X, y_enc, groups):
        # Skip folds where train set doesn't contain all classes
        if len(np.unique(y_enc[train_idx])) < len(le.classes_):
            all_preds[test_idx] = -1
            continue

        X_train, X_test = X[train_idx], X[test_idx]
        if normalize:
            scaler = StandardScaler()
            X_train = scaler.fit_transform(X_train)
            X_test = scaler.transform(X_test)

        if fixed_C:
            clf = LogisticRegression(
                penalty='l1', solver='saga', max_iter=5000,
                class_weight='balanced', C=C,
            )
        else:
            # Inner CV folds limited by smallest class in training set
            min_class_n = min(np.bincount(y_enc[train_idx]))
            inner_cv = max(2, min(3, min_class_n))
            clf = LogisticRegressionCV(
                penalty='l1', solver='saga', max_iter=5000,
                class_weight='balanced', Cs=Cs, cv=inner_cv,
            )
        clf.fit(X_train, y_enc[train_idx])
        all_preds[test_idx] = clf.predict(X_test)

        if fixed_C:
            fold_Cs.append(C)
        else:
            fold_Cs.append(float(clf.C_[0]))

    # Exclude unpredicted samples from accuracy
    valid = all_preds >= 0
    acc = accuracy_score(y_enc[valid], all_preds[valid]) if valid.any() else 0.0
    bal_acc = balanced_accuracy_score(y_enc[valid], all_preds[valid]) if valid.any() else 0.0

    class_names = le.classes_
    cm = pd.DataFrame(
        confusion_matrix(y_enc[valid], all_preds[valid], labels=range(len(class_names))),
        index=class_names, columns=class_names,
    )

    # Per-class accuracy (recall): diagonal / row sum
    per_class = pd.Series(
        {name: cm.loc[name, name] / cm.loc[name].sum() if cm.loc[name].sum() > 0 else 0.0
         for name in class_names},
        name='recall',
    )

    # Refit on all data with best C for interpretable coefficients
    best_C = float(np.median(fold_Cs)) if fold_Cs else 1.0
    if normalize:
        scaler = StandardScaler()
        X_full = scaler.fit_transform(X)
    else:
        X_full = X
    clf_full = LogisticRegression(
        penalty='l1', solver='saga', max_iter=5000,
        class_weight='balanced', C=best_C,
    )
    clf_full.fit(X_full, y_enc)

    # Binary classification: sklearn returns (1, n_features); expand to (2, n_features)
    full_coef = clf_full.coef_
    if full_coef.shape[0] == 1 and len(class_names) == 2:
        full_coef = np.vstack([full_coef, -full_coef])

    coefs = pd.DataFrame(
        full_coef, index=class_names, columns=clean.columns,
    )

    preds_dict = {
        name: clean.index.get_level_values(name)
        for name in clean.index.names
    }
    preds_dict['true'] = y.values
    preds_dict['predicted'] = le.inverse_transform(
        np.clip(all_preds, 0, len(class_names) - 1),
    )
    preds_df = pd.DataFrame(preds_dict)

    return {
        'accuracy': acc,
        'balanced_accuracy': bal_acc,
        'per_class_accuracy': per_class,
        'confusion': cm,
        'coefficients': coefs,
        'predictions': preds_df,
        'best_C': best_C,
        'n_valid': int(valid.sum()),
    }


class TargetNMDecoder:
    """Decode target-NM identity from response feature vectors.

    Wraps L1 logistic regression with leave-one-subject-out CV,
    plus drop-one-feature importance analysis.

    Parameters
    ----------
    response_matrix : pd.DataFrame
        Rows = recordings, columns = features.
    labels : pd.Series
        Target-NM label per recording.
    subjects : pd.Series
        Subject identifier per recording.
    normalize : bool
        Z-score features within each CV fold.
    """

    def __init__(self, response_matrix, labels, subjects, normalize=True):
        self.response_matrix = response_matrix
        self.labels = labels
        self.subjects = subjects
        self.normalize = normalize

    def fit(self):
        """Fit decoder via leave-one-subject-out CV with C tuning.

        Stores results as attributes: accuracy, balanced_accuracy,
        per_class_accuracy, confusion, coefficients, predictions, best_C_.
        """
        result = decode_target_nm(
            self.response_matrix, self.labels, self.subjects,
            normalize=self.normalize,
        )
        self.accuracy = result['accuracy']
        self.balanced_accuracy = result['balanced_accuracy']
        self.per_class_accuracy = result['per_class_accuracy']
        self.confusion = result['confusion']
        self.coefficients = result['coefficients']
        self.predictions = result['predictions']
        self.best_C_ = result['best_C']
        return self

    def unique_contribution(self):
        """Compute each feature's unique contribution to decoding accuracy.

        Uses the optimal C from ``fit()`` so reduced models are comparable.

        Returns
        -------
        pd.DataFrame
            Columns: feature, full_accuracy, reduced_accuracy, delta.
        """
        self.contributions = feature_unique_contribution(
            self.response_matrix, self.labels, self.subjects,
            normalize=self.normalize, C=self.best_C_,
        )
        return self.contributions


def _fit_full_data(X, y_enc, C, normalize):
    """Fit L1 logistic regression on all data and return training accuracy."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import balanced_accuracy_score

    if normalize:
        scaler = StandardScaler()
        X = scaler.fit_transform(X)

    clf = LogisticRegression(
        penalty='l1', solver='saga', max_iter=5000,
        class_weight='balanced', C=C,
    )
    clf.fit(X, y_enc)
    preds = clf.predict(X)
    return balanced_accuracy_score(y_enc, preds)


def permutation_pvalue(observed: float, null, alternative: str = 'two-sided') -> float:
    """Add-one-corrected permutation p-value for a scalar against a null.

    Parameters
    ----------
    observed : float
        Observed test statistic.
    null : 1-D array-like
        Null distribution of the statistic, length ``n_iter``.
    alternative : {'two-sided', 'greater', 'less'}
        Tail of the test. ``'greater'`` tests ``observed`` in the upper tail,
        ``'less'`` in the lower tail, ``'two-sided'`` doubles the smaller tail.

    Returns
    -------
    float
        p-value in ``(0, 1]``, floored at ``1 / (n_iter + 1)`` by the add-one
        correction (matches the ``fit_cca`` convention). ``n_iter`` counts only
        the non-NaN null draws; failed draws (NaN) are dropped rather than
        counted as non-exceeding, which would bias the p-value downward.
    """
    null = np.asarray(null)
    null = null[~np.isnan(null)]
    n = len(null)
    p_greater = (np.sum(null >= observed) + 1) / (n + 1)
    p_less = (np.sum(null <= observed) + 1) / (n + 1)
    if alternative == 'greater':
        return p_greater
    if alternative == 'less':
        return p_less
    if alternative == 'two-sided':
        return min(1.0, 2 * min(p_greater, p_less))
    raise ValueError(f"Unrecognized alternative: {alternative!r}")


def grouped_permutation_spearman(
    x, y, groups, n_permutations: int = 1000, seed: int = 0,
) -> tuple[float, float]:
    """Within-group Spearman correlation, tested by shuffling y within groups.

    Points sharing a group are not independent (e.g. one recording's DDM
    states), and groups can differ in level. Both x and y are therefore
    centered on their group's mean before the correlation, so rho measures
    whether, within a group, larger x goes with larger y, pooled over groups
    — the rank analogue of a repeated-measures correlation. The null keeps
    each group's x values and permutes only which of that group's y values
    they pair with, which asks the same question.

    Parameters
    ----------
    x, y : 1-D array-like
        Paired values. Pairs where either is not finite are dropped, together
        with their group label; a group left with one pair carries no
        within-group information and is dropped too.
    groups : 1-D array-like
        Group label per pair; shuffles never move y across labels.
    n_permutations : int
        Number of within-group shuffles in the null.
    seed : int
        Seed for ``numpy.random.default_rng``, so the p-value is reproducible.

    Returns
    -------
    rho, p : float
        Spearman's rho and its two-sided add-one permutation p-value
        (``permutation_pvalue``). Both NaN when fewer than 3 pairs remain,
        or when x or y does not vary within any group.
    """
    pairs = pd.DataFrame({'x': x, 'y': y, 'group': groups})
    pairs = pairs[np.isfinite(pairs['x']) & np.isfinite(pairs['y'])]
    pairs = pairs[pairs.groupby('group')['x'].transform('size') > 1]
    if len(pairs) < 3:
        return np.nan, np.nan
    centered = pairs[['x', 'y']] - pairs.groupby('group')[['x', 'y']].transform('mean')
    x, y, groups = (centered['x'].to_numpy(), centered['y'].to_numpy(),
                    pairs['group'].to_numpy())
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan, np.nan
    rho = spearmanr(x, y).statistic
    rng = np.random.default_rng(seed)
    # Every row lists the positions sorted by group, ties broken at random, so
    # each group occupies the same slots as in the fixed order: pairing slot
    # for slot moves y only within its group.
    fixed = np.argsort(groups, kind='stable')
    shuffled = np.lexsort((
        rng.random((n_permutations, len(groups))),
        np.broadcast_to(groups, (n_permutations, len(groups))),
    ))
    x_ranks = rankdata(x)[fixed]
    y_ranks = rankdata(y)[shuffled]
    # Spearman's rho is Pearson's r on ranks; permuting y leaves its mean and
    # norm unchanged, so only the cross product varies across draws.
    x_centered = x_ranks - x_ranks.mean()
    y_centered = y_ranks - y_ranks.mean()
    null = (y_centered @ x_centered) / (
        np.linalg.norm(x_centered) * np.linalg.norm(y_centered[0])
    )
    return rho, permutation_pvalue(rho, null, 'two-sided')


def bootstrap_pooled_pvalue(
    observed_by_stratum,
    null_by_stratum: list[np.ndarray],
    groups,
    reduce: Callable[[np.ndarray, np.ndarray], float],
    rng: np.random.Generator,
    n_bootstrap: int = 1000,
    alternative: str = 'greater',
) -> tuple[float, float]:
    """Test pooled observed values against pooled nulls across resampled groups.

    Each of ``n_bootstrap`` iterations draws a hierarchical resample — groups
    with replacement, then strata with replacement within each drawn group, as
    :func:`hierarchical_bootstrap` does — and pools two things over it with
    ``reduce``: the drawn strata's observed values, and one value drawn from
    each drawn stratum's null vector. The p-value is the share of iterations
    in which the pooled null reaches the pooled observed value.

    Resampling the groups puts the variability between them into the test,
    as the random-effects weights of :func:`random_effects_pooled_value`
    already assume: an effect carried by a few groups fails in the resamples
    that leave them out. Holding the groups fixed and drawing only the nulls
    would instead test whether any stratum beats its null, which a small
    effect over many strata, or a large one in a single group, passes.

    A reduction that weighs groups recomputes its weights in every resample.
    Each null value is drawn independently within its stratum, so the null
    vectors need not share a length; each is an arbitrarily ordered donor
    set, with no column shared across strata.

    Parameters
    ----------
    observed_by_stratum : 1-D array-like, shape (n_strata,)
        One observed statistic (e.g. ΔR²) per stratum.
    null_by_stratum : list of 1-D np.ndarray
        Per-stratum null vectors; lengths may differ. Each must be non-empty.
    groups : 1-D array-like, shape (n_strata,)
        The group each stratum belongs to (e.g. its mouse), passed to
        ``reduce`` beside the values.
    reduce : callable
        ``reduce(values, groups) -> float``, applied to the observed values and
        the null draws of every resample, and to the full observed values.
    rng : np.random.Generator
        Source of the bootstrap draws; the caller owns the seed.
    n_bootstrap : int
        Number of resamples. Sets the p-value floor 1 / (n_bootstrap+1).
    alternative : {'greater', 'less', 'two-sided'}
        Tail passed through to :func:`permutation_pvalue`, applied to the
        pooled observed value minus the pooled null.

    Returns
    -------
    observed_stat : float
        ``reduce(observed_by_stratum, groups)``, over the data as recorded.
    p_value : float
        Share of resamples, with the +1 correction, in which the pooled null
        reaches the pooled observed value.
    """
    observed = np.asarray(observed_by_stratum, dtype=float)
    members = _group_members(groups)
    margins = []
    for _ in range(n_bootstrap):
        picks, labels = _hierarchical_draw(members, rng)
        null_draw = np.array([rng.choice(null_by_stratum[i]) for i in picks])
        margins.append(reduce(null_draw, labels) - reduce(observed[picks], labels))
    return (float(reduce(observed, groups)),
            permutation_pvalue(0.0, margins, alternative))


def hierarchical_bootstrap(
    values,
    groups,
    reduce: Callable[[np.ndarray, np.ndarray], float],
    rng: np.random.Generator,
    n_bootstrap: int = 1000,
) -> np.ndarray:
    """Resample a grouped statistic by drawing groups, then values within them.

    One resample draws as many groups as there are, with replacement, then
    each drawn group's values, with replacement and as many as it holds, and
    passes them through ``reduce``. Drawn groups are relabelled 0..N-1, so a
    group drawn twice enters the reduction as two groups. A reduction that
    weighs groups, such as :func:`random_effects_pooled_value`, recomputes its
    weights in every resample. :func:`bootstrap_pooled_pvalue` draws the same
    resamples to test against a null; this returns the resampled values
    themselves, effect included, for an interval.

    Parameters
    ----------
    values : 1-D array-like, shape (n_values,)
        One value per unit (e.g. ΔR² per recording).
    groups : 1-D array-like, shape (n_values,)
        The group each value belongs to (e.g. its mouse); any hashable labels.
    reduce : callable
        ``reduce(values, groups) -> float``, applied to every resample.
    rng : np.random.Generator
        Source of the draws; the caller owns the seed.
    n_bootstrap : int
        Number of resamples.

    Returns
    -------
    np.ndarray, shape (n_bootstrap,)
        The reduced value of every resample.
    """
    values = np.asarray(values, dtype=float)
    members = _group_members(groups)
    return np.array([reduce(values[picks], labels)
                     for picks, labels in (_hierarchical_draw(members, rng)
                                           for _ in range(n_bootstrap))])


def _group_members(groups) -> list[np.ndarray]:
    """Positions of each group's values, one array per group in sorted order."""
    _, codes = np.unique(groups, return_inverse=True)
    return [np.flatnonzero(codes == g) for g in range(codes.max() + 1)]


def _hierarchical_draw(
    members: list[np.ndarray], rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """One two-level resample: groups with replacement, then values within each.

    Returns the drawn value positions and their group labels, relabelled
    0..N-1 so a group drawn twice enters a reduction as two groups.
    """
    drawn = [members[g] for g in rng.integers(len(members), size=len(members))]
    picks = np.concatenate([rng.choice(idx, size=len(idx)) for idx in drawn])
    labels = np.repeat(np.arange(len(drawn)), [len(idx) for idx in drawn])
    return picks, labels


def _weighted_squared_deviations(
    tau2: float, means: np.ndarray, variances: np.ndarray,
) -> float:
    """Σ w (y − ȳ_w)² with w = 1 / (v + τ²), ȳ_w the mean weighted by w."""
    weights = 1 / (variances + tau2)
    return float(np.sum(weights * (means - np.average(means, weights=weights)) ** 2))


def paule_mandel_tau2(means, variances) -> float:
    """Between-group variance τ² of a random-effects model, by Paule-Mandel.

    τ² is the value at which the weighted sum of squared deviations of the
    group means from their weighted mean, weights 1 / (v + τ²), equals its
    expectation, the number of groups less one. That sum falls as τ² grows,
    so the root is unique.

    Parameters
    ----------
    means : 1-D array-like, shape (n_groups,)
        One mean per group.
    variances : 1-D array-like, shape (n_groups,)
        Sampling variance v of each group's mean. Each must be positive.

    Returns
    -------
    float
        τ² ≥ 0. Zero for one group, and when the sum is already at or below
        ``n_groups - 1`` at τ² = 0: the group means then differ no more than
        their sampling variances account for.
    """
    means = np.asarray(means, dtype=float)
    variances = np.asarray(variances, dtype=float)
    expected = len(means) - 1

    def excess(tau2: float) -> float:
        return _weighted_squared_deviations(tau2, means, variances) - expected

    # One group has nothing to vary between; checked before `excess`, whose
    # round-off can leave a positive sum with no degrees of freedom to absorb.
    if expected == 0 or excess(0.0) <= 0:
        return 0.0
    # Every weight is below 1 / τ², so the sum is below SS / τ² and has reached
    # its expectation by τ² = SS / (n_groups - 1).
    upper = np.sum((means - means.mean()) ** 2) / expected
    return float(brentq(excess, 0.0, upper))


def random_effects_weights(values, groups) -> tuple[np.ndarray, np.ndarray]:
    """Group means and their random-effects weights 1 / (v + τ²).

    v is a group's sampling variance: the within-group variance pooled over
    every group, each value measured from its own group's mean, over that
    group's size. Pooling keeps v positive for a group of one value, or one
    whose values are all equal. τ² is :func:`paule_mandel_tau2` of the means.

    When no group varies within itself — every group holds one value, or
    repeats of one — there is no variance to pool and the groups weigh
    equally.

    Parameters
    ----------
    values : 1-D array-like, shape (n_values,)
        One value per unit.
    groups : 1-D array-like, shape (n_values,)
        The group each value belongs to; any hashable labels.

    Returns
    -------
    means : np.ndarray, shape (n_groups,)
        Group means, in sorted label order.
    weights : np.ndarray, shape (n_groups,)
        Unnormalized weights, parallel to ``means``.
    """
    values = np.asarray(values, dtype=float)
    _, codes, sizes = np.unique(groups, return_inverse=True, return_counts=True)
    means = np.bincount(codes, weights=values) / sizes
    within_ss = np.sum((values - means[codes]) ** 2)
    if within_ss == 0:
        return means, np.ones_like(means)
    variances = within_ss / (len(values) - len(sizes)) / sizes
    return means, 1 / (variances + paule_mandel_tau2(means, variances))


def random_effects_pooled_value(values, groups) -> float:
    """Random-effects pooled value: the group means averaged with the weights
    of :func:`random_effects_weights`, whose arguments these are."""
    means, weights = random_effects_weights(values, groups)
    return float(np.average(means, weights=weights))


def add_fdr_qvalues(
    df: pd.DataFrame,
    p_col: str = 'p_value',
    group_cols: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Add Benjamini-Hochberg false-discovery-rate q-values to a p-value table.

    Parameters
    ----------
    df : pd.DataFrame
        Any frame carrying a p-value column. Not modified; a copy is returned.
    p_col : str
        Name of the p-value column to correct.
    group_cols : sequence of str, optional
        Columns defining independent correction families. ``None`` corrects the
        whole frame as one family; otherwise each group of ``group_cols`` is
        corrected on its own, so a group's family size is its own row count.

    Returns
    -------
    pd.DataFrame
        Copy of ``df`` in its original row order with a float ``q_value``
        column. Rows whose ``p_col`` is NaN get a NaN ``q_value`` and are left
        out of the correction, so they do not inflate the family size.
    """
    from statsmodels.stats.multitest import multipletests

    p = df[p_col].to_numpy(dtype=float)
    if group_cols is None:
        families = [np.arange(len(df))]
    else:
        families = list(df.groupby(list(group_cols), sort=False).indices.values())

    q = np.full(len(df), np.nan)
    for positions in families:
        scored = positions[~np.isnan(p[positions])]
        if scored.size:
            q[scored] = multipletests(p[scored], method='fdr_bh')[1]

    out = df.copy()
    out['q_value'] = q
    return out


# =============================================================================
# Canonical Correlation Analysis
# =============================================================================


class CCAResult:
    """Container for a CCA fit result.

    Attributes
    ----------
    x_weights : pd.DataFrame
        (K, n_components) neural feature weights.
    y_weights : pd.DataFrame
        (P, n_components) behavioral parameter weights.
    x_scores : np.ndarray
        (n, n_components) neural canonical variates.
    y_scores : np.ndarray
        (n, n_components) behavioral canonical variates.
    correlations : np.ndarray
        (n_components,) canonical correlations.
    p_values : np.ndarray or None
        (n_components,) from permutation test, None if no permutation.
    n_recordings : int
    n_permutations : int
    alpha : float or None
        Selected regularization strength (sparse CCA only).
    l1_ratio : float or None
        L1/L2 mixing ratio (sparse CCA only). 0 = ridge, 1 = lasso.
    x_variance_explained : np.ndarray or None
        (n_components,) variance extracted from the neural block per variate
        (mean squared loading). None if not computed.
    y_variance_explained : np.ndarray or None
        (n_components,) variance extracted from the behavioral block per variate.
    """

    def __init__(self, x_weights, y_weights, x_scores, y_scores,
                 correlations, p_values, n_recordings, n_permutations,
                 alpha=None, l1_ratio=None,
                 x_variance_explained=None, y_variance_explained=None):
        self.x_weights = x_weights
        self.y_weights = y_weights
        self.x_scores = x_scores
        self.y_scores = y_scores
        self.correlations = correlations
        self.p_values = p_values
        self.n_recordings = n_recordings
        self.n_permutations = n_permutations
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.x_variance_explained = x_variance_explained
        self.y_variance_explained = y_variance_explained


def cca_variance_extracted(data, scores):
    """Variance extracted (adequacy) per canonical variate.

    For each variate, the mean over features of the squared loading — the
    squared Pearson correlation between each original feature and the variate.
    This is the fraction of variance in ``data``'s own feature block that the
    variate captures.

    Parameters
    ----------
    data : np.ndarray
        (n, K) feature block (neural or behavioral).
    scores : np.ndarray
        (n, n_components) canonical variates for that block.

    Returns
    -------
    np.ndarray
        (n_components,) variance extracted per variate, in [0, 1]. Constant
        features (zero variance) contribute a loading of 0.
    """
    data = np.asarray(data, dtype=float)
    scores = np.asarray(scores, dtype=float)
    n = data.shape[0]
    dc = data - data.mean(axis=0, keepdims=True)
    sc = scores - scores.mean(axis=0, keepdims=True)
    cov = (dc.T @ sc) / n                          # (K, n_components)
    denom = np.outer(dc.std(axis=0), sc.std(axis=0))
    with np.errstate(divide='ignore', invalid='ignore'):
        loadings = np.where(denom > 0, cov / denom, 0.0)
    return (loadings ** 2).mean(axis=0)


def fit_cca(X, Y, n_components=None, n_permutations=0, session_labels=None,
            seed=None, scale=True):
    """Fit canonical correlation analysis between neural and behavioral features.

    Parameters
    ----------
    X : pd.DataFrame
        (n_recordings, K) neural features. NaN rows dropped.
    Y : pd.DataFrame
        (n_recordings, P) behavioral features, aligned to X.
    n_components : int or None
        Number of canonical variates. Default: min(K, P, n).
    n_permutations : int
        If > 0, run permutation test.
    session_labels : pd.Series or None
        Session identifier per row. When provided, permutations shuffle
        at the session level (all rows of a session move together).
    seed : int or None
        RNG seed for reproducibility.
    scale : bool
        If True (default), standardize X and Y before fitting. Set to False
        when passing pre-standardized data.

    Returns
    -------
    CCAResult
    """
    from sklearn.cross_decomposition import CCA
    from sklearn.preprocessing import StandardScaler
    from scipy.stats import pearsonr

    # Drop rows with NaN in either X or Y
    valid = X.notna().all(axis=1) & Y.notna().all(axis=1)
    X_clean = X.loc[valid].copy()
    Y_clean = Y.loc[valid].copy()

    n = len(X_clean)
    if n < 3:
        raise ValueError(f"Need at least 3 recordings, got {n}")

    # Drop constant Y columns
    y_std = Y_clean.std()
    varying = y_std[y_std > 0].index
    if len(varying) == 0:
        raise ValueError("Y has no variance — all columns are constant")
    Y_clean = Y_clean[varying]

    k = X_clean.shape[1]
    p = Y_clean.shape[1]
    max_components = min(k, p, n)
    if n_components is None:
        n_components = max_components
    else:
        n_components = min(n_components, max_components)

    # Standardize
    if scale:
        x_scaler = StandardScaler()
        y_scaler = StandardScaler()
        X_z = x_scaler.fit_transform(X_clean.values)
        Y_z = y_scaler.fit_transform(Y_clean.values)
    else:
        X_z = X_clean.values
        Y_z = Y_clean.values

    # Fit CCA
    cca = CCA(n_components=n_components, max_iter=1000)
    x_scores, y_scores = cca.fit_transform(X_z, Y_z)

    # Canonical correlations
    correlations = np.array([
        pearsonr(x_scores[:, i], y_scores[:, i])[0]
        for i in range(n_components)
    ])

    # Weights as DataFrames preserving feature names
    comp_names = [f'CC{i+1}' for i in range(n_components)]
    x_weights = pd.DataFrame(cca.x_weights_, index=X_clean.columns,
                              columns=comp_names)
    y_weights = pd.DataFrame(cca.y_weights_, index=Y_clean.columns,
                              columns=comp_names)

    # Permutation test
    p_values = None
    if n_permutations > 0:
        rng = np.random.default_rng(seed)
        perm_corrs = np.zeros((n_permutations, n_components))

        if session_labels is not None:
            session_labels_clean = session_labels.loc[valid].values
            unique_sessions = np.unique(session_labels_clean)
        else:
            session_labels_clean = None

        for perm_i in tqdm(range(n_permutations), desc='CCA permutations'):
            if session_labels_clean is not None:
                # Shuffle at session level
                shuffled_sessions = rng.permutation(unique_sessions)
                session_map = dict(zip(unique_sessions, shuffled_sessions))
                new_labels = np.array([session_map[s] for s in session_labels_clean])
                # Reorder Y rows according to shuffled session mapping
                sort_idx = np.argsort(session_labels_clean)
                new_sort_idx = np.argsort(new_labels)
                Y_perm = np.empty_like(Y_z)
                Y_perm[sort_idx] = Y_z[new_sort_idx]
            else:
                perm_idx = rng.permutation(n)
                Y_perm = Y_z[perm_idx]

            cca_perm = CCA(n_components=n_components, max_iter=1000)
            try:
                xs_perm, ys_perm = cca_perm.fit_transform(X_z, Y_perm)
                for j in range(n_components):
                    perm_corrs[perm_i, j] = pearsonr(xs_perm[:, j], ys_perm[:, j])[0]
            except Exception:
                perm_corrs[perm_i, :] = 0.0

        p_values = np.array([
            (np.sum(perm_corrs[:, j] >= correlations[j]) + 1) / (n_permutations + 1)
            for j in range(n_components)
        ])

    return CCAResult(
        x_weights=x_weights,
        y_weights=y_weights,
        x_scores=x_scores,
        y_scores=y_scores,
        correlations=correlations,
        p_values=p_values,
        n_recordings=n,
        n_permutations=n_permutations,
        x_variance_explained=cca_variance_extracted(X_z, x_scores),
        y_variance_explained=cca_variance_extracted(Y_z, y_scores),
    )


def fit_sparse_cca(X, Y, n_components=None, n_permutations=0,
                   session_labels=None, seed=None, scale=True,
                   alpha=0.01, l1_ratio=0.0, unit_norm=True):
    """Fit sparse CCA between neural and behavioral features.

    Uses cca-zoo's ElasticCCA with elastic net regularization. The ``alpha``
    parameter controls regularization strength (higher = more shrinkage).
    The ``l1_ratio`` controls the L1/L2 mix (0 = pure ridge, 1 = pure lasso).

    When ``alpha`` or ``l1_ratio`` is a list, performs grid search over all
    combinations on the full data and selects the pair with the highest
    canonical correlation.

    Parameters
    ----------
    X : pd.DataFrame
        (n_recordings, K) neural features. NaN rows dropped.
    Y : pd.DataFrame
        (n_recordings, P) behavioral features, aligned to X.
    n_components : int or None
        Number of canonical variates. Default: min(K, P, n).
    n_permutations : int
        If > 0, run permutation test.
    session_labels : pd.Series or None
        Session identifier per row. Used for session-level permutation
        shuffling.
    seed : int or None
        RNG seed for reproducibility.
    scale : bool
        If True (default), standardize X and Y before fitting.
    alpha : float or list[float]
        Regularization strength. When a list, grid-searched.
    l1_ratio : float or list[float]
        L1/L2 mixing ratio. 0 = ridge, 1 = lasso. When a list,
        grid-searched.
    unit_norm : bool
        If True (default), rescale weight vectors to unit L2 norm per
        component, matching sklearn CCA's convention.

    Returns
    -------
    CCAResult
    """
    try:
        from cca_zoo.linear import ElasticCCA
    except ImportError:
        raise ImportError(
            "cca-zoo is required for sparse CCA. "
            "Install with: uv pip install cca-zoo"
        )
    from sklearn.preprocessing import StandardScaler
    from scipy.stats import pearsonr

    # Drop rows with NaN in either X or Y
    valid = X.notna().all(axis=1) & Y.notna().all(axis=1)
    X_clean = X.loc[valid].copy()
    Y_clean = Y.loc[valid].copy()

    n = len(X_clean)
    if n < 3:
        raise ValueError(f"Need at least 3 recordings, got {n}")

    # Drop constant Y columns
    y_std = Y_clean.std()
    varying = y_std[y_std > 0].index
    if len(varying) == 0:
        raise ValueError("Y has no variance — all columns are constant")
    Y_clean = Y_clean[varying]

    k = X_clean.shape[1]
    p = Y_clean.shape[1]
    max_components = min(k, p, n)
    if n_components is None:
        n_components = max_components
    else:
        n_components = min(n_components, max_components)

    # Standardize
    if scale:
        x_scaler = StandardScaler()
        y_scaler = StandardScaler()
        X_z = x_scaler.fit_transform(X_clean.values)
        Y_z = y_scaler.fit_transform(Y_clean.values)
    else:
        X_z = X_clean.values
        Y_z = Y_clean.values

    if session_labels is not None:
        session_labels_clean = session_labels.loc[valid].values

    # Grid search over alpha × l1_ratio if lists provided
    alpha_grid = alpha if isinstance(alpha, list) else [alpha]
    l1_grid = l1_ratio if isinstance(l1_ratio, list) else [l1_ratio]

    if len(alpha_grid) * len(l1_grid) > 1:
        import itertools
        best_r, best_alpha, best_l1 = -np.inf, alpha_grid[0], l1_grid[0]
        best_ecca = None
        for a, l1 in tqdm(list(itertools.product(alpha_grid, l1_grid)),
                          desc='Grid search (alpha × l1_ratio)'):
            ecca_candidate = ElasticCCA(
                latent_dimensions=n_components,
                alpha=[a, a],
                l1_ratio=[l1, l1],
                center=False,
                random_state=seed,
            )
            try:
                xs, ys = ecca_candidate.fit_transform([X_z, Y_z])
                r = pearsonr(xs[:, 0], ys[:, 0])[0]
            except Exception:
                r = -np.inf
            if np.isfinite(r) and r > best_r:
                best_r = r
                best_alpha = a
                best_l1 = l1
                best_ecca = ecca_candidate
        alpha = best_alpha
        l1_ratio = best_l1
        ecca = best_ecca
        x_scores, y_scores = ecca.transform([X_z, Y_z])
    else:
        alpha = alpha_grid[0]
        l1_ratio = l1_grid[0]
        ecca = ElasticCCA(
            latent_dimensions=n_components,
            alpha=[alpha, alpha],
            l1_ratio=[l1_ratio, l1_ratio],
            center=False,
            random_state=seed,
        )
        x_scores, y_scores = ecca.fit_transform([X_z, Y_z])

    # Canonical correlations
    correlations = np.array([
        pearsonr(x_scores[:, i], y_scores[:, i])[0]
        for i in range(n_components)
    ])

    # Weights as DataFrames preserving feature names
    comp_names = [f'CC{i+1}' for i in range(n_components)]
    x_raw = ecca.weights_[0].copy()
    y_raw = ecca.weights_[1].copy()
    if unit_norm:
        for i in range(n_components):
            x_n = np.linalg.norm(x_raw[:, i])
            y_n = np.linalg.norm(y_raw[:, i])
            if x_n > 0:
                x_raw[:, i] /= x_n
            if y_n > 0:
                y_raw[:, i] /= y_n
    x_weights = pd.DataFrame(x_raw, index=X_clean.columns,
                              columns=comp_names)
    y_weights = pd.DataFrame(y_raw, index=Y_clean.columns,
                              columns=comp_names)

    # Permutation test
    p_values = None
    if n_permutations > 0:
        rng = np.random.default_rng(seed)
        perm_corrs = np.zeros((n_permutations, n_components))

        if session_labels is not None:
            unique_sessions = np.unique(session_labels_clean)
        else:
            session_labels_clean = None

        for perm_i in tqdm(range(n_permutations),
                           desc='Sparse CCA permutations'):
            if session_labels_clean is not None:
                shuffled_sessions = rng.permutation(unique_sessions)
                session_map = dict(zip(unique_sessions, shuffled_sessions))
                new_labels = np.array([session_map[s]
                                       for s in session_labels_clean])
                sort_idx = np.argsort(session_labels_clean)
                new_sort_idx = np.argsort(new_labels)
                Y_perm = np.empty_like(Y_z)
                Y_perm[sort_idx] = Y_z[new_sort_idx]
            else:
                perm_idx = rng.permutation(n)
                Y_perm = Y_z[perm_idx]

            ecca_perm = ElasticCCA(
                latent_dimensions=n_components,
                alpha=[alpha, alpha],
                l1_ratio=[l1_ratio, l1_ratio],
                center=False,
                random_state=seed,
            )
            try:
                xs_perm, ys_perm = ecca_perm.fit_transform([X_z, Y_perm])
                for j in range(n_components):
                    perm_corrs[perm_i, j] = pearsonr(
                        xs_perm[:, j], ys_perm[:, j])[0]
            except Exception:
                perm_corrs[perm_i, :] = 0.0

        p_values = np.array([
            (np.sum(perm_corrs[:, j] >= correlations[j]) + 1)
            / (n_permutations + 1)
            for j in range(n_components)
        ])

    return CCAResult(
        x_weights=x_weights,
        y_weights=y_weights,
        x_scores=x_scores,
        y_scores=y_scores,
        correlations=correlations,
        p_values=p_values,
        n_recordings=n,
        n_permutations=n_permutations,
        alpha=alpha,
        l1_ratio=l1_ratio,
        x_variance_explained=cca_variance_extracted(X_z, x_scores),
        y_variance_explained=cca_variance_extracted(Y_z, y_scores),
    )


def select_block_terms(columns, mains) -> list:
    """Select model-term columns belonging to one category block.

    A coefficient column name is a statsmodels term: a single factor (a main
    effect, e.g. ``'contrast'``) or factors joined by ``':'`` (an interaction,
    e.g. ``'contrast:side'``). A column belongs to the block when every one of
    its ``':'``-split factors is in ``mains``. This keeps the block's main
    effects and its within-block interactions while excluding the intercept and
    any interaction that crosses into another category. Variable-agnostic: the
    caller supplies the block's main effects.

    Parameters
    ----------
    columns : iterable of str
        Coefficient column (model term) names.
    mains : iterable of str
        The block's main-effect factor names.

    Returns
    -------
    list of str
        Block columns, in input order.
    """
    mains = set(mains)
    return [col for col in columns if set(col.split(':')) <= mains]


def cross_project_cca(X_z, Y_z, target_result):
    """Cross-project data through another cohort's CCA weights.

    Parameters
    ----------
    X_z : np.ndarray
        (n, K) standardized neural features for the source cohort.
    Y_z : np.ndarray
        (n, P) standardized behavioral features for the source cohort.
    target_result : CCAResult
        CCA fit from the target cohort whose weights are used.

    Returns
    -------
    float
        Pearson r between projected neural and behavioral CC1 scores.
    """
    from scipy.stats import pearsonr

    x_proj = X_z @ target_result.x_weights['CC1'].values
    y_proj = Y_z @ target_result.y_weights['CC1'].values
    r, _ = pearsonr(x_proj, y_proj)
    return r


def align_cca_signs(results, reference=None):
    """Align CCA weight signs across cohorts to a reference.

    CCA has sign indeterminacy: ``(w_x, w_y)`` and ``(-w_x, -w_y)`` yield
    the same canonical correlation. This function flips both weight vectors
    (and scores) for each cohort so that the neural CC1 weights point in the
    same direction as the reference cohort.

    Parameters
    ----------
    results : dict[str, CCAResult]
        Per-cohort CCA fits.
    reference : str, optional
        Key of the reference cohort. Default: first in sorted order.

    Returns
    -------
    dict[str, CCAResult]
        New dict with sign-aligned copies. Originals are not mutated.
    """
    if reference is None:
        reference = sorted(results.keys())[0]

    ref_w = results[reference].x_weights['CC1'].values
    aligned = {}

    for key, res in results.items():
        w = res.x_weights['CC1'].values
        cos = np.dot(ref_w, w) / (np.linalg.norm(ref_w) * np.linalg.norm(w))
        if cos < 0:
            aligned[key] = CCAResult(
                x_weights=-res.x_weights,
                y_weights=-res.y_weights,
                x_scores=-res.x_scores,
                y_scores=-res.y_scores,
                correlations=res.correlations,
                p_values=res.p_values,
                n_recordings=res.n_recordings,
                n_permutations=res.n_permutations,
                alpha=res.alpha,
                l1_ratio=res.l1_ratio,
                x_variance_explained=res.x_variance_explained,
                y_variance_explained=res.y_variance_explained,
            )
        else:
            aligned[key] = res

    return aligned


def compare_cca_weights(result_a, result_b):
    """Cosine similarity between two CCA fits' CC1 weight vectors.

    Parameters
    ----------
    result_a, result_b : CCAResult

    Returns
    -------
    dict
        Keys: ``neural_cosine``, ``behavioral_cosine``.
    """
    def _cosine(a, b):
        dot = np.dot(a, b)
        norm = np.linalg.norm(a) * np.linalg.norm(b)
        return dot / norm if norm > 0 else 0.0

    w_a_x = result_a.x_weights['CC1'].values
    w_b_x = result_b.x_weights['CC1'].values
    w_a_y = result_a.y_weights['CC1'].values
    w_b_y = result_b.y_weights['CC1'].values

    return {
        'neural_cosine': _cosine(w_a_x, w_b_x),
        'behavioral_cosine': _cosine(w_a_y, w_b_y),
    }


# =============================================================================
# Linear Mixed-Effects Models
# =============================================================================



class LMMResult:
    """Container for a single LMM fit result.

    Attributes
    ----------
    model : statsmodels MixedLM
    result : statsmodels MixedLMResults
    summary_df : pd.DataFrame
        Fixed-effects coefficient table.
    variance_explained : dict
        Keys: 'marginal', 'conditional'.
    random_effects : dict
        Subject → pd.Series of BLUPs.
    predictions : pd.DataFrame or None
        Model predictions on a design grid (set by callers, not by fit_lmm).
    emm_reward : pd.DataFrame or None
        Estimated marginal means for reward factor.
    emm_side : pd.DataFrame or None
        Estimated marginal means for side factor.
    emm_contrast : pd.DataFrame or None
        Estimated marginal means for contrast factor.
    contrast_slopes : pd.DataFrame or None
        Population and subject-level contrast slopes per reward condition.
    """

    def __init__(self, model, result, summary_df, variance_explained,
                 random_effects, contrast_coding='log',
                 contrast_center=0.0):
        self.model = model
        self.result = result
        self.summary_df = summary_df
        self.variance_explained = variance_explained
        self.random_effects = random_effects
        self.contrast_coding = contrast_coding
        self.contrast_center = contrast_center
        self.predictions = None
        self.emm_reward = None
        self.emm_side = None
        self.emm_contrast = None
        self.contrast_slopes = None
        self.interaction_contrast_reward = None
        self.interaction_contrast_side = None
        self.interaction_reward_side = None

    @property
    def contrast_col(self):
        """Column name for the contrast predictor in the fitted model."""
        return 'contrast'


def _variance_explained(result, df, response_col):
    """Partition the variance of the observed response explained by a MixedLM.

    A data-based variance partition, not Nakagawa & Schielzeth R². The
    denominator is the empirical ``var(observed y)``, fixed across the nested
    models compared in a drop-one analysis. Holding the denominator constant is
    what makes the difference of two marginal values a clean unique (semipartial)
    R²: the variance the dropped predictor explains over and above the rest.

    The ratios are returned unclipped. With a shared empirical denominator the
    fitted-value variance can exceed ``var(y)`` (sampling noise, misfit), so
    values may fall outside [0, 1]; a value outside that range signals model
    misfit rather than an error to be hidden.

    Parameters
    ----------
    result : statsmodels MixedLMResults
    df : pd.DataFrame
        The data used for fitting.
    response_col : str
        Name of the dependent variable column.

    Returns
    -------
    dict
        Keys: 'marginal' (fixed effects only) and 'conditional' (fixed +
        random), both float and unclipped. ``conditional >= marginal`` always
        holds because the random-effect variance is non-negative.
    """
    y = df[response_col].values
    var_y = np.var(y)
    if var_y == 0:
        return {'marginal': 0.0, 'conditional': 0.0}

    fe_params = result.fe_params.values
    exog = result.model.exog
    y_pred_fe = exog @ fe_params
    y_pred_full = result.fittedvalues.values

    var_fixed = np.var(y_pred_fe)
    var_random = np.var(y_pred_full - y_pred_fe)

    return {
        'marginal': float(var_fixed / var_y),
        'conditional': float((var_fixed + var_random) / var_y),
    }


def _warn_dropped_fit(formula: str, groups: pd.Series, exc: Exception) -> None:
    """Warn that a singular/degenerate LMM fit was dropped, so the loss of a
    fit from a result set is never silent."""
    warnings.warn(
        f"fit_lmm dropped a singular/degenerate fit "
        f"(formula={formula!r}, groups={groups.name!r}): {exc}"
    )


def _event_diff(trials, end_col, start_col):
    """Per-trial `end_col - start_col`, or all-NaN if either column is absent."""
    if end_col in trials.columns and start_col in trials.columns:
        return trials[end_col].values - trials[start_col].values
    return np.full(len(trials), np.nan)


def peak_velocity(wheel_vel, n_trials):
    """Per-trial max |velocity| over finite samples; NaN where unavailable."""
    if wheel_vel is None:
        return np.full(n_trials, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)  # all-NaN rows
        return np.nanmax(np.abs(wheel_vel), axis=1)


def aggregation_keys(group_cols: Sequence[str],
                     unit_cols: Sequence[str] | None = None,
                     center_by: str | None = None) -> list[str]:
    """The columns a :func:`aggregate_conditions` call distinguishes.

    Its condition keys, the columns identifying an averaging unit, and the
    column it centers over. Pre-aggregating a frame to exactly these keys
    loses nothing the reduction would have used, which is what lets a caller
    reduce its input in pieces and hand over cells instead of observations.
    """
    keys = list(group_cols) + list(unit_cols or [])
    if center_by is not None and center_by not in keys:
        keys.append(center_by)
    return keys


def _pool_cells(df: pd.DataFrame, value_col: str, group_cols: list[str],
                count_col: str, sumsq_col: str | None) -> pd.DataFrame:
    """Pool pre-aggregated cells back to trial-level means, SEMs and counts.

    Each cell carries a mean, a trial count and a within-cell sum of squares,
    which are the sufficient statistics for the pooled moments: the count and
    the mean give the pooled mean, and the sum of squares recovers the spread
    the cell means themselves have already averaged away. ``n`` counts trials,
    not cells. A condition with one trial yields a null SEM, matching the
    unpooled reduction.
    """
    if sumsq_col is None:
        raise ValueError(
            "pooling pre-aggregated cells needs the within-cell sum of "
            "squares: pass sumsq_col, or reduce over units with unit_cols")
    valid = df[value_col].notna()
    totals = (
        df.assign(_weighted=df[value_col] * df[count_col],
                  _weight=df[count_col].where(valid),
                  _sumsq=df[sumsq_col].where(valid))
        .groupby(group_cols, dropna=False, observed=True)[['_weighted',
                                                           '_weight',
                                                           '_sumsq']]
        .sum(min_count=1)
    )
    n = totals['_weight']
    variance = ((totals['_sumsq'] - totals['_weighted'] ** 2 / n)
                / (n - 1)).where(n > 1).clip(lower=0)
    return pd.DataFrame({
        'mean': totals['_weighted'] / n,
        'sem': np.sqrt(variance / n),
        'n': n.fillna(0).astype(int),
    }).reset_index()


def _unit_means(df: pd.DataFrame, value_col: str, unit_keys: list[str],
                count_col: str | None) -> pd.DataFrame:
    """Average ``value_col`` within each ``unit_keys`` combination.

    ``count_col`` names the trial count behind each row, for a frame of
    pre-aggregated cells: the unit mean then weights each cell by it, which
    reproduces the mean over the underlying trials. ``None`` weights rows
    equally. Rows with a null value are excluded from both the numerator and
    the weight total, so a unit with no value at all comes back null rather
    than zero.
    """
    grouped = df.groupby(unit_keys, dropna=False, observed=True)
    if count_col is None:
        return grouped[value_col].mean().reset_index()
    totals = (
        df.assign(_weighted=df[value_col] * df[count_col],
                  _weight=df[count_col].where(df[value_col].notna()))
        .groupby(unit_keys, dropna=False, observed=True)[['_weighted',
                                                          '_weight']]
        .sum(min_count=1)
    )
    return (totals['_weighted'] / totals['_weight']).rename(
        value_col).reset_index()


def aggregate_conditions(
    df: pd.DataFrame,
    value_col: str,
    group_cols: Sequence[str],
    unit_cols: Sequence[str] | None = None,
    center_by: str | None = None,
    count_col: str | None = None,
    sumsq_col: str | None = None,
) -> pd.DataFrame:
    """Reduce a long frame to per-condition means, SEMs and unit counts.

    One reduction with two knobs rather than a set of aggregation modes: what
    each mean is taken over (``unit_cols``) and whether a within-``center_by``
    correction is applied first (``center_by``). The presets used by the
    response figures are ``unit_cols=None`` (mean over trials),
    ``unit_cols=['subject']`` (mean of subject means) and
    ``unit_cols=['eid', 'brain_region'], center_by='subject'`` (mean over
    recordings, between-subject offsets removed).

    Parameters
    ----------
    df : pd.DataFrame
        Long frame, one row per observation; not mutated.
    value_col : str
        Column reduced.
    group_cols : Sequence[str]
        Condition keys. One output row per observed combination.
    unit_cols : Sequence[str], optional
        Averaging unit. ``None`` treats every row as a unit; otherwise rows are
        averaged within each combination of these columns and the reduction runs
        over those unit means, so units are weighted equally regardless of how
        many rows each contributes.
    center_by : str, optional
        Column over which to center each condition before reducing: each unit
        has its ``center_by`` group's mean subtracted and the condition's grand
        mean added back. This is the Cousineau-style within-subject correction,
        and it leaves each condition's mean unchanged while removing the
        between-``center_by`` component from its SEM.
    count_col : str, optional
        Trial count behind each row, for a frame of pre-aggregated cells
        rather than one row per trial. Each cell then weights by it, so the
        result matches the reduction over the underlying trials. ``None``
        treats every row as one observation.
    sumsq_col : str, optional
        Within-cell sum of squared values, required with ``count_col`` when
        ``unit_cols`` is ``None`` and ignored otherwise: pooling reduces over
        trials, and the cell means alone have averaged their spread away.
        Reducing over units needs no such term, because a unit mean is a mean
        of cell means either way.

    Returns
    -------
    pd.DataFrame
        Columns ``group_cols`` + ``mean``, ``sem``, ``n``, where ``n`` counts
        the non-NaN units the SEM was taken over — trials, subjects or
        recordings, depending on ``unit_cols``. A condition with fewer than two
        units yields a NaN SEM, and one with no non-NaN values a NaN mean,
        rather than raising.

    Raises
    ------
    ValueError
        Pooling pre-aggregated cells (``count_col`` with no ``unit_cols``)
        without ``sumsq_col``.
    """
    group_cols = list(group_cols)
    if count_col is not None and unit_cols is None:
        return _pool_cells(df, value_col, group_cols, count_col, sumsq_col)
    units = df
    if unit_cols is not None:
        units = _unit_means(
            df, value_col, aggregation_keys(group_cols, unit_cols, center_by),
            count_col)
    if center_by is not None:
        by_group = units.groupby(group_cols, dropna=False,
                                 observed=True)[value_col]
        by_center = units.groupby(group_cols + [center_by], dropna=False,
                                  observed=True)[value_col]
        units = units.assign(**{
            value_col: units[value_col] - by_center.transform('mean')
            + by_group.transform('mean')
        })
    return (
        units.groupby(group_cols, dropna=False, observed=True)[value_col]
        .agg(mean='mean', sem=lambda vals: scipy_sem(vals, nan_policy='omit'),
             n='count')
        .reset_index()
    )


def band_ylim(cells: pd.DataFrame,
              margin: float = 0.05) -> tuple[float, float]:
    """Y-limits spanning every cell's mean ± SEM, padded by ``margin``.

    Taken from the error bands rather than the means, so neither bars nor
    shading are clipped. A cell averaged over a single unit has no SEM and
    counts as its mean alone.

    Parameters
    ----------
    cells : pandas.DataFrame
        :func:`aggregate_conditions` output with ``mean`` and ``sem``, every
        figure that is to share the limits stacked together.
    margin : float
        Padding at each end, as a fraction of the bands' span.
    """
    sem = cells['sem'].fillna(0)
    low, high = (cells['mean'] - sem).min(), (cells['mean'] + sem).max()
    pad = margin * (high - low)
    return low - pad, high + pad


def formula_columns(formula: str, columns) -> list:
    """Return the data columns a Wilkinson formula references.

    Selects the members of ``columns`` that appear as whole words in
    ``formula``, so wrapping (``C(contrast)``), interactions
    (``contrast * side``), and the response on the left-hand side are all
    handled without parsing the formula grammar. Word boundaries keep
    ``contrast`` from matching inside ``relative_contrast`` and ``reaction_time``
    from matching inside ``log_reaction_time``, so only columns actually named
    are returned.

    Parameters
    ----------
    formula : str
        A Wilkinson formula, e.g. ``'response ~ contrast + log_reaction_time'``.
    columns : iterable of str
        Candidate column names (typically ``df.columns``).

    Returns
    -------
    list of str
        The subset of ``columns`` named in ``formula``, in the order of
        ``columns``.
    """
    return [c for c in columns
            if re.search(rf'\b{re.escape(c)}\b', formula)]


def formula_union_columns(formulas, columns) -> list:
    """Columns referenced by any formula in a family, for complete-case fitting.

    The union of :func:`formula_columns` over ``formulas``, so a set of models
    meant to be compared can be reduced to the rows valid for every member.

    Parameters
    ----------
    formulas : iterable of str
        Wilkinson formulas (one comparison family).
    columns : iterable of str
        Candidate column names (typically ``df.columns``).

    Returns
    -------
    list of str
        Every column named by at least one formula, in the order of ``columns``.
    """
    referenced = set().union(
        *(formula_columns(f, columns) for f in formulas))
    return [c for c in columns if c in referenced]


def fit_lmm(formula, df, groups, re_formula='1', reml=True,
             contrast_coding='log', contrast_center=0.0):
    """Fit a linear mixed-effects model and return an LMMResult.

    Generic fitting function: builds the model, checks for convergence,
    computes coefficient summary and variance explained. Does not compute
    prediction grids or marginal means — callers add those.

    Parameters
    ----------
    formula : str
        Wilkinson formula for fixed effects.
    df : pd.DataFrame
        Trial-level data.
    groups : pd.Series
        Grouping variable for random effects.
    re_formula : str
        Random-effects formula (default ``'1'``).
    reml : bool
        Use REML (True) or ML (False) estimation.

    Returns
    -------
    LMMResult or None
        None if the model fails to converge or data is degenerate.
    """
    import statsmodels.formula.api as smf
    from statsmodels.tools.sm_exceptions import ConvergenceWarning

    # Complete-case rows: statsmodels' formula path drops NaN rows from the
    # design but not from the separately-passed ``groups``, misaligning them.
    # Drop here so ``df``, ``groups``, and the fit all share the same rows.
    keep = df[formula_columns(formula, df.columns)].notna().all(axis=1)
    df, groups = df[keep], groups[keep]

    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            model = smf.mixedlm(
                formula, df, groups=groups,
                re_formula=re_formula,
            )
            result = model.fit(reml=reml, method='powell', maxiter=500)
        fatal = any(
            issubclass(w.category, ConvergenceWarning)
            and 'failed to converge' in str(w.message).lower()
            for w in caught
        )
        if fatal:
            return None
    except (np.linalg.LinAlgError, ValueError) as exc:
        _warn_dropped_fit(formula, groups, exc)
        return None

    # Determine response column from formula
    response_col = formula.split('~')[0].strip()

    # Summary table
    fe_names = list(result.fe_params.index)
    summary_df = pd.DataFrame({
        'Coef.': result.fe_params,
        'Std.Err.': result.bse_fe,
        'z': result.tvalues[fe_names],
        'P>|z|': result.pvalues[fe_names],
    })

    # Variance explained and the random-effects dict depend on lazily-evaluated
    # BLUPs (result.fittedvalues, result.random_effects), which raise on a
    # singular random-effects covariance (e.g. a random slope whose variance
    # collapsed to 0). Treat that degenerate fit as a failure, like the fit
    # itself failing.
    try:
        ve = _variance_explained(result, df, response_col)
        re_dict = {
            subj: pd.Series(effects)
            for subj, effects in result.random_effects.items()
        }
    except (np.linalg.LinAlgError, ValueError) as exc:
        _warn_dropped_fit(formula, groups, exc)
        return None

    if ve['marginal'] == 0.0 and ve['conditional'] == 0.0 and np.var(df[response_col].values) == 0:
        return None

    return LMMResult(
        model=model,
        result=result,
        summary_df=summary_df,
        variance_explained=ve,
        random_effects=re_dict,
        contrast_coding=contrast_coding,
        contrast_center=contrast_center,
    )


def fit_ols(formula: str, df: pd.DataFrame):
    """Fit one ordinary-least-squares model from a Wilkinson formula.

    Formula-agnostic single-model fit: no predictor coding or column logic
    happens here, so the caller owns the design. Returns ``None`` on a
    degenerate design rather than raising, mirroring ``fit_lmm``'s
    None-on-failure contract so a comparison loop can skip the unit cleanly.
    statsmodels' OLS solves rank-deficient designs through a pseudo-inverse
    instead of raising, so a singular design is caught by comparing the fitted
    design's rank to its column count, not by an exception.

    Parameters
    ----------
    formula : str
        Wilkinson formula, e.g. ``'response ~ contrast + side'``.
    df : pd.DataFrame
        Trial-level data carrying every column the formula references.

    Returns
    -------
    statsmodels RegressionResults or None
        The fitted results (exposes ``.rsquared``, ``.params``), or ``None`` if
        the design is empty or rank-deficient.
    """
    import statsmodels.formula.api as smf

    try:
        result = smf.ols(formula, df).fit()
    except (np.linalg.LinAlgError, ValueError):
        return None
    if result.model.rank < result.model.exog.shape[1]:
        return None
    return result


def gaussian_loglik(ssr: float, n_obs: int) -> float:
    """Gaussian log-likelihood of a least-squares fit at its fitted variance.

    ``−n/2 · (log(2π · RSS / n) + 1)``, statsmodels' ``OLSResults.llf``: the
    error variance is profiled out at its maximum-likelihood value RSS / n.
    """
    return -n_obs / 2 * (np.log(2 * np.pi * ssr / n_obs) + 1)


@dataclass
class OLSResult:
    """One ordinary-least-squares fit, as much of it as the callers read.

    Attribute names are statsmodels' own, so a caller reading a
    ``RegressionResults`` reads this unchanged and the tests can compare the
    two field by field.

    Attributes
    ----------
    params, bse : pd.Series
        Coefficients and their standard errors, indexed by design column name.
    rsquared : float
        Centered on the response mean where the design has an intercept.
    ssr : float
        Residual sum of squares.
    llf : float
        Gaussian log-likelihood at the fitted error variance
        (:func:`gaussian_loglik`).
    df_model : float
        Design columns excluding the intercept.
    nobs : int
        Rows fitted.
    """

    params: pd.Series
    bse: pd.Series
    rsquared: float
    ssr: float
    llf: float
    df_model: float
    nobs: int


class SubstitutableModel:
    """Reusable design that refits fast with variables swapped.

    Builds the numeric design once from a Wilkinson formula, then answers
    queries that swap one or more raw predictor columns for new arrays,
    recomputing only the design columns whose terms involve a swapped
    variable — or only the columns of named terms, which is how an
    interaction is nulled without disturbing its main effects. Every design
    column is assumed to be the elementwise product of its ``':'``-joined
    tokens (patsy's numeric product for continuous predictors, their
    interactions and a continuous predictor's interaction with a categorical's
    dummies); a token that is neither a column of ``data`` nor a design column
    of its own, such as an in-formula transform with no main effect, cannot be
    rebuilt and raises on substitution.

    The model family is the subclass's: it implements ``_solve``, taking the
    substituted design and returning a result exposing ``params``, ``bse``,
    ``rsquared``, ``llf``, ``df_model`` and ``nobs``, or ``None`` when the
    design is degenerate. A refit loop skips a ``None`` unit cleanly, so one
    swap null serves every family (:func:`permutation_null_likelihood_ratio`).
    """

    def __init__(self, formula: str, data: pd.DataFrame):
        # Refuse a frame with a blank rather than take patsy's default and drop
        # those rows: the design would then be shorter than the raw factor
        # columns kept beside it, and every substitution would write one
        # trial's values onto another's row.
        y, X = patsy.dmatrices(formula, data, return_type='dataframe',
                               NA_action=patsy.NAAction(on_NA='raise'))
        self._y = y.to_numpy(dtype=float).ravel()
        self._X = X.to_numpy(dtype=float)
        self._column_names = list(X.design_info.column_names)
        self._column_terms = [name.split(':') for name in self._column_names]
        self._term_slices = X.design_info.term_name_slices
        # Centering is the intercept model's; without a constant column there
        # is no fitted mean to measure against, and R² runs from zero.
        self._has_intercept = any(
            np.ptp(self._X[:, j]) == 0 and self._X[0, j] != 0
            for j in range(self._X.shape[1]))
        tokens = {tok for terms in self._column_terms for tok in terms}
        self._factors = {
            tok: data[tok].to_numpy(dtype=float)
            for tok in tokens
            if tok in data.columns
        }

    def fit(
        self,
        substitution: dict[str, np.ndarray] | None = None,
        terms: list[str] | None = None,
    ):
        """The model refit with columns swapped.

        Parameters
        ----------
        substitution : dict of str to np.ndarray, optional
            Maps a raw predictor name to a replacement array of the full data
            length. A key that is not a column of ``data`` raises
            ``ValueError``.
        terms : list of str, optional
            Formula terms (patsy's names, ``'b:C(c)'`` say) whose columns the
            substitution is written into; the rest of the design keeps its
            focal values, so an interaction is nulled with its main effects
            standing. ``None`` writes each variable everywhere it appears,
            including every interaction it enters.

        Returns
        -------
        result or None
            The subclass's result, or ``None`` if the design is degenerate.
        """
        return self._solve(self._design(substitution or {}, terms))

    def r2(
        self,
        substitution: dict[str, np.ndarray] | None = None,
        terms: list[str] | None = None,
    ) -> float | None:
        """:meth:`fit`'s ``rsquared``, or ``None`` where it returns None."""
        result = self.fit(substitution, terms)
        return None if result is None else result.rsquared

    def _design(
        self,
        substitution: dict[str, np.ndarray],
        terms: list[str] | None = None,
    ) -> np.ndarray:
        """The design matrix with `substitution` written in.

        The rebuilt columns are those of the named `terms`, or with `terms`
        None every column whose ':'-joined tokens contain a substituted
        variable, so the swap propagates into every interaction it enters.
        Each is rebuilt as the elementwise product of its tokens: the
        substituted array where one is given, else the focal data column, else
        — for a categorical dummy such as ``C(c)[T.6.25]`` — the stored design
        column of that name. Every other column keeps its stored value.
        """
        unplaceable = substitution.keys() - self._factors.keys()
        if unplaceable:
            raise ValueError(
                f"cannot substitute {sorted(unplaceable)!r}: "
                "not a data column"
            )
        Xm = self._X.copy()
        if terms is None:
            rebuilt = [j for j, tokens in enumerate(self._column_terms)
                       if set(tokens) & substitution.keys()]
        else:
            rebuilt = [j for term in terms
                       for j in np.arange(Xm.shape[1])[self._term_slices[term]]]
        for j in rebuilt:
            column = np.ones(len(self._y))
            for tok in self._column_terms[j]:
                if tok in substitution:
                    column = column * substitution[tok]
                elif tok in self._factors:
                    column = column * self._factors[tok]
                elif tok in self._column_names:
                    column = column * self._X[:, self._column_names.index(tok)]
                else:
                    raise ValueError(
                        f"cannot substitute term {tok!r}: neither a data "
                        "column nor a design column"
                    )
            Xm[:, j] = column
        return Xm

    def _solve(self, Xm: np.ndarray):
        raise NotImplementedError


class SubstitutableOLS(SubstitutableModel):
    """:class:`SubstitutableModel` fitted by ordinary least squares.

    R² matches statsmodels' ``.rsquared``: centered on the response mean when
    the design carries a constant column, and measured from zero when it does
    not, since a no-intercept model has no fitted mean to centre against.
    Mirrors ``fit_ols``'s None-on-degenerate contract: a rank-deficient
    design returns ``None`` rather than raising.
    """

    def _solve(self, Xm: np.ndarray) -> OLSResult | None:
        """Least-squares fit of the stored response on `Xm`.

        Standard errors are the textbook least-squares form, the residual
        variance scaled by the diagonal of the inverted cross-product matrix:
        ``sqrt(diag((X'X)^-1) * RSS / (n - p))``, with ``p`` the design's
        column count.
        """
        ym = self._y
        beta, _, rank, _ = np.linalg.lstsq(Xm, ym, rcond=None)
        if rank < Xm.shape[1]:
            return None
        resid = ym - Xm @ beta
        centered = ym - ym.mean() if self._has_intercept else ym
        n_obs, n_columns = Xm.shape
        ssr = float(resid @ resid)
        sigma2 = ssr / (n_obs - n_columns)
        errors = np.sqrt(np.diag(np.linalg.inv(Xm.T @ Xm)) * sigma2)
        return OLSResult(
            params=pd.Series(beta, index=self._column_names),
            bse=pd.Series(errors, index=self._column_names),
            rsquared=1 - ssr / (centered ** 2).sum(),
            ssr=ssr,
            llf=gaussian_loglik(ssr, n_obs),
            df_model=float(n_columns - self._has_intercept),
            nobs=n_obs,
        )


@dataclass
class LogitResult:
    """One Firth-penalized logistic fit, named as :class:`OLSResult`.

    Attributes
    ----------
    params, bse : pd.Series
        Coefficients and their standard errors (inverse penalized-fit Fisher
        information), indexed by design column name.
    rsquared : float
        McFadden's pseudo-R², ``1 − llf / llf₀``, with ``llf₀`` the penalized
        log-likelihood of the intercept-only model on the same outcome.
    llf : float
        Penalized log-likelihood, ``log L + ½ log det(XᵀWX)``.
    df_model : float
        Design columns excluding the intercept.
    nobs : int
        Rows fitted.
    """

    params: pd.Series
    bse: pd.Series
    rsquared: float
    llf: float
    df_model: float
    nobs: int


def firth_penalized_loglik(X: np.ndarray, y: np.ndarray,
                           beta: np.ndarray) -> float:
    """Firth's penalized logistic log-likelihood, ``log L + ½ log det(XᵀWX)``.

    ``W = diag(p(1−p))``. The penalty is Jeffreys' prior, which keeps the
    maximum finite when a design column separates the outcome.
    """
    eta = X @ beta
    p = 1 / (1 + np.exp(-eta))
    _, logdet = np.linalg.slogdet((X.T * (p * (1 - p))) @ X)
    return float(y @ eta - np.logaddexp(0, eta).sum() + logdet / 2)


def firth_logit(
    X: np.ndarray, y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Firth-penalized logistic regression of a 0/1 `y` on design `X`.

    Newton iterations on :func:`firth_penalized_loglik` from zero, each step
    the inverse Fisher information times the modified score
    ``Xᵀ(y − p + h(½ − p))``, with ``h`` the hat-matrix diagonal (Heinze &
    Schemper 2002). A step that lowers the penalized log-likelihood is halved
    up to ``FIRTH_MAX_HALVINGS`` times; iterations stop once the largest
    coefficient step is below ``FIRTH_TOL``.

    Returns
    -------
    tuple or None
        ``(beta, covariance, penalized log-likelihood)``, the covariance the
        inverse Fisher information at ``beta``; ``None`` if `X` is
        rank-deficient or the fit has not converged in ``FIRTH_MAX_ITER``
        iterations.
    """
    if np.linalg.matrix_rank(X) < X.shape[1]:
        return None
    beta = np.zeros(X.shape[1])
    llf = firth_penalized_loglik(X, y, beta)
    for _ in range(FIRTH_MAX_ITER):
        p = 1 / (1 + np.exp(-(X @ beta)))
        weights = p * (1 - p)
        cov = np.linalg.inv((X.T * weights) @ X)
        hat = weights * np.einsum('ij,jk,ik->i', X, cov, X)
        step = cov @ (X.T @ (y - p + hat * (0.5 - p)))
        for _ in range(FIRTH_MAX_HALVINGS):
            candidate_llf = firth_penalized_loglik(X, y, beta + step)
            if candidate_llf >= llf:
                break
            step = step / 2
        beta, llf = beta + step, candidate_llf
        if np.abs(step).max() < FIRTH_TOL:
            p = 1 / (1 + np.exp(-(X @ beta)))
            return beta, np.linalg.inv((X.T * (p * (1 - p))) @ X), llf
    return None


class SubstitutableLogit(SubstitutableModel):
    """:class:`SubstitutableModel` fitted by Firth-penalized logistic
    regression (:func:`firth_logit`), for a 0/1 response.

    ``llf`` is the penalized log-likelihood, so the likelihood ratio of two
    nested fits is twice the penalized gain, and ``rsquared`` is McFadden's
    against the penalized intercept-only fit of the same outcome — the
    denominator every refit shares, since a swap never touches the response.
    """

    def __init__(self, formula: str, data: pd.DataFrame):
        super().__init__(formula, data)
        self._llf_null = firth_logit(np.ones((len(self._y), 1)), self._y)[2]

    def _solve(self, Xm: np.ndarray) -> LogitResult | None:
        fitted = firth_logit(Xm, self._y)
        if fitted is None:
            return None
        beta, cov, llf = fitted
        return LogitResult(
            params=pd.Series(beta, index=self._column_names),
            bse=pd.Series(np.sqrt(np.diag(cov)), index=self._column_names),
            rsquared=1 - llf / self._llf_null,
            llf=llf,
            df_model=float(Xm.shape[1] - self._has_intercept),
            nobs=len(self._y),
        )


def adjusted_r2(r2: float, n_obs: int, n_params: int) -> float:
    """R² penalized for the parameters spent reaching it.

    ``1 − (1−R²)(n−1)/(n−p−1)``, with ``p`` the regressors excluding the
    intercept (statsmodels' ``df_model``). Raises ``ZeroDivisionError`` when the
    model has as many parameters as it has rows.
    """
    return 1 - (1 - r2) * (n_obs - 1) / (n_obs - n_params - 1)


def likelihood_ratio(llf_reference: float, llf_reduced: float) -> float:
    """Likelihood ratio of two nested fits on the same rows.

    ``2 · (log L reference − log L reduced)``, read from each fit's
    log-likelihood so any model family that reports one feeds the same test.
    For least-squares fits (:func:`gaussian_loglik`) it equals
    ``n · log(RSS reduced / RSS reference)``.
    """
    return 2 * (llf_reference - llf_reduced)


def dropone_formulas(
        dropped_terms: dict[str, tuple[str, list[str]]],
) -> dict[str, tuple[str, str]]:
    """The pair of models each drop-one label compares.

    Variable-agnostic string operation: a label's reduced formula is its
    reference with that label's terms taken out, re-rendered in the
    reference's own term order so the two build their shared design columns in
    the same sequence. A model is identified by its formula string, so labels
    naming one reference return the same string and a caller fits it once.

    Parameters
    ----------
    dropped_terms : dict[str, tuple[str, list[str]]]
        Label → (reference formula, the terms removed from it). Placeholders
        (e.g. ``{response}``) are left unfilled — substituting into the
        rendered pair and rendering the substituted formula give the same
        string. A term absent from the reference reduces nothing;
        :func:`iblnm.config.validate_dropped_terms` is what rejects one.

    Returns
    -------
    dict[str, tuple[str, str]]
        Label → ``(reference formula, reduced formula)``.
    """
    return {
        label: (reference,
                f"{reference.split('~')[0].strip()} ~ "
                + ' + '.join(term for term in formula_terms(reference)
                             if term not in dropped))
        for label, (reference, dropped) in dropped_terms.items()
    }


def dropone_delta_r2(r2_by_label: dict, n_obs: int) -> pd.DataFrame:
    """Drop-one ΔR² for one unit, each label differenced off its own reference.

    Pure, in-sample, single-unit counterpart to ``crossval_lmm``'s
    differencing. Each label's ΔR² is the R² its reference gains over its
    reduced model — the dropped terms' unique in-sample contribution to that
    reference.

    Raw ΔR² is biased upward by the parameters the reference spends and the
    reduced model does not: a regressor that explains nothing still raises the
    reference's in-sample R². Differencing the two adjusted R² values instead
    (:func:`adjusted_r2`) charges each model for its own parameter count, so
    ``delta_r2_adj`` is negative where the regressor buys less than its degrees
    of freedom cost.

    The likelihood ratio (:func:`likelihood_ratio`) is the statistic the swap
    test reads; the two ΔR² are the effect sizes reported beside it.

    Parameters
    ----------
    r2_by_label : dict
        Label → ``((r2, n_params, llf), (r2, n_params, llf))``, the label's
        reference model then its reduced model, where ``n_params`` counts
        regressors excluding the intercept and ``llf`` is the log-likelihood.
    n_obs : int
        Rows every model in ``r2_by_label`` was fit on — they share one
        complete-case design, which is what makes their R² comparable.

    Returns
    -------
    pd.DataFrame
        One row per label, columns
        ``predictor, r2, r2_adj, delta_r2, delta_r2_adj, likelihood_ratio``.
        ``r2`` and ``r2_adj`` carry that label's reference model's values; the
        two deltas are the reference's value less the reduced model's. Empty
        frame with those columns for an empty mapping.
    """
    rows = []
    for label, (reference, reduced) in r2_by_label.items():
        r2_ref, n_params_ref, llf_ref = reference
        r2, n_params, llf = reduced
        r2_adj_ref = adjusted_r2(r2_ref, n_obs, n_params_ref)
        rows.append(
            {'predictor': label, 'r2': r2_ref, 'r2_adj': r2_adj_ref,
             'delta_r2': r2_ref - r2,
             'delta_r2_adj': r2_adj_ref - adjusted_r2(r2, n_obs, n_params),
             'likelihood_ratio': likelihood_ratio(llf_ref, llf)})
    return pd.DataFrame(
        rows,
        columns=['predictor', 'r2', 'r2_adj', 'delta_r2', 'delta_r2_adj',
                 'likelihood_ratio'])


def permutation_null_likelihood_ratio(
    focal_df: pd.DataFrame,
    donor_dfs: list[pd.DataFrame],
    formulas: dict[str, tuple[str, str]],
    response_col: str = 'response',
    *,
    rng: np.random.Generator,
    swapped: list[str] | None = None,
    engine: type[SubstitutableModel] = SubstitutableOLS,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Cross-session swap null likelihood ratio for one focal recording-event.

    Variable-agnostic permutation primitive. A label's terms are the ones its
    reduced formula drops. For each donor session and each label, the design
    columns of those terms are rebuilt in the label's reference model with the
    donor's first ``len(focal_df)`` values for the swapped variables and the
    focal values for every other token, categorical dummies included, and the
    reference is refit via ``engine`` instances built once from the
    focal frame — one engine per distinct formula, shared by every label that
    names it. The label's null statistic is the likelihood ratio of that
    swapped reference over the label's reduced model (:func:`likelihood_ratio`),
    and beside it the same pair's ΔR², the swapped reference's ``rsquared``
    less the reduced model's — the effect size a donor's unrelated task
    sequence reaches, on the scale the observed ``delta_r2`` is reported on.
    Every swapped fit runs on all the focal rows, the ones the observed fit
    used, so a donor holding fewer rows than the focal frame cannot cover them
    and is not used. Every column outside the label's terms stays at its real
    focal value, so an interaction's main effects stand and the reduced model
    remains the real baseline. The reduced fit ignores the donor entirely, so
    it is one value per label.

    Parameters
    ----------
    focal_df : pd.DataFrame
        Focal recording-event coded frame (post ``code_predictors``,
        complete-case) carrying ``response_col`` and the predictor columns the
        formulas reference. Row order encodes trial order.
    donor_dfs : list[pd.DataFrame]
        Donor coded frames for the same event, one per donor session, in trial
        order. Only the swapped variables' columns are read, and only from a
        donor at least as long as ``focal_df``.
    formulas : dict[str, tuple[str, str]]
        Maps each label to its ``(reference, reduced)`` formula templates,
        each with a ``{response}`` placeholder (:func:`dropone_formulas`).
        With every token swapped, an interaction term — ``'contrast:side'`` —
        is rebuilt as the product of the donor's constituent columns beside
        the focal mains; that product is near-orthogonal to the retained mains
        where the real product is collinear with them, so an interaction's
        test runs conservative.
    response_col : str
        Response column substituted into every formula template.
    rng : np.random.Generator
        Kept on the signature as the pass's reproducibility contract — the
        caller seeds one generator per session — though nothing here draws
        from it now that the null is the pool itself.
    swapped : list[str], optional
        Variables the donor supplies. Each label swaps the tokens of its terms
        named here and keeps the focal values of the rest — ``['b']`` on a
        ``b:C(c)`` label writes donor ``b`` against the focal contrast dummies.
        ``None`` swaps every token of the label.
    engine : type[SubstitutableModel]
        The model family refit: :class:`SubstitutableOLS` for a continuous
        response, :class:`SubstitutableLogit` for a 0/1 one, whose ratio is
        twice the penalized log-likelihood gain.

    Returns
    -------
    ratios, delta_r2 : dict[str, np.ndarray]
        The scorable-donor likelihood ratios and ΔR² per ``formulas`` key,
        parallel to each other, one entry per donor long enough, in
        ``donor_dfs`` order and nothing resampled. A donor whose swapped
        reference or reduced fit is degenerate (the engine's ``fit`` returns
        ``None``) is skipped for that predictor alone, shortening both of its
        nulls by one. A predictor with no scorable donor gets empty arrays
        (the caller drops such a session).
    """
    engines = {
        formula: engine(formula.format(response=response_col), focal_df)
        for formula in {formula for pair in formulas.values()
                        for formula in pair}
    }

    # A label's terms are the ones its reduced model drops; its donor
    # variables are their tokens, narrowed to `swapped` when one is named.
    label_terms = {
        predictor: [term for term in formula_terms(reference)
                    if term not in formula_terms(reduced)]
        for predictor, (reference, reduced) in formulas.items()
    }
    donor_tokens = {}
    for predictor, terms in label_terms.items():
        tokens = {token for term in terms for token in term.split(':')}
        donor_tokens[predictor] = (tokens if swapped is None
                                   else tokens & set(swapped))

    n_focal = len(focal_df)
    reduced_fits = {predictor: engines[reduced].fit()
                    for predictor, (_, reduced) in formulas.items()}
    null_ratios = {predictor: [] for predictor in formulas}
    null_delta_r2 = {predictor: [] for predictor in formulas}
    for donor_df in donor_dfs:
        if len(donor_df) < n_focal:
            continue
        for predictor, (reference, _) in formulas.items():
            swapped = engines[reference].fit(
                substitution={token: donor_df[token].iloc[:n_focal].to_numpy()
                              for token in donor_tokens[predictor]},
                terms=label_terms[predictor])
            reduced_fit = reduced_fits[predictor]
            if swapped is None or reduced_fit is None:
                continue
            null_ratios[predictor].append(likelihood_ratio(
                swapped.llf, reduced_fit.llf))
            null_delta_r2[predictor].append(
                swapped.rsquared - reduced_fit.rsquared)
    return ({predictor: np.asarray(values, dtype=float)
             for predictor, values in null_ratios.items()},
            {predictor: np.asarray(values, dtype=float)
             for predictor, values in null_delta_r2.items()})


def compute_feature_dispersion(
    df: pd.DataFrame,
    unit_cols: list[str],
    session_col: str,
    feature_col: str,
    value_col: str,
    standardize_by: str | None = None,
) -> pd.DataFrame:
    """Per-unit normalized dispersion of feature values across sessions.

    Variable-agnostic: operates on long-form ``(unit, session, feature, value)``
    rows. Each feature is first z-scored to a common scale so differently-scaled
    features contribute equally; the dispersion is then the root-mean-square,
    over features, of each unit's population variance across its sessions.

    Parameters
    ----------
    df : pd.DataFrame
        Long-form rows; one value per ``(unit, session, feature)``.
    unit_cols : list[str]
        Columns identifying a unit (the grouping the dispersion is computed for).
    session_col : str
        Column whose distinct values are the sessions a unit varies over.
    feature_col : str
        Column naming the feature each value belongs to.
    value_col : str
        Column holding the numeric values.
    standardize_by : str or None
        If given, z-score within each ``(standardize_by, feature_col)`` group so
        scaling is per-cohort; if None, z-score per feature over the whole frame.
        A feature constant within its standardization group has zero spread and
        is mapped to z = 0 (contributing nothing), not NaN.

    Returns
    -------
    pd.DataFrame
        One row per unit, columns ``unit_cols + ['dispersion', 'n_sessions']``.
        ``dispersion`` is ``sqrt(mean over features of the population variance
        (ddof=0) of the z-scored value across the unit's sessions)``;
        ``n_sessions`` is the unit's distinct ``session_col`` count. Z-scoring
        uses the full frame passed in, before any downstream session-count
        filtering.
    """
    group_keys = [feature_col] if standardize_by is None \
        else [standardize_by, feature_col]
    grouped = df.groupby(group_keys)[value_col]
    std = grouped.transform('std', ddof=0)
    z = (df[value_col] - grouped.transform('mean')) / std
    z = z.where(std != 0, 0.0)

    feature_var = z.groupby([df[c] for c in unit_cols + [feature_col]]).var(ddof=0)
    dispersion = feature_var.groupby(level=unit_cols).mean().pow(0.5)
    n_sessions = df.groupby(unit_cols)[session_col].nunique()
    out = pd.DataFrame({'dispersion': dispersion, 'n_sessions': n_sessions})
    return out.reset_index()[unit_cols + ['dispersion', 'n_sessions']]


def compute_marginal_means(lmm_result, factors):
    """Estimated marginal means for a set of factors from an LMM fit.

    For each combination of the listed factors' levels — taken from the values
    present in the fitted design — predicts the fixed-effects mean response
    (± 95% CI), holding every other predictor at its sample mean (0 under the
    deviation/centered coding). One factor yields main-effect EMMs; two yield the
    interaction grid whose non-parallel pattern is the interaction. Builds its
    own design row via the model's patsy design info and predicts, subsuming the
    old ``compute_predictions`` grid. Names no variable: the caller passes which
    factors, and the output carries each factor's coded level (label mapping is
    the plotting layer's job).

    Parameters
    ----------
    lmm_result : LMMResult
    factors : sequence of str
        Predictor columns (as named in the fitted formula) to cross.

    Returns
    -------
    pd.DataFrame
        One row per factor-level combination: a column per factor (its coded
        level value), plus ``predicted``, ``ci_lower``, ``ci_upper``.
    """
    from itertools import product
    from patsy import dmatrix

    result = lmm_result.result
    fe_names = list(result.fe_params.index)
    fe_params = result.fe_params.values
    fe_cov = result.cov_params().loc[fe_names, fe_names].values
    design_info = result.model.data.orig_exog.design_info
    frame = result.model.data.frame

    predictors = [fi.name() for fi in design_info.factor_infos]
    means = {p: float(frame[p].mean()) for p in predictors}
    grids = {f: sorted(frame[f].unique()) for f in factors}

    rows = []
    for combo in product(*(grids[f] for f in factors)):
        row_vals = dict(means)
        row_vals.update(dict(zip(factors, combo)))
        X = np.asarray(dmatrix(design_info, pd.DataFrame([row_vals])))
        pred = float((X @ fe_params)[0])
        se = float(np.sqrt(max((X @ fe_cov @ X.T)[0, 0], 0.0)))
        row = dict(zip(factors, combo))
        row['predicted'] = pred
        row['ci_lower'] = pred - 1.96 * se
        row['ci_upper'] = pred + 1.96 * se
        rows.append(row)

    return pd.DataFrame(rows)


def feature_unique_contribution(response_matrix, labels, subjects,
                                normalize=True, C=None):
    """Measure each feature's unique contribution to decoding accuracy.

    For each feature, refit the full-data model without it and measure the
    drop in balanced accuracy. Uses a fixed C for comparability.

    Parameters
    ----------
    response_matrix : pd.DataFrame
    labels : pd.Series
    subjects : pd.Series
        Not used directly, kept for API consistency with ``decode_target_nm``.
    normalize : bool
        Z-score features before fitting.
    C : float, optional
        Regularization strength. Should be the ``best_C`` from CV tuning.

    Returns
    -------
    pd.DataFrame
        Columns: feature, full_accuracy, reduced_accuracy, delta.
    """
    from sklearn.preprocessing import LabelEncoder

    if C is None:
        # Fall back to CV to determine C
        result = decode_target_nm(response_matrix, labels, subjects,
                                   normalize=normalize)
        C = result['best_C']

    clean = response_matrix.dropna()
    y = labels.loc[clean.index]
    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    full_acc = _fit_full_data(clean.values, y_enc, C, normalize)

    rows = []
    for col in clean.columns:
        reduced_X = clean.drop(columns=[col]).values
        reduced_acc = _fit_full_data(reduced_X, y_enc, C, normalize)
        delta = full_acc - reduced_acc
        rows.append({
            'feature': col,
            'full_accuracy': full_acc,
            'reduced_accuracy': reduced_acc,
            'delta': delta,
        })

    return pd.DataFrame(rows)


# =============================================================================
# Movement Encoding LMM
# =============================================================================


def _centered_r2(lmm_result, df_held, y_centered, ss_tot):
    """Out-of-sample R² for a held-out subject after removing its intercept.

    Builds the held-out design from the fitted model's ``design_info``, predicts
    with the fixed effects only, then centers both the prediction and the
    observed response on the held-out subject's mean — removing the subject's
    own random intercept, which a population fit cannot know. ``y_centered`` is
    the already-mean-centered response and ``ss_tot`` its total sum of squares.
    Shared by the movement and task-model LOSO-CV routines.
    """
    from patsy import dmatrix

    design_info = lmm_result.result.model.data.orig_exog.design_info
    pred = np.asarray(dmatrix(design_info, df_held)) @ lmm_result.result.fe_params.values
    return float(1 - np.sum((y_centered - (pred - np.mean(pred))) ** 2) / ss_tot)


def crossval_lmm(df, formulas, response_col, reference='full',
                 fold_col='subject', min_subjects=3, min_test=5):
    """Out-of-sample ΔR² by leave-one-fold-out cross-validation.

    Formula-agnostic resampling: leave out one ``fold_col`` value at a time, fit
    each model in ``formulas`` on the N−1 training folds, and score the held-out
    fold out of sample with ``_centered_r2`` (which removes the held-out fold's
    own random intercept). The ``reference`` key names the baseline model; every
    other key's ΔR² is the held-out R² the reference gains over that reduced
    model. Subsumes the bespoke ``loso_cv_*`` routines; the caller codes ``df``.

    Parameters
    ----------
    df : pd.DataFrame
        Trial-level data, already coded, with ``response_col`` and ``fold_col``.
    formulas : dict[str, str]
        Name → Wilkinson formula. Must contain the ``reference`` key.
    response_col : str
        Column name for the response magnitude.
    reference : str
        Key in ``formulas`` naming the baseline model each other model's ΔR² is
        measured against.
    fold_col : str
        Column whose unique values define the leave-one-out folds.
    min_subjects : int
        Minimum number of folds required (≥ 3 so training keeps ≥ 2 folds).
    min_test : int
        Minimum held-out trials for a fold to be scored.

    Returns
    -------
    pd.DataFrame
        One row per (``fold``, ``predictor``) for each non-``reference`` formula,
        with columns ``fold, predictor, n_trials, r2, delta_r2``. ``r2`` is the
        held-out reference R²; ``delta_r2`` is ``r2_<reference> − r2_<predictor>``.
        A ``fold == 'aggregate'`` row per predictor holds the across-fold mean
        ``r2``/``delta_r2`` and summed ``n_trials``. Empty frame with those
        columns if fewer than ``min_subjects`` folds or no fold is scorable.
    """
    cols = ['fold', 'predictor', 'n_trials', 'r2', 'delta_r2']
    folds = df[fold_col].unique()
    if len(folds) < min_subjects:
        return pd.DataFrame(columns=cols)

    rows = []
    for fold in folds:
        df_train = df[df[fold_col] != fold]
        df_test = df[df[fold_col] == fold]
        if len(df_test) < min_test or df_train[fold_col].nunique() < 2:
            continue

        fits = {name: fit_lmm(formula, df_train, groups=df_train[fold_col],
                              re_formula='1', reml=False)
                for name, formula in formulas.items()}
        if any(fit is None for fit in fits.values()):
            continue

        y_centered = df_test[response_col].values - df_test[response_col].mean()
        ss_tot = np.sum(y_centered ** 2)
        if ss_tot == 0:
            continue

        r2 = {name: _centered_r2(fit, df_test, y_centered, ss_tot)
              for name, fit in fits.items()}
        rows.extend(
            {'fold': fold, 'predictor': name, 'n_trials': len(df_test),
             'r2': r2[reference], 'delta_r2': r2[reference] - r2[name]}
            for name in formulas if name != reference
        )

    return _aggregate_fold_rows(rows, cols)


def jackknife_lmm(df, formulas, response_col, reference='full',
                  fold_col='subject', min_subjects=3):
    """In-sample-influence ΔR² by leave-one-fold-out jackknife.

    Same fold loop as ``crossval_lmm``, but each fold scores the *training* set
    in sample rather than a held-out fold: leave out one ``fold_col`` value, fit
    each model in ``formulas`` on the N−1 training folds, and read each fit's
    in-sample marginal R² (``variance_explained['marginal']``). The spread of
    the per-fold ΔR² shows whether any single fold drives the reference model's
    advantage. The ``reference`` key names the reference model; every other
    key's ΔR² is the marginal R² the reference gains over that reduced model.

    Parameters
    ----------
    df : pd.DataFrame
        Trial-level data, already coded, with ``response_col`` and ``fold_col``.
    formulas : dict[str, str]
        Name → Wilkinson formula. Must contain the ``reference`` key.
    response_col : str
        Column name for the response magnitude.
    reference : str
        Key in ``formulas`` naming the model each other model's ΔR² is measured
        against.
    fold_col : str
        Column whose unique values define the leave-one-out folds.
    min_subjects : int
        Minimum number of folds required (≥ 3 so training keeps ≥ 2 folds).

    Returns
    -------
    pd.DataFrame
        One row per (``fold``, ``predictor``) for each non-``reference``
        formula, with columns ``fold, predictor, n_trials, r2, delta_r2``.
        ``r2`` is the training-set reference marginal R²; ``delta_r2`` is
        ``r2_<reference> − r2_<predictor>``; ``n_trials`` is the training-set
        size. A ``fold == 'aggregate'`` row per predictor holds the across-fold
        mean ``r2``/``delta_r2`` and summed ``n_trials``. Empty frame with those
        columns if fewer than ``min_subjects`` folds or no fold is scorable.
    """
    cols = ['fold', 'predictor', 'n_trials', 'r2', 'delta_r2']
    folds = df[fold_col].unique()
    if len(folds) < min_subjects:
        return pd.DataFrame(columns=cols)

    rows = []
    for fold in folds:
        df_train = df[df[fold_col] != fold]
        if df_train[fold_col].nunique() < 2:
            continue

        fits = {name: fit_lmm(formula, df_train, groups=df_train[fold_col],
                              re_formula='1', reml=False)
                for name, formula in formulas.items()}
        if any(fit is None for fit in fits.values()):
            continue

        r2 = {name: fit.variance_explained['marginal']
              for name, fit in fits.items()}
        rows.extend(
            {'fold': fold, 'predictor': name, 'n_trials': len(df_train),
             'r2': r2[reference], 'delta_r2': r2[reference] - r2[name]}
            for name in formulas if name != reference
        )

    return _aggregate_fold_rows(rows, cols)


def _aggregate_fold_rows(rows: list, cols: list) -> pd.DataFrame:
    """Append a per-predictor ``aggregate`` row to per-fold resampling rows.

    Shared tail of ``crossval_lmm`` and ``jackknife_lmm``: the aggregate row
    sums ``n_trials`` and averages ``r2``/``delta_r2`` across folds. ``rows`` is
    the list of per-fold dicts; ``cols`` the standard resampling columns. Empty
    frame with ``cols`` if ``rows`` is empty.
    """
    if not rows:
        return pd.DataFrame(columns=cols)

    fold_rows = pd.DataFrame(rows, columns=cols)
    aggregate = (fold_rows.groupby('predictor', sort=False)
                 .agg(n_trials=('n_trials', 'sum'),
                      r2=('r2', 'mean'),
                      delta_r2=('delta_r2', 'mean'))
                 .reset_index())
    aggregate.insert(0, 'fold', 'aggregate')
    return pd.concat([fold_rows, aggregate], ignore_index=True)


def compute_recording_projection(n_analysis_ready, n_total, target_n,
                                 deadline, capacity_per_day, today=None):
    """Compute recording capacity projection per target.

    Parameters
    ----------
    n_analysis_ready : dict
        {target_NM: count} of sessions currently passing all filters.
    n_total : dict
        {target_NM: count} of total sessions recorded per target.
    target_n : int
        Goal number of analysis-ready sessions per target.
    deadline : datetime.date
        Recording deadline.
    capacity_per_day : int
        Total sessions that can be recorded per day across all targets.
    today : datetime.date, optional
        Reference date (defaults to date.today()).

    Returns
    -------
    pd.DataFrame
        One row per target_NM with projection columns.
    """
    from datetime import date as _date
    if today is None:
        today = _date.today()

    days_available = (deadline - today).days

    rows = []
    for target in n_analysis_ready:
        ready = n_analysis_ready[target]
        total = n_total[target]

        if total == 0:
            yield_rate = np.nan
        else:
            yield_rate = ready / total

        shortfall = max(0, target_n - ready)

        if shortfall == 0:
            effective = 0
            rec_days = 0.0
        elif yield_rate == 0:
            effective = np.inf
            rec_days = np.inf
        elif np.isnan(yield_rate):
            effective = np.nan
            rec_days = np.nan
        else:
            effective = int(np.ceil(shortfall / yield_rate))
            rec_days = 0.0  # computed below from totals

        rows.append({
            'target_NM': target,
            'n_analysis_ready': ready,
            'n_total': total,
            'yield_rate': yield_rate,
            'shortfall': shortfall,
            'effective_sessions_needed': effective,
            'recording_days_needed': rec_days,
            'days_available': days_available,
        })

    df = pd.DataFrame(rows)

    # Recording days: total effective sessions across all targets / capacity
    total_effective = df['effective_sessions_needed'].replace([np.inf], np.nan).sum()
    if np.isfinite(total_effective) and total_effective > 0:
        # Distribute days proportionally to each target's share
        finite_mask = np.isfinite(df['effective_sessions_needed'])
        finite_sum = df.loc[finite_mask, 'effective_sessions_needed'].sum()
        if finite_sum > 0:
            df.loc[finite_mask, 'recording_days_needed'] = (
                df.loc[finite_mask, 'effective_sessions_needed'] / capacity_per_day
            ).apply(np.ceil)

    # Restore inf for zero-yield targets
    df.loc[df['yield_rate'] == 0, 'recording_days_needed'] = np.inf

    return df


def anova_rm(
    df: pd.DataFrame,
    depvar: str,
    subject: str,
    within: list[str],
) -> pd.DataFrame:
    """Repeated-measures ANOVA on the balanced subset of a pre-aggregated frame.

    Subjects missing any condition cell are dropped, since a repeated-measures
    test needs every subject in every cell. What remains is balanced by
    construction and is fitted with ``AnovaRM``; the counts retained and dropped
    ride on the returned table so an excluded subject is visible in the output.

    Parameters
    ----------
    df : pd.DataFrame
        One row per subject x condition cell. Must contain ``depvar``,
        ``subject``, and every column listed in ``within``.
    depvar : str
        Column name of the dependent variable.
    subject : str
        Column name identifying subjects.
    within : list of str
        Within-subject factor column names. All treated as categorical.

    Returns
    -------
    pd.DataFrame
        ANOVA table with columns Source, F, Num DF, Den DF, Pr(>F), plus
        ``n_subjects`` (fitted) and ``n_subjects_dropped`` (incomplete),
        constant down the table.

    Raises
    ------
    ValueError
        If fewer than two subjects hold every cell. Callers guard on their own
        subject minimum before calling, so this means the guard and the balance
        requirement disagree.
    """
    from statsmodels.stats.anova import AnovaRM

    df = df.copy()
    for col in within:
        df[col] = df[col].astype(str)

    # A subject is complete when it holds one row in every condition cell
    n_cells = df.groupby(within).ngroups
    cells_per_subject = df.groupby(subject)[within[0]].count()
    complete = cells_per_subject.index[cells_per_subject == n_cells]
    n_dropped = len(cells_per_subject) - len(complete)
    if len(complete) < 2:
        raise ValueError(
            f"Need at least 2 subjects holding all {n_cells} cells, got "
            f"{len(complete)} of {len(cells_per_subject)}"
        )

    aov = AnovaRM(df[df[subject].isin(complete)], depvar, subject,
                  within=within).fit()
    result = aov.anova_table.reset_index()
    result = result.rename(columns={
        result.columns[0]: 'Source',
        'F Value': 'F',
        'Pr > F': 'Pr(>F)',
    })
    result['n_subjects'] = len(complete)
    result['n_subjects_dropped'] = n_dropped
    return result


def kruskal_wallis_groups(df, group_col, value_col):
    """Kruskal-Wallis H-test across groups defined by a categorical column.

    Parameters
    ----------
    df : pd.DataFrame
        Data with at least ``group_col`` and ``value_col``.
    group_col : str
        Column defining groups.
    value_col : str
        Column with the numeric values to compare.

    Returns
    -------
    H : float
        Kruskal-Wallis H statistic (NaN if fewer than 2 non-empty groups).
    p : float
        p-value (NaN if fewer than 2 non-empty groups).
    groups : dict[str, np.ndarray]
        Mapping of group name to array of non-NaN values.
    """
    from scipy.stats import kruskal

    groups = {}
    for name, sub in df.groupby(group_col):
        vals = sub[value_col].dropna().values
        if len(vals) > 0:
            groups[name] = vals

    if len(groups) < 2:
        return np.nan, np.nan, groups

    H, p = kruskal(*groups.values())
    return H, p, groups


def pairwise_mannwhitney(groups, correction='bonferroni'):
    """Pairwise Mann-Whitney U tests with multiple-comparison correction.

    Parameters
    ----------
    groups : dict[str, np.ndarray]
        Mapping of group name to array of values (from kruskal_wallis_groups).
    correction : str
        Correction method. Only 'bonferroni' is supported.

    Returns
    -------
    list of (group_a, group_b, U_statistic, p_corrected)
    """
    from itertools import combinations
    from scipy.stats import mannwhitneyu

    names = list(groups.keys())
    pairs = list(combinations(names, 2))
    n_comparisons = len(pairs)

    results = []
    for a, b in pairs:
        U, p_raw = mannwhitneyu(groups[a], groups[b], alternative='two-sided')
        p_corr = min(p_raw * n_comparisons, 1.0)
        results.append((a, b, U, p_corr))

    return results


# --- FIR encoding-model design primitives ---


def make_time_grid(t_start: float, t_stop: float, dt: float) -> np.ndarray:
    """Build a uniform model time grid spanning [t_start, t_stop)."""
    return np.arange(t_start, t_stop, dt)


def make_lags(n_lags: int) -> np.ndarray:
    """Integer sample lags centred on zero (lag 0 == event onset)."""
    return np.arange(n_lags) - n_lags // 2


def times_to_indices(
    times: np.ndarray, tvec: np.ndarray, clip: bool = False
) -> np.ndarray:
    """Map times to the nearest sample indices on the uniform grid `tvec`.

    Parameters
    ----------
    times : np.ndarray
        Event/query times in seconds.
    tvec : np.ndarray
        Uniform model time grid.
    clip : bool
        If True, clamp indices to [0, len(tvec)] for use as slice bounds; if
        False, return raw indices (caller masks out-of-range).

    Returns
    -------
    np.ndarray
        Integer indices, one per input time.
    """
    # robust grid spacing (averages out arange float accumulation)
    dt = (tvec[-1] - tvec[0]) / (tvec.size - 1)
    indices = np.round((times - tvec[0]) / dt).astype(int)
    if clip:
        indices = np.clip(indices, 0, tvec.size)
    return indices


def make_event_regressor(
    event_times: np.ndarray, tvec: np.ndarray, heights: np.ndarray | None = None
) -> np.ndarray:
    """Event regressor: per-event height at the nearest grid sample.

    Parameters
    ----------
    event_times : np.ndarray
        Event timestamps in seconds.
    tvec : np.ndarray
        Uniform model time grid.
    heights : np.ndarray, optional
        Per-event values placed at each event sample (parametric modulator). Must
        align with `event_times`. Defaults to unit height (binary train).

    Returns
    -------
    np.ndarray
        1-D regressor on `tvec`; events outside the grid are dropped.
    """
    indices = times_to_indices(event_times, tvec)
    # keep only events falling inside the grid
    valid = (indices >= 0) & (indices < tvec.size)
    regressor = np.zeros(tvec.size)
    regressor[indices[valid]] = 1.0 if heights is None else np.asarray(heights)[valid]
    return regressor


def lag_expand(regressor: np.ndarray, lags: np.ndarray) -> np.ndarray:
    """Build lagged copies of a regressor, one column per lag.

    Convention: column ``j`` is `regressor` shifted by ``lags[j]`` samples
    (zero-padded, no wrap), so a positive lag shifts the event's contribution
    later in time. A fitted positive-lag coefficient is therefore the signal's
    post-event response (lag 0 == event onset).

    Parameters
    ----------
    regressor : np.ndarray
        1-D regressor on the model grid.
    lags : np.ndarray
        Integer sample lags, e.g. ``arange(-25, 25)``.

    Returns
    -------
    np.ndarray
        Matrix of shape ``(len(regressor), len(lags))``.
    """
    def shift(array: np.ndarray, n: int) -> np.ndarray:
        """Shift `array` by `n` samples, zero-filling vacated entries (no wrap)."""
        out = np.zeros_like(array)
        if n > 0:
            out[n:] = array[:-n]
        elif n < 0:
            out[:n] = array[-n:]
        else:
            out[:] = array
        return out

    return np.stack([shift(regressor, int(lag)) for lag in lags], axis=1)


def raised_cosine_basis(
    n_basis: int, rcos_duration: float, rcos_nloffset: float, dt: float
) -> np.ndarray:
    """Build a causal log-raised-cosine "bump" basis.

    Reproduces the brain-wide-map basis (``neurencoding.utils.nonlinear_rcos``):
    time is log-warped so bumps are dense just after the event and sparse later.
    The basis spans ``[0, rcos_duration]`` after the event.

    Parameters
    ----------
    n_basis : int
        Number of bumps (basis columns).
    rcos_duration : float
        Kernel window in seconds.
    rcos_nloffset : float
        Log-warp offset in seconds (must be > 0); smaller packs more bumps near
        the event.
    dt : float
        Time-grid resolution in seconds.

    Returns
    -------
    np.ndarray
        ``(n_kernel, n_basis)`` basis, ``n_kernel = ceil(rcos_duration / dt)``.
    """
    if rcos_nloffset <= 0:
        raise ValueError("rcos_nloffset must be positive and nonzero")

    def n_bins(seconds: float) -> int:
        """Number of grid bins spanning `seconds` (BWM binfun)."""
        return int(np.ceil(seconds / dt))

    def log_warp(x: np.ndarray) -> np.ndarray:
        """Log time-warp (small epsilon keeps log(0) finite)."""
        return np.log(x + 1e-20)

    def bump(x: np.ndarray, center: np.ndarray, spacing: float) -> np.ndarray:
        """Raised-cosine bump, clamped to one period and scaled to [0, 1]."""
        inner = np.clip(np.pi * (x - center) / (2 * spacing), -np.pi, np.pi)
        return (np.cos(inner) + 1) / 2

    # bump centres in log-warped time (after Pillow; neurencoding.nonlinear_rcos)
    n_kernel = n_bins(rcos_duration)
    offset_bins = n_bins(rcos_nloffset)
    y_range = log_warp(np.array([0, n_kernel]) + offset_bins)
    spacing = (y_range[1] - y_range[0]) / (n_basis - 1)
    centers = y_range[0] + spacing * np.arange(n_basis)
    sample = log_warp(np.arange(n_kernel) + offset_bins)
    return bump(sample[:, None], centers[None, :], spacing)


def raised_cosine_expand(
    regressor: np.ndarray,
    tvec: np.ndarray,
    n_basis: int,
    rcos_duration: float,
    rcos_nloffset: float,
) -> np.ndarray:
    """Expand an event impulse train onto a log-raised-cosine kernel basis.

    Returns one column per bump (the impulse train convolved with each basis
    function). Fitted coefficients weight the bumps, and the kernel is their
    weighted sum. See `raised_cosine_basis` for the basis itself.

    Parameters
    ----------
    regressor : np.ndarray
        1-D binary event regressor on the grid (length ``len(tvec)``).
    tvec : np.ndarray
        Uniform model time grid; supplies grid resolution ``dt`` and length.
    n_basis : int
        Number of raised-cosine bumps.
    rcos_duration : float
        Post-event kernel window in seconds.
    rcos_nloffset : float
        Log-warp offset in seconds.

    Returns
    -------
    np.ndarray
        ``(len(tvec), n_basis)`` block on the grid.
    """
    dt = (tvec[-1] - tvec[0]) / (tvec.size - 1)
    basis = raised_cosine_basis(n_basis, rcos_duration, rcos_nloffset, dt)
    # convolve the impulse train with each bump, truncate to the grid length
    return np.stack(
        [np.convolve(regressor, basis[:, j])[: tvec.size] for j in range(n_basis)],
        axis=1,
    )


def make_trial_constant(
    trials: pd.DataFrame, column: str, tvec: np.ndarray
) -> np.ndarray:
    """Step (tonic) regressor: `column` held constant across each trial interval.

    Each trial's value of `column` fills the grid samples spanning its
    ``[intervals_0, intervals_1]`` interval; samples outside every interval
    stay zero.

    Parameters
    ----------
    trials : pd.DataFrame
        Trials table with ``intervals_0``/``intervals_1`` interval bounds (s).
    column : str
        Trial column whose value fills each interval.
    tvec : np.ndarray
        Uniform model time grid.

    Returns
    -------
    np.ndarray
        1-D step regressor on `tvec`.
    """
    values = np.zeros(tvec.size)
    for _, row in trials.iterrows():
        start, stop = times_to_indices(
            np.array([row["intervals_0"], row["intervals_1"]]), tvec, clip=True
        )
        values[start:stop] = row[column]
    return values


def build_design_matrix(
    blocks: dict[str, np.ndarray],
) -> tuple[np.ndarray, dict[str, slice]]:
    """Concatenate named regressor blocks; return the matrix and a span map.

    Block insertion order sets column order; the returned slices let callers
    retrieve any block's coefficients by name.

    Parameters
    ----------
    blocks : dict[str, np.ndarray]
        Ordered ``name -> block`` mapping. A 1-D block is promoted to a single
        column; a 2-D block contributes its columns as-is. All blocks must share
        the same number of rows.

    Returns
    -------
    tuple[np.ndarray, dict[str, slice]]
        The column-wise concatenation in insertion order, and a
        ``name -> slice`` map giving each block's column span in the matrix.
    """
    matrix, slices, start = [], {}, 0
    for name, block in blocks.items():
        columns = block[:, None] if block.ndim == 1 else block
        slices[name] = slice(start, start + columns.shape[1])
        matrix.append(columns)
        start += columns.shape[1]
    return np.concatenate(matrix, axis=1), slices


def interpolate_to_grid(
    series: pd.Series | pd.DataFrame, tvec: np.ndarray, kind: str = "quadratic"
) -> np.ndarray:
    """Resample a time-indexed series onto the model grid `tvec`.

    Unlike `resample_signal`, which builds its own PCHIP grid, this places an
    externally supplied series onto a caller-given grid and NaN-pads samples
    outside the source's time support.

    Parameters
    ----------
    series : pd.Series | pd.DataFrame
        Source values indexed by time (s). A frame interpolates each column.
    tvec : np.ndarray
        Uniform model time grid.
    kind : str
        scipy `interp1d` interpolation kind.

    Returns
    -------
    np.ndarray
        Values on `tvec`: 1-D for a Series, ``(len(tvec), n_columns)`` for a
        frame. Samples outside the source support are NaN.
    """
    from scipy.interpolate import interp1d

    interpolator = interp1d(
        series.index.values,
        series.values,
        kind=kind,
        axis=0,
        bounds_error=False,
        fill_value=np.nan,
    )
    return interpolator(tvec)


def build_continuous_block(
    series: pd.Series, tvec: np.ndarray, lags: np.ndarray | None = None
) -> np.ndarray:
    """Resample a continuous session signal onto the model grid, optionally lagged.

    Parameters
    ----------
    series : pd.Series
        Continuous signal indexed by time (s), e.g. wheel velocity or pose speed.
    tvec : np.ndarray
        Uniform model time grid to resample onto.
    lags : np.ndarray | None
        Integer sample lags. ``None`` (default) returns the resampled signal
        unlagged; otherwise the resampled signal is lag-expanded, one column per
        lag (see `lag_expand`).

    Returns
    -------
    np.ndarray
        1-D of length ``len(tvec)`` when ``lags is None``; otherwise
        ``(len(tvec), len(lags))``.
    """
    resampled = interpolate_to_grid(series, tvec)
    if lags is None:
        return resampled
    return lag_expand(resampled, lags)


def deviation_code(labels: np.ndarray, positive: str) -> np.ndarray:
    """Deviation-code a 2-level categorical to ±0.5.

    Returns +0.5 where ``labels == positive`` and −0.5 elsewhere, so a fitted
    coefficient reads as the contrast between the two levels (the script uses
    this for ``side``/``choice`` relative to the recording hemisphere).

    Parameters
    ----------
    labels : np.ndarray
        Per-event categorical labels.
    positive : str
        Label assigned the +0.5 code.

    Returns
    -------
    np.ndarray
        Float array of ±0.5, same length as `labels`.
    """
    return np.where(np.asarray(labels) == positive, 0.5, -0.5)


def build_event_blocks(
    event_times: np.ndarray,
    tvec: np.ndarray,
    expander: Callable[[np.ndarray], np.ndarray],
    modulators: dict[str, np.ndarray] | None = None,
    interactions: list[tuple[str, ...]] | None = None,
    split: pd.Series | None = None,
    name: str = "",
) -> dict[str, np.ndarray]:
    """Build the kernel blocks for one event term.

    Emits a baseline block (unit-height event train) plus one block per
    modulator and one per interaction, each the event train scaled by per-event
    heights and passed through `expander`. With `split`, the whole block set is
    replicated once per categorical level, each group's blocks firing only at
    that group's events. Stays variable-agnostic: heights arrive already coded
    (continuous mean-centered, categorical deviation-coded ±0.5 by the caller).

    Parameters
    ----------
    event_times : np.ndarray
        Event timestamps in seconds.
    tvec : np.ndarray
        Uniform model time grid.
    expander : Callable[[np.ndarray], np.ndarray]
        Basis expansion applied to a 1-D event train, returning a 2-D block
        (e.g. FIR `lag_expand` or `raised_cosine_expand` with bound parameters).
    modulators : dict[str, np.ndarray], optional
        Maps modulator name to its per-event height array (aligned with
        `event_times`).
    interactions : list[tuple[str, ...]], optional
        Each tuple names modulators whose elementwise product forms an
        interaction block, named by joining the modulator names with ``:``.
    split : pd.Series, optional
        Per-event categorical labels (aligned with `event_times`); its `.name`
        labels the split column. When given, the block set repeats per level.
    name : str
        Event-term prefix for block names.

    Returns
    -------
    dict[str, np.ndarray]
        Ordered ``block name -> (len(tvec), n_basis)`` mapping. Names are
        ``f'{name}|baseline'``, ``f'{name}|{mod}'``, ``f'{name}|{a}:{b}'``; split
        levels prefix the level as ``f'{name}|{split.name}={level}|...'``.
    """
    modulators = modulators or {}
    interactions = interactions or []
    event_times = np.asarray(event_times)

    def group_blocks(mask: np.ndarray, prefix: str) -> dict[str, np.ndarray]:
        """Build the baseline + modulator + interaction blocks for one group."""
        times = event_times[mask]
        blocks = {f"{prefix}|baseline": expander(make_event_regressor(times, tvec))}
        for mod_name, heights in modulators.items():
            block = expander(make_event_regressor(times, tvec, np.asarray(heights)[mask]))
            blocks[f"{prefix}|{mod_name}"] = block
        for terms in interactions:
            product = np.prod([np.asarray(modulators[m]) for m in terms], axis=0)
            block = expander(make_event_regressor(times, tvec, product[mask]))
            blocks[f"{prefix}|{':'.join(terms)}"] = block
        return blocks

    if split is None:
        return group_blocks(np.ones(event_times.size, dtype=bool), name)

    labels = np.asarray(split)
    blocks = {}
    for level in np.unique(labels):
        blocks.update(group_blocks(labels == level, f"{name}|{split.name}={level}"))
    return blocks


@dataclass
class EncodingFit:
    """Result of fitting the ridge encoding model to one session.

    Attributes
    ----------
    tvec : np.ndarray
        Full model time grid (the target's time axis), length n_grid.
    valid : np.ndarray
        Boolean mask over `tvec` of grid samples kept (no NaN in design/target).
    design : np.ndarray
        Z-scored design matrix over the valid rows, shape (n_valid, n_features).
    target : np.ndarray
        Measured signal over the valid rows, shape (n_valid, 1).
    prediction : np.ndarray
        Model prediction over the valid rows, shape (n_valid, 1).
    coefficients : np.ndarray
        Fitted ridge coefficients in z-scored design space, shape
        (n_features, 1). Divide by `scaler.scale_` to back-transform to raw
        signal units (see `get_kernel` / `kernels_to_frame`).
    intercept : np.ndarray
        Fitted ridge intercept.
    slices : dict[str, slice]
        Block name -> column span in `design`.
    scaler : StandardScaler
        Fitted scaler that z-scored the design; its per-column `scale_`
        back-transforms coefficients to raw signal units.
    r2 : float
        In-sample coefficient of determination.
    alpha : float
        Ridge regularisation strength selected by K-fold tuning.
    label : str
        Session label for plots.
    """

    tvec: np.ndarray
    valid: np.ndarray
    design: np.ndarray
    target: np.ndarray
    prediction: np.ndarray
    coefficients: np.ndarray
    intercept: np.ndarray
    slices: dict[str, slice]
    scaler: "StandardScaler"  # noqa: F821 (sklearn imported lazily)
    r2: float
    alpha: float
    label: str = ""

    def get_kernel(self, name: str) -> np.ndarray:
        """Back-transformed coefficients for one block, in raw signal units.

        For the FIR basis these are the kernel itself (one value per lag); for
        the raised-cosine basis they are basis weights. Dividing by the scaler's
        per-column scale undoes the z-scoring applied before the fit.
        """
        span = self.slices[name]
        return self.coefficients[span].flatten() / self.scaler.scale_[span]

    def kernels_to_frame(self) -> pd.DataFrame:
        """Tidy long table of back-transformed kernel coefficients.

        Event blocks (names containing ``'|'``, built by `build_event_blocks`)
        emit one row per lag; continuous/tonic blocks emit a single scalar-coef
        row with NaN ``level``/``lag``/``time``.

        Returns
        -------
        pd.DataFrame
            Columns ``term, level, modulator, lag, time, coef``. ``term``,
            ``level`` and ``modulator`` are parsed from the block name
            (``term|modulator`` or ``term|split=level|modulator``); ``coef`` is
            back-transformed to raw signal units; ``time = lag * dt`` with ``dt``
            read from `tvec`.
        """
        dt = self.tvec[1] - self.tvec[0]
        rows = []
        for name in self.slices:
            coefs = self.get_kernel(name)
            if "|" in name:
                parts = name.split("|")
                level = parts[1].split("=", 1)[1] if len(parts) == 3 else np.nan
                rows += [
                    {"term": parts[0], "level": level, "modulator": parts[-1],
                     "lag": lag, "time": lag * dt, "coef": coef}
                    for lag, coef in enumerate(coefs)
                ]
            else:
                rows.append(
                    {"term": name, "level": np.nan, "modulator": np.nan,
                     "lag": np.nan, "time": np.nan, "coef": coefs[0]}
                )
        return pd.DataFrame(
            rows, columns=["term", "level", "modulator", "lag", "time", "coef"]
        )


def ridge_r2(
    design: np.ndarray, target: np.ndarray, alpha: float, cv: int = None
) -> float:
    """R² of a ridge fit of `target` on `design`, in-sample or cross-validated.

    With ``cv=None`` the model is fit and scored on the same rows (in-sample
    R²). With an integer ``cv`` the score is the pooled out-of-fold R²: each
    fold's held-out predictions are concatenated and scored jointly (one R²
    over all samples), rather than averaging per-fold R². KFold runs without
    shuffling, so folds are contiguous in time.

    Parameters
    ----------
    design : np.ndarray
        Design matrix, shape (n, n_features).
    target : np.ndarray
        Target signal, shape (n, 1).
    alpha : float
        Ridge regularisation strength.
    cv : int, optional
        Number of contiguous KFold splits; ``None`` (default) scores in sample.

    Returns
    -------
    float
        Coefficient of determination.
    """
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import KFold, cross_val_predict
    from sklearn.metrics import r2_score

    if cv is None:
        model = Ridge(alpha=alpha).fit(design, target)
        predictions = design @ model.coef_.T + model.intercept_
    else:
        predictions = cross_val_predict(
            Ridge(alpha=alpha), design, target, cv=KFold(cv))
    return r2_score(target, predictions)


def fit_encoding_model(
    design: np.ndarray,
    target: pd.Series,
    slices: dict[str, slice],
    alphas,
    cv: int,
    label: str = "",
) -> EncodingFit:
    """Fit ridge regression of `target` on a prebuilt `design`, tuning alpha.

    Builds nothing — assemble `design`/`slices` with the block helpers plus
    `build_design_matrix`. Predictors are z-scored before fitting so ridge
    penalises columns of different native scales fairly; the fitted scaler is
    stored so coefficients back-transform to raw units. Rows with NaNs
    (interpolation edges / missing support) in design or target are dropped.
    Alpha is tuned over `alphas` by contiguous K-fold, picking the value with
    the best pooled out-of-fold R².

    Parameters
    ----------
    design : np.ndarray
        Design matrix, rows aligned to `target`'s time grid.
    target : pd.Series
        Measured signal indexed by time (s); its index sets `tvec`.
    slices : dict[str, slice]
        Block name -> column span in `design`.
    alphas : sequence of float
        Ridge alpha grid to search.
    cv : int
        Number of contiguous KFold splits for alpha selection.
    label : str
        Session label for plots.

    Returns
    -------
    EncodingFit
        Fitted model over the valid rows, with selected alpha and in-sample R².
    """
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import r2_score

    tvec = target.index.values
    y = target.values[:, None]
    valid = ~np.isnan(design).any(axis=1) & ~np.isnan(y).any(axis=1)
    y_valid = y[valid]

    scaler = StandardScaler().fit(design[valid])
    design_scaled = scaler.transform(design[valid])

    alpha = max(alphas, key=lambda a: ridge_r2(design_scaled, y_valid, a, cv))
    model = Ridge(alpha=alpha).fit(design_scaled, y_valid)

    coefficients = model.coef_.T
    prediction = design_scaled @ coefficients + model.intercept_
    return EncodingFit(
        tvec=tvec,
        valid=valid,
        design=design_scaled,
        target=y_valid,
        prediction=prediction,
        coefficients=coefficients,
        intercept=model.intercept_,
        slices=slices,
        scaler=scaler,
        r2=r2_score(y_valid, prediction),
        alpha=alpha,
        label=label,
    )


def state_dwell_times(states, reset_labels=None):
    """Run-lengths of a state sequence, reset at grouping boundaries.

    A run is a maximal constant stretch of ``states``. A run never spans two
    different ``reset_labels`` values even when the state label is unchanged, so
    passing per-trial eids as ``reset_labels`` yields per-eid dwell times.

    Variable-agnostic: no state or eid names are baked in.

    Parameters
    ----------
    states : 1-D array-like
        State label per element (e.g. per-trial ``map_state``), in order.
    reset_labels : 1-D array-like or None
        Equal-length grouping label (e.g. eid). A change in value forces a run
        boundary regardless of the state label. If None, no boundaries are
        imposed beyond state changes.

    Returns
    -------
    pd.DataFrame
        One row per run, columns ``['state', 'length']``, in order of
        occurrence. ``length`` is the run's element count (trial units).
    """
    states = np.asarray(states)
    if len(states) == 0:
        return pd.DataFrame({'state': [], 'length': []})
    reset_labels = np.zeros(len(states)) if reset_labels is None \
        else np.asarray(reset_labels)

    new_run = np.empty(len(states), dtype=bool)
    new_run[0] = True
    new_run[1:] = (states[1:] != states[:-1]) | (reset_labels[1:] != reset_labels[:-1])
    run_id = np.cumsum(new_run)

    runs = pd.DataFrame({'state': states, 'run': run_id})
    dwell = runs.groupby('run', sort=True).agg(
        state=('state', 'first'), length=('state', 'size'))
    return dwell.reset_index(drop=True)


def normalized_outcome_difference(
    frame: pd.DataFrame,
    value: str,
    group_cols: list[str],
    outcome_col: str,
    positive,
    negative,
    min_trials: int,
) -> pd.DataFrame:
    """Per-cell difference between two outcomes, in units of the cell's SD.

    Within each ``group_cols`` cell, the mean of ``value`` over the rows whose
    ``outcome_col`` is ``negative`` is subtracted from the mean over the rows
    whose outcome is ``positive``, and the difference is divided by the standard
    deviation (``ddof=1``) of ``value`` over every row of the cell — both
    outcomes pooled, so the scale is the cell's own variability rather than a
    within-outcome one, which a cell with constant values per outcome would put
    at zero.

    NaN values are excluded from the means, the SD and the occupancy counts, so
    a row carrying no measurement neither shifts a mean nor helps a cell reach
    ``min_trials``.

    Variable-agnostic: no outcome coding, measure name or grouping is baked in.

    Parameters
    ----------
    frame : pandas.DataFrame
        Rows to reduce, carrying ``group_cols``, ``value`` and ``outcome_col``.
    value : str
        Column reduced; the result names its column the same.
    group_cols : list of str
        Columns defining a cell (e.g. session x state).
    outcome_col : str
        Column holding the two outcomes compared.
    positive, negative : hashable
        The ``outcome_col`` values whose means are differenced, in that order.
    min_trials : int
        Non-NaN rows each outcome must reach for the cell to be returned.

    Returns
    -------
    pandas.DataFrame
        Columns ``[*group_cols, value]``, one row per surviving cell. Cells
        short of ``min_trials`` in either outcome are absent, as is a cell whose
        outcome is missing entirely.
    """
    measured = frame[frame[value].notna()]
    per_outcome = measured.groupby([*group_cols, outcome_col])[value].agg(
        ['mean', 'size']).unstack(outcome_col)
    cell = measured.groupby(group_cols)[value].std(ddof=1)
    keep = (per_outcome['size'].reindex(columns=[positive, negative])
            >= min_trials).all(axis=1)
    # Reindexed so an outcome no row carries is NaN rather than a KeyError.
    means = per_outcome['mean'].reindex(columns=[positive, negative])
    difference = (means[positive] - means[negative]) / cell
    return (difference[keep].dropna().rename(value)
            .reset_index())


def align_traces_at_transitions(
    values: np.ndarray, transition_idx, window: int
) -> np.ndarray:
    """Slice fixed windows around transition rows.

    For each index in ``transition_idx``, extract the rows
    ``[idx - window, idx + window]`` (width ``2 * window + 1``) from ``values``.
    Rows falling outside ``[0, len(values))`` at a sequence edge are NaN-padded,
    so every window keeps the same width and stays centered on its index.

    Variable-agnostic: no state, eid, or transition-type names are baked in; the
    caller supplies already-detected transition indices.

    Parameters
    ----------
    values : array-like, shape (n, ...)
        Per-row values to slice, ordered along the first axis (e.g. per-trial
        state posteriors, trials x states). Trailing axes are preserved.
    transition_idx : sequence of int
        Row indices to center windows on.
    window : int
        Half-window in rows; each window spans ``2 * window + 1`` rows.

    Returns
    -------
    windows : np.ndarray, shape (len(transition_idx), 2*window+1, ...)
        Stacked per-transition windows, NaN where a row is off the edge.
    """
    values = np.asarray(values, dtype=float)
    n = len(values)
    width = 2 * window + 1
    windows = np.full((len(transition_idx), width) + values.shape[1:], np.nan)
    for i, idx in enumerate(transition_idx):
        src_lo, src_hi = max(idx - window, 0), min(idx + window + 1, n)
        dst_lo = src_lo - (idx - window)
        windows[i, dst_lo:dst_lo + (src_hi - src_lo)] = values[src_lo:src_hi]
    return windows


def transition_delta_stats(
    windows: np.ndarray, baseline: int | None
) -> dict[str, np.ndarray]:
    """Express each window as a change from its own pre-transition baseline.

    Every window is zeroed on the mean of the ``baseline`` positions immediately
    before its centre (``slice(width // 2 - baseline, width // 2)``, i.e. lags
    ``-baseline … -1``), then the deltas are averaged across windows; with
    ``baseline=None`` the windows are averaged as they are. All-NaN
    baseline slices are expected — a window whose baseline positions are all NaN
    contributes NaN everywhere and drops out of both reductions — so the
    ``RuntimeWarning`` numpy raises for them is suppressed here.

    Variable-agnostic: the trailing axis carries whatever the caller sliced
    (state posteriors, NM measures); no column meanings are baked in.

    Parameters
    ----------
    windows : np.ndarray, shape (n_transitions, width, n_cols)
        Transition-centered windows already pooled across sessions by the
        caller, NaN where a position fell off a sequence edge.
    baseline : int or None
        Number of pre-transition positions averaged as each window's own zero;
        ``None`` leaves the windows unzeroed.

    Returns
    -------
    dict of str to np.ndarray
        ``{'mean': arr, 'sem': arr}``, each of shape ``(width, n_cols)``. The
        SEM divides by the per-position count of non-NaN deltas, so it is NaN
        where only one window contributes.
    """
    width = windows.shape[1]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=RuntimeWarning)
        delta = windows if baseline is None else windows - np.nanmean(
            windows[:, width // 2 - baseline:width // 2], axis=1, keepdims=True)
        n_valid = np.sum(~np.isnan(delta), axis=0)
        return {'mean': np.nanmean(delta, axis=0),
                'sem': np.nanstd(delta, axis=0, ddof=1) / np.sqrt(n_valid)}


def transition_traces(
    frame: pd.DataFrame,
    value_cols: list[str],
    groups: dict[Hashable, Callable[[pd.DataFrame], np.ndarray]],
    window: int,
    baseline: int | None = None,
    unit_col: str = 'eid',
) -> dict[Hashable, dict[str, np.ndarray]]:
    """Traces (mean + SEM) around each group's transitions, pooled over units.

    Slices ``±window`` rows of ``value_cols`` around every transition each
    group's indexer reports, pooling windows across the units of ``frame``,
    then averages across transitions with the standard error of that mean
    (:func:`transition_delta_stats`).

    Detection is per unit, so no transition is ever found across a unit
    boundary. Rows are used in the order they appear in ``frame``; the caller
    restricts which rows are present before calling.

    Parameters
    ----------
    frame : pandas.DataFrame
        Rows in order within each unit, carrying ``unit_col``, ``value_cols``
        and whatever columns the indexers read.
    value_cols : list of str
        Columns sliced into windows; they become the trailing axis of the
        result.
    groups : dict of hashable to callable
        Group label -> a function taking one unit's sub-frame and returning the
        positional row indices of that group's transitions within it.
    window : int
        Half-window in rows around each transition.
    baseline : int or None
        Number of pre-transition rows averaged as each window's own zero, so
        the traces are changes from it; ``None`` keeps the raw values.
    unit_col : str
        Column naming the sequences transitions are detected within.

    Returns
    -------
    dict of hashable to dict of str to numpy.ndarray
        ``{group_label: {'mean': arr, 'sem': arr}}`` with each ``arr`` of shape
        ``(2*window+1, len(value_cols))``; group labels with no transition in
        any unit are absent.
    """
    collected = {label: [] for label in groups}
    for _, unit_df in frame.groupby(unit_col, sort=False):
        values = unit_df[value_cols].to_numpy()
        for label, find_transitions in groups.items():
            idx = find_transitions(unit_df)
            if len(idx):
                collected[label].append(
                    align_traces_at_transitions(values, idx, window))

    return {
        label: transition_delta_stats(
            np.concatenate(windows, axis=0),  # (n_transitions, 2w+1, n_cols)
            baseline)
        for label, windows in collected.items() if windows
    }


def switch_indexers(
    column: str, levels: Sequence[Hashable],
) -> dict[Hashable, Callable[[pd.DataFrame], np.ndarray]]:
    """Switch indexers, one per level entered, for :func:`transition_traces`.

    Each indexer takes one unit's sub-frame and returns the positional row
    indices on which ``column`` changes into that level. The first row of a
    sub-frame is never one, so a unit boundary is never a switch, and the
    origin level does not enter the key: every switch into a level is pooled
    regardless of where it came from. A level not named is never switched
    into, though a switch out of it counts.
    """
    def indexer(level: Hashable) -> Callable[[pd.DataFrame], np.ndarray]:
        def find_switches(unit_df: pd.DataFrame) -> np.ndarray:
            values = unit_df[column].to_numpy()
            return np.flatnonzero(
                (values[1:] != values[:-1]) & (values[1:] == level)) + 1
        return find_switches

    return {level: indexer(level) for level in levels}


def fit_lagged_kernels(
    frame: pd.DataFrame,
    value: str,
    regressors: Sequence[str],
    group_col: str,
    window: int,
    alpha: float = 1.0,
) -> dict[str, np.ndarray]:
    """Ridge kernels of ``value`` on ``regressors`` taken at a range of lags.

    One regression per call: every regressor at every lag in ``-window …
    +window`` enters the same design, so a kernel weight reads as that
    regressor's contribution at that lag given the others. Lag ``l`` is the
    regressor's value ``l`` rows later, matching the lag axis of
    :func:`align_traces_at_transitions` — negative lags are earlier rows.

    Ridge rather than ordinary least squares because regressors that sum to a
    constant per row (state posteriors) leave an unpenalized fit without a
    unique solution. The penalty is applied on the regressors' own scale;
    nothing is standardized, so kernels are comparable across lags only when
    the regressors share a scale, as posteriors on [0, 1] do.

    Variable-agnostic: no measure name, regressor meaning or grouping is baked
    in.

    Parameters
    ----------
    frame : pandas.DataFrame
        Rows in order within each group, carrying ``value``, ``regressors``
        and ``group_col``.
    value : str
        Column regressed.
    regressors : Sequence[str]
        Columns lagged into the design, in kernel column order.
    group_col : str
        Column whose changes break the lag window (e.g. eid), so no lag
        reaches across a session boundary.
    window : int
        Half-window in rows; lags span ``2 * window + 1`` values.
    alpha : float
        Ridge penalty.

    Returns
    -------
    dict of str to numpy.ndarray
        ``{'mean': arr, 'sem': arr}``, each of shape ``(2 * window + 1,
        len(regressors))``, lags ascending. Rows whose ``value`` or any lagged
        regressor is NaN — the edges of every group — are left out of the fit.
        ``'sem'`` is the standard error of the penalized weight itself,
        :math:`\\sigma^2 (X^TX + \\alpha I)^{-1} X^TX (X^TX + \\alpha I)^{-1}`
        with :math:`\\sigma^2` the residual variance over the residual degrees
        of freedom. It is conditional on ``alpha`` and carries no shrinkage
        bias term, so it describes how tightly the data pin this estimator down
        rather than bounding the unpenalized weight.
    """
    from sklearn.linear_model import Ridge

    lags = range(-window, window + 1)
    design = pd.concat(
        [frame.groupby(group_col)[list(regressors)].shift(-lag).add_suffix(f'@{lag}')
         for lag in lags], axis=1)
    fitted = design.notna().all(axis=1) & frame[value].notna()
    predictors = design[fitted].to_numpy()
    observed = frame.loc[fitted, value].to_numpy()
    model = Ridge(alpha=alpha).fit(predictors, observed)

    # Ridge centers the design around its intercept, so the covariance is taken
    # over the centered gram matrix and the intercept costs one degree of
    # freedom on top of the fit's effective ones.
    centered = predictors - predictors.mean(axis=0)
    gram = centered.T @ centered
    penalized_inv = np.linalg.inv(gram + alpha * np.eye(gram.shape[0]))
    residuals = observed - model.predict(predictors)
    dof = len(observed) - np.trace(penalized_inv @ gram) - 1
    variance = penalized_inv @ gram @ penalized_inv * (residuals @ residuals / dof)
    shape = (len(lags), len(regressors))
    return {'mean': model.coef_.reshape(shape),
            'sem': np.sqrt(np.diag(variance)).reshape(shape)}


def principal_component_scores(
    matrix: np.ndarray, n_components: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Project rows onto the leading principal components of the z-scored columns.

    Columns are standardized before the decomposition, so features on different
    scales weigh equally. Each component's sign is arbitrary in the
    decomposition and is fixed here by making its largest-magnitude loading
    positive, so repeated calls on the same data order the rows the same way.

    Variable-agnostic: the caller assembles the matrix and names its columns.

    Parameters
    ----------
    matrix : numpy.ndarray, shape (n_samples, n_features)
        Numeric feature matrix; no column may be constant.
    n_components : int
        Number of leading components to return.

    Returns
    -------
    scores : numpy.ndarray, shape (n_samples, n_components)
        Each row's coordinate on each component, in units of the z-scored
        features.
    loadings : numpy.ndarray, shape (n_components, n_features)
        Each component's unit-norm weights on the z-scored columns.
    """
    matrix = np.asarray(matrix, dtype=float)
    standardized = (matrix - matrix.mean(axis=0)) / matrix.std(axis=0)
    loadings = np.linalg.svd(standardized, full_matrices=False)[2][:n_components]
    largest = loadings[np.arange(n_components),
                       np.argmax(np.abs(loadings), axis=1)]
    loadings = loadings * np.sign(largest)[:, None]
    return standardized @ loadings.T, loadings
