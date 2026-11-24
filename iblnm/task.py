"""
Task Performance Analysis Module

Computes behavioral performance metrics including:
- Sessions to reach training stages
- Performance metrics (fraction correct, by contrast, easy trials)
- Psychometric function parameters per block type
- Block structure validation
"""
from collections.abc import Mapping

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist
from scipy.stats import norm

from iblnm import analysis
from iblnm.config import MIN_BLOCK_LENGTH


# =============================================================================
# Block Validation
# =============================================================================

def get_block_lengths(probability_left: np.ndarray) -> np.ndarray:
    """
    Return array of consecutive block lengths.

    Parameters
    ----------
    probability_left : np.ndarray
        Array of probabilityLeft values for each trial.

    Returns
    -------
    np.ndarray
        Array of block lengths (number of consecutive trials with same probabilityLeft).
    """
    if len(probability_left) == 0:
        return np.array([])

    # Find where probability changes
    changes = np.diff(probability_left) != 0
    change_indices = np.where(changes)[0] + 1

    # Add start and end indices
    indices = np.concatenate([[0], change_indices, [len(probability_left)]])

    # Compute lengths between consecutive indices
    lengths = np.diff(indices)

    return lengths


def validate_block_structure(trials: pd.DataFrame) -> dict:
    """
    Check if bias blocks have valid structure (not flipping every trial).

    Parameters
    ----------
    trials : pd.DataFrame
        Trials data with probabilityLeft column.

    Returns
    -------
    dict
        Dictionary with keys:
        - valid: bool, True if block structure is valid
        - min_block_length: int, shortest block in trials
        - n_blocks: int, number of block transitions
        - flagged: bool, True if blocks flip too frequently
    """
    if 'probabilityLeft' not in trials.columns:
        return {
            'valid': True,
            'min_block_length': len(trials),
            'n_blocks': 1,
            'flagged': False,
        }

    prob_left = trials['probabilityLeft'].values
    lengths = get_block_lengths(prob_left)

    if len(lengths) == 0:
        return {
            'valid': False,
            'min_block_length': 0,
            'n_blocks': 0,
            'flagged': True,
        }

    min_length = int(lengths.min())
    n_blocks = len(lengths)

    # Exclude last block (truncated by session end) from flagging
    check = lengths[:-1] if len(lengths) > 1 else lengths
    flagged = int(check.min()) < MIN_BLOCK_LENGTH
    valid = not flagged

    return {
        'valid': valid,
        'min_block_length': min_length,
        'n_blocks': n_blocks,
        'flagged': flagged,
    }


def reconstruct_probability_left(n_trials, len_blocks, positions,
                                 block_probability_set):
    """
    Rebuild probabilityLeft from session JSON fields.

    Classifies each block's probability by computing the fraction of left
    stimuli (position == min(positions)) within that block's slice of
    *positions*, then snapping to the nearest candidate in
    {0.5} ∪ *block_probability_set*.

    Parameters
    ----------
    n_trials : int
        Number of trials actually recorded (output array length).
    len_blocks : list of int
        Planned block lengths from session JSON ``LEN_BLOCKS``.
    positions : array-like
        Per-trial stimulus positions from session JSON ``POSITIONS``.
    block_probability_set : list of float
        The two bias probabilities, e.g. ``[0.2, 0.8]``.

    Returns
    -------
    np.ndarray
        Corrected probabilityLeft, length *n_trials*.
    """
    positions = np.asarray(positions, dtype=float)
    left_pos = positions.min()
    candidates = np.array([0.5] + list(block_probability_set))

    cumsum = np.cumsum([0] + list(len_blocks))
    block_probs = np.empty(len(len_blocks))

    for i in range(len(len_blocks)):
        block_pos = positions[cumsum[i]:cumsum[i + 1]]
        frac_left = (block_pos == left_pos).mean()
        block_probs[i] = candidates[np.argmin(np.abs(candidates - frac_left))]

    return np.repeat(block_probs, len_blocks)[:n_trials]


def validate_block_match(trials, len_blocks, positions, block_probability_set):
    """
    Check whether trials probabilityLeft matches the session JSON block structure.

    Parameters
    ----------
    trials : pd.DataFrame
        Trials table with ``probabilityLeft`` column.
    len_blocks : list of int
        From session JSON ``LEN_BLOCKS``.
    positions : array-like
        From session JSON ``POSITIONS``.
    block_probability_set : list of float
        From session JSON ``BLOCK_PROBABILITY_SET``.

    Returns
    -------
    bool
        True if trials probabilityLeft matches the reconstructed values.
    """
    expected = reconstruct_probability_left(
        len(trials), len_blocks, positions, block_probability_set,
    )
    return np.array_equal(trials['probabilityLeft'].values, expected)


# =============================================================================
# Session Stage Counting
# =============================================================================

def count_sessions_to_stage(df_sessions: pd.DataFrame) -> pd.DataFrame:
    """
    Count training sessions before first biased session for each subject.

    Parameters
    ----------
    df_sessions : pd.DataFrame
        Sessions dataframe with 'subject', 'session_type', 'session_n' columns.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns:
        - subject
        - n_training, n_biased, n_ephys
        - sessions_to_biased (NaN if never reached)
        - biased_sessions_to_ephys (NaN if never reached)
    """
    results = []

    for subject, group in df_sessions.groupby('subject'):
        # Sort by session_n
        group = group.sort_values('session_n')

        # Count sessions of each type
        n_training = (group['session_type'] == 'training').sum()
        n_biased = (group['session_type'] == 'biased').sum()
        n_ephys = (group['session_type'] == 'ephys').sum()

        # Sessions to biased: count training sessions before first biased
        biased_sessions = group[group['session_type'] == 'biased']
        if len(biased_sessions) > 0:
            first_biased_n = biased_sessions['session_n'].min()
            training_before = group[
                (group['session_type'] == 'training') &
                (group['session_n'] < first_biased_n)
            ]
            sessions_to_biased = len(training_before)
        else:
            sessions_to_biased = np.nan

        # Biased sessions to ephys: count biased sessions before first ephys
        ephys_sessions = group[group['session_type'] == 'ephys']
        if len(ephys_sessions) > 0:
            first_ephys_n = ephys_sessions['session_n'].min()
            biased_before = group[
                (group['session_type'] == 'biased') &
                (group['session_n'] < first_ephys_n)
            ]
            biased_sessions_to_ephys = len(biased_before)
        else:
            biased_sessions_to_ephys = np.nan

        results.append({
            'subject': subject,
            'n_training': n_training,
            'n_biased': n_biased,
            'n_ephys': n_ephys,
            'sessions_to_biased': sessions_to_biased,
            'biased_sessions_to_ephys': biased_sessions_to_ephys,
        })

    return pd.DataFrame(results)


def get_subjects_by_stage(df_sessions: pd.DataFrame) -> dict:
    """
    Return dict with lists of subjects that reached each stage.

    Parameters
    ----------
    df_sessions : pd.DataFrame
        Sessions dataframe with 'subject', 'session_type' columns.

    Returns
    -------
    dict
        Dictionary mapping stage name to list of subjects that reached it.
    """
    stages = {}

    for stage in ['training', 'biased', 'ephys']:
        subjects = df_sessions[df_sessions['session_type'] == stage]['subject'].unique()
        stages[stage] = list(subjects)

    return stages


# =============================================================================
# Performance Metrics
# =============================================================================

def compute_trial_contrasts(trials: pd.DataFrame) -> pd.DataFrame:
    """Derive stimulus side, contrast, and signed contrast from raw trial data.

    Parameters
    ----------
    trials : pd.DataFrame
        Must contain 'contrastLeft' and 'contrastRight' columns, where one is
        NaN on each trial to indicate which side the stimulus appeared.

    Returns
    -------
    pd.DataFrame
        Columns: 'stim_side' ('left'/'right'), 'contrast' (percent),
        'signed_contrast' (percent, negative for left).
    """
    left = trials['contrastLeft']
    right = trials['contrastRight']

    stim_side = np.where(left.isna(), 'right', 'left')
    contrast = right.fillna(left).fillna(0).values * 100
    sign = np.where(stim_side == 'left', -1, 1)
    signed_contrast = contrast * sign

    return pd.DataFrame({
        'stim_side': stim_side,
        'contrast': contrast,
        'signed_contrast': signed_contrast,
    }, index=trials.index)


def add_relative_contrast(df):
    """Add hemisphere-relative contrast, stimulus-side, and choice-side columns.

    Uses ``stim_side`` (from contrastLeft/contrastRight NaN pattern) to assign
    the stimulus contra/ipsi, and the IBL ``choice`` code (−1 = chose right,
    +1 = chose left) to assign the animal's chosen side contra/ipsi. Both are
    relative to the recording fiber's hemisphere. Zero-contrast trials retain
    their true stimulus side.

    Columns added:
      relative_contrast : signed_contrast * hemi_sign (positive = contra)
      side              : stimulus side, 'contra' or 'ipsi'
      choice_side       : chosen side, 'contra' or 'ipsi' (only when the frame
                          carries a ``choice`` column)
      block_side        : side the block makes likely, 'contra', 'ipsi' or
                          'unbiased' (``probabilityLeft`` 0.5); only when the
                          frame carries a ``probabilityLeft`` column
    """
    df = df.copy()
    contra_side = df['hemisphere'].map({'l': 'right', 'r': 'left'}).fillna('right')
    df['side'] = np.where(df['stim_side'] == contra_side, 'contra', 'ipsi')
    if 'choice' in df.columns:
        chosen_side = np.where(df['choice'] == -1, 'right', 'left')
        df['choice_side'] = np.where(
            chosen_side == contra_side.values, 'contra', 'ipsi')
    if 'probabilityLeft' in df.columns:
        likely_side = np.where(df['probabilityLeft'] < 0.5, 'right', 'left')
        df['block_side'] = np.select(
            [df['probabilityLeft'] == 0.5, likely_side == contra_side.values],
            ['unbiased', 'contra'], 'ipsi')
    hemi_sign = df['hemisphere'].map({'l': 1, 'r': -1}).fillna(1)
    df['relative_contrast'] = df['signed_contrast'] * hemi_sign
    return df


def compute_fraction_correct(trials: pd.DataFrame) -> float:
    """Fraction of `trials` with positive feedback; a no-go counts as incorrect."""
    return (trials['feedbackType'] == 1).mean()


def compute_nogo_fraction(trials: pd.DataFrame) -> float:
    return (trials['choice'] == 0).mean()


def fit_chronometric(
    trials: pd.DataFrame,
    rt_col: str = 'rt',
    contrast_col: str = 'contrast',
) -> dict:
    """Summarize the chronometric relationship as a single linear RT slope.

    Computes median reaction time at each unique level of ``contrast_col`` (used
    as given — pass ``|contrast|`` to pool sides, or a signed contrast to fit one
    side), then fits an ordinary-least-squares line of median-RT on that column.
    The median (not the trial-level mean) is used because RT is heavy-tailed
    (median ~0.39 s, max <10 s), matching how chronometric curves are drawn.

    Parameters
    ----------
    trials : pd.DataFrame
        Trials frame carrying a reaction-time column and a contrast column.
    rt_col : str
        Name of the reaction-time column, in seconds.
    contrast_col : str
        Name of the contrast column; its values (not their absolute value)
        define the levels and the regressor.

    Returns
    -------
    dict
        Keys ``slope`` (seconds per unit ``|contrast|``), ``intercept``
        (seconds), ``n_levels`` (number of non-empty ``|contrast|`` levels),
        and ``n_trials`` (number of trials with a finite RT). ``slope`` and
        ``intercept`` are NaN when fewer than 2 non-empty levels are present.
    """
    finite = trials[np.isfinite(trials[rt_col])]
    medians = finite[rt_col].groupby(finite[contrast_col]).median()

    if len(medians) < 2:
        return {
            'slope': np.nan,
            'intercept': np.nan,
            'n_levels': len(medians),
            'n_trials': len(finite),
        }

    slope, intercept = np.polyfit(medians.index.values, medians.values, 1)
    return {
        'slope': slope,
        'intercept': intercept,
        'n_levels': len(medians),
        'n_trials': len(finite),
    }


# =============================================================================
# Psychometric Fitting
# =============================================================================

# The raw parameters of `psychometric_curve`, in optimizer order.
PSYCHOMETRIC_PARAMS = ['alpha', 'beta', 'gamma_left', 'gamma_right']
# Optimizer starts (alpha, beta, gamma_left, gamma_right): a fixed grid over
# bias and slope, so the fit is deterministic yet not tied to one basin.
_PSYCHOMETRIC_STARTS = [(alpha, beta, 0.05, 0.05)
                        for alpha in (-0.5, 0.0, 0.5) for beta in (0.01, 0.1)]
_PSYCHOMETRIC_BOUNDS = [(None, None), (0.0, None), (0.0, 0.5), (0.0, 0.5)]


def _binomial_loglik(p_right: np.ndarray, right: np.ndarray) -> float:
    p_right = np.clip(p_right, 1e-12, 1 - 1e-12)
    return float(np.sum(np.where(right, np.log(p_right), np.log1p(-p_right))))


def fit_psychometric(trials: pd.DataFrame,
                     lapse_prior: tuple[float, float]) -> dict[str, float]:
    """Probit psychometric fit with Beta priors on the two lapse rates.

    Maximizes the binomial log-likelihood of right choices (``choice == -1``)
    under :func:`psychometric_curve`, at ``signed_contrast`` in percent, plus
    ``log Beta(γ; *lapse_prior)`` for each of ``γL`` and ``γR``. The priors
    keep the lapses identifiable on a flat session, which fits with ``β = 0``.

    Returns
    -------
    dict
        The four raw parameters, then ``b = Φ(α) − 0.5``, ``mu = −α/β`` and
        ``threshold = √2/β`` (both NaN at ``β = 0``), the lapses read from the
        fitted curve (``lapse_left = P(right | −100)``, ``lapse_right =
        1 − P(right | +100)``), ``log_likelihood_ratio`` of the unpenalized
        fit against a flat curve at the fraction of right choices, and
        ``n_trials``.

    Raises
    ------
    ValueError
        If there are no trials, or any trial is a no-go (``choice == 0``).
    """
    if trials.empty:
        raise ValueError('fit_psychometric has no trials to fit')
    if (trials['choice'] == 0).any():
        raise ValueError('fit_psychometric takes no no-go trials (choice == 0)')
    contrast = trials['signed_contrast'].to_numpy(dtype=float)
    right = (trials['choice'] == -1).to_numpy()

    def loglik(x):
        return _binomial_loglik(
            psychometric_curve(dict(zip(PSYCHOMETRIC_PARAMS, x)), contrast),
            right)

    def neg_log_posterior(x):
        return -(loglik(x) + beta_dist.logpdf(x[2:], *lapse_prior).sum())

    x = analysis.fit_penalized_likelihood(
        neg_log_posterior, _PSYCHOMETRIC_STARTS, _PSYCHOMETRIC_BOUNDS)
    params = dict(zip(PSYCHOMETRIC_PARAMS, x))
    alpha, beta = params['alpha'], params['beta']
    slope = beta if beta > 0 else np.nan
    return {
        **params,
        'b': norm.cdf(alpha) - 0.5,
        'mu': -alpha / slope,
        'threshold': np.sqrt(2) / slope,
        'lapse_left': psychometric_curve(params, -100.0),
        'lapse_right': 1 - psychometric_curve(params, 100.0),
        'log_likelihood_ratio': analysis.likelihood_ratio(
            loglik(x), _binomial_loglik(np.full(len(right), right.mean()),
                                        right)),
        'n_trials': len(trials),
    }


def psychometric_curve(params: Mapping[str, float],
                       contrast: np.ndarray) -> np.ndarray:
    """P(choose right) of the probit psychometric model.

    ``γL + (1 − γL − γR) · Φ(α + β·c)``, with ``params`` holding ``alpha``,
    ``beta``, ``gamma_left`` and ``gamma_right`` and ``contrast`` the signed
    contrast in percent (negative = left).
    """
    gamma_left, gamma_right = params['gamma_left'], params['gamma_right']
    return gamma_left + (1 - gamma_left - gamma_right) * norm.cdf(
        params['alpha'] + params['beta'] * np.asarray(contrast))


def sort_trials_by_type(trials):
    """Return sort indices for a response matrix: incorrect then correct, each group by descending contrast.

    Designed for use with ``imshow(origin='lower')``: first indices appear at
    the bottom of the heatmap, last at the top. Incorrect trials at the bottom,
    correct at the top; within each group the highest-contrast trials come first.

    Parameters
    ----------
    trials : pd.DataFrame
        Must have 'feedbackType' (1 = correct, -1 = incorrect) and 'contrast'.

    Returns
    -------
    np.ndarray of int
        Positional indices into the trial axis.
    """
    pos = np.arange(len(trials))
    correct = (trials['feedbackType'] == 1).values
    contrast = trials['contrast'].values

    correct_idx = pos[correct][np.argsort(-contrast[correct])] if correct.any() else pos[correct]
    incorrect_idx = pos[~correct][np.argsort(-contrast[~correct])] if (~correct).any() else pos[~correct]

    return np.concatenate([incorrect_idx, correct_idx])
