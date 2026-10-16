"""DDM-HMM state encoding CCA.

Fits one OLS model of the photometry response per (fiber, DDM-HMM state), with
a fiber's trials pooled across its sessions, for the stimulus and feedback
windows. A fiber is one mouse's recording of one target-NM in one hemisphere.
The model is

    response ~ contrast + side + reward + contrast:reward
               + choice_side + log_response_time

with the predictors coded once per fiber, before the split by state, so every
state's intercept sits at the same contrast and response time. The neural
features are the coefficients and standard errors of the intercept and the
four task terms; ``choice_side`` and ``log_response_time`` are covariates, since
the states are fitted on choices and their timing. ``log_response_time`` is
stimulus onset to choice, the timing the DDM-HMM is fitted on (its ``rt``).

Spec: ``specs/ddm-hmm-state-cca.md``.
"""
import pandas as pd

from iblnm.analysis import _event_diff, fit_ols, shrink_estimates
from iblnm.config import DDM_HMM_K, MIN_TRIALS_PERSESSION, STIM_ONSET_EVENT
from iblnm.data import PhotometrySession, trial_mask
from scripts.ddm_hmm_overview import (
    MIN_OUTCOME_TRIALS, behavioral_frame, contra_bias, state_params,
)
from scripts.responses import MODEL_TRIAL_CRITERIA

K = DDM_HMM_K
# The `config.RESPONSES` windows fitted, which are also the measure columns of
# `ddm_hmm_overview.load_session_measures`.
WINDOWS = ('stimulus', 'feedback')
FORMULA = ('{response} ~ contrast + side + reward + contrast:reward'
           ' + choice_side + log_response_time')
# The model terms carried forward as neural features; the rest are covariates.
FEATURES = ['Intercept', 'contrast', 'side', 'reward', 'contrast:reward']
# Trials a (fiber, state) needs to be fitted, and trials of each outcome.
MIN_TRIALS = MIN_TRIALS_PERSESSION
# What one fiber is: its trials are pooled across sessions under these keys.
FIBER_KEYS = ['subject', 'target_NM', 'hemisphere']
# The DDM block of the CCA, each centered over the fiber's states.
PARAMS = ['B', 'k', 'contra_bias']


def prepare_trials(frame: pd.DataFrame, attrs: dict) -> pd.DataFrame:
    """One session's measured frame, narrowed to the trials the models fit.

    Drops the no-response state's trials (``behavioral_frame``, which also sets
    ``state``), adds ``reaction_time`` and ``response_time`` from stimulus
    onset as ``PhotometrySession.extract_trial_timings`` defines them, and
    keeps the trials clearing ``responses.MODEL_TRIAL_CRITERIA``. A midline
    fiber's missing hemisphere becomes ``''``, so it groups as a fiber.

    Parameters
    ----------
    frame : pandas.DataFrame
        One ``ddm_hmm_overview.load_session_measures`` result's ``trials``.
    attrs : dict
        That result's fit ``attrs``.

    Returns
    -------
    pandas.DataFrame
        The kept rows, with ``state``, the two timings and a filled
        ``hemisphere``.
    """
    frame = behavioral_frame(frame, attrs)[0].assign(
        reaction_time=lambda df: _event_diff(df, 'firstMovement_times',
                                             STIM_ONSET_EVENT),
        response_time=lambda df: _event_diff(df, 'response_times',
                                             STIM_ONSET_EVENT),
        hemisphere=lambda df: df['hemisphere'].fillna(''))
    return frame[trial_mask(frame, **MODEL_TRIAL_CRITERIA)]


def fit_fiber_states(frame: pd.DataFrame, window: str) -> pd.DataFrame:
    """One OLS fit of one window's response per DDM state of one fiber.

    The predictors are coded once over the fiber's trials, before the split by
    state, so centered contrast and ``log_response_time`` mean the same in
    every state. A state is fitted only with at least ``MIN_TRIALS`` trials and
    ``MIN_OUTCOME_TRIALS`` of each outcome, which keep the ``reward`` and
    ``contrast:reward`` terms estimable; a state that falls short, or whose
    design ``fit_ols`` rejects, has no row.

    Parameters
    ----------
    frame : pandas.DataFrame
        One fiber's prepared trials (``prepare_trials``), concatenated over its
        sessions.
    window : str
        The ``WINDOWS`` entry fitted: the column holding the response.

    Returns
    -------
    pandas.DataFrame
        One row per fitted state: ``window``, ``state``, ``n_trials``, and per
        ``FEATURES`` entry its coefficient (``{feature}``) and standard error
        (``{feature}_se``). Empty if no state is fitted.
    """
    measured = frame[frame[window].notna()].assign(response=lambda df: df[window])
    coded = PhotometrySession.code_predictors(measured)
    rows = []
    for state, trials in coded.groupby('state'):
        outcomes = trials['feedbackType'].value_counts()
        if (len(trials) < MIN_TRIALS
                or min(outcomes.get(1, 0), outcomes.get(-1, 0)) < MIN_OUTCOME_TRIALS):
            continue
        fit = fit_ols(FORMULA.format(response='response'), trials)
        if fit is None:
            continue
        rows.append({'window': window, 'state': state, 'n_trials': len(trials),
                     **fit.params[FEATURES].to_dict(),
                     **fit.bse[FEATURES].add_suffix('_se').to_dict()})
    return pd.DataFrame(rows)


def ddm_block(subject: str, attrs: dict, hemisphere: str) -> pd.DataFrame:
    """One fiber's per-state DDM parameters, bias made fiber-relative.

    ``ddm_hmm_overview.state_params`` drops the no-response state and
    ``contra_bias`` flips a right fiber's ``a0`` to ``1 − a0``.

    Returns
    -------
    pandas.DataFrame
        One row per DDM state: ``subject``, ``state`` and ``PARAMS``.
    """
    params = contra_bias(state_params(subject, attrs), hemisphere)
    return params.rename(columns={'mouse': 'subject'})[['subject', 'state', *PARAMS]]


def center_params(rows: pd.DataFrame) -> pd.DataFrame:
    """Add ``{param}_centered``: each ``PARAMS`` value less its fiber's mean.

    The mean is over the states the fiber has rows for in that window, so a
    fiber missing a state is centered over the states it has.
    """
    fiber_means = rows.groupby(['window', *FIBER_KEYS])[PARAMS].transform('mean')
    return rows.join((rows[PARAMS] - fiber_means).add_suffix('_centered'))


def shrink_features(rows: pd.DataFrame) -> pd.DataFrame:
    """Add ``{feature}_shrunk``: each coefficient's empirical Bayes estimate.

    Per window and per ``target_NM`` cohort, each ``FEATURES`` coefficient is
    pulled toward the cohort's random-effects mean by ``shrink_estimates``,
    with its squared standard error as the sampling variance, so a noisy
    (fiber, state) fit counts for less in the CCA, which takes no weights.
    """
    def shrink(cohort: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(
            {f'{feature}_shrunk': shrink_estimates(cohort[feature],
                                                   cohort[f'{feature}_se'] ** 2)
             for feature in FEATURES}, index=cohort.index)

    return rows.join(pd.concat([shrink(cohort) for _, cohort
                                in rows.groupby(['window', 'target_NM'])]))
