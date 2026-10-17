"""DDM-HMM state encoding CCA.

Fits one OLS model of the photometry response per (fiber, DDM-HMM state), with
a fiber's trials pooled across its sessions, for the baseline, stimulus and
feedback windows. A fiber is one mouse's recording of one target-NM in one hemisphere.
The model is

    response ~ contrast + side + reward + choice_side + log_response_time

with the predictors coded once per fiber, before the split by state, so every
state's intercept sits at the same contrast and response time. The neural
features are the coefficients and standard errors of the intercept and the
three task terms; ``choice_side`` and ``log_response_time`` are covariates, since
the states are fitted on choices and their timing. ``log_response_time`` is
stimulus onset to choice, the timing the DDM-HMM is fitted on (its ``rt``).

Spec: ``specs/ddm-hmm-state-cca.md``.
"""
import argparse
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

from iblnm.analysis import (
    CCAResult, _event_diff, add_fdr_qvalues, align_cca_signs, fit_cca,
    fit_ols, permutation_pvalue, repeated_measures_spearman,
    within_group_permutation,
)
from iblnm.config import (
    BEHAVIOR_QC_BLOCKERS, DDM_HMM_FIGURES_DIR, DDM_HMM_K, DDM_HMM_RESULTS_DIR,
    MIN_TRIALS_PERSESSION, SESSIONS_FPATH, SESSIONS_H5_DIR, STATE_RANK_COLORS,
    STIM_ONSET_EVENT, TARGETNM_COLORS,
)
from iblnm.data import PhotometrySession, PhotometrySessionGroup, trial_mask
from iblnm.io import _get_default_connection
from iblnm.vis import (
    draw_state_encoding_panel, plot_cohort_cca_summary, plot_pair_rho_grid,
    plot_pc1_panel,
)
from scripts.ddm_hmm_overview import (
    MIN_OUTCOME_TRIALS, behavioral_frame, contra_bias, engagement_ranks,
    load_session_measures, load_session_states, param_components, state_params,
)
from scripts.responses import MODEL_TRIAL_CRITERIA

K = DDM_HMM_K
# The `config.RESPONSES` windows fitted, which are also the measure columns of
# `ddm_hmm_overview.load_session_measures`. Baseline gets the same model: its
# task slopes precede the stimulus and should sit near zero, so its intercept,
# the pre-stimulus level, is the feature that carries information.
WINDOWS = ('baseline', 'stimulus', 'feedback')
# Covariates of every window: the states are fitted on choices and their
# timing, disengaged states sit late in sessions, where satiety and signal
# drift also act, and a state's share of trials varies by session. The session
# term is sum-coded, so the intercept stays the mean over sessions.
COVARIATES = (' + choice_side + log_response_time + trial_number'
              ' + C(eid, Sum)')
# Window -> (formula, the terms tested as neural features). Each window holds
# only what can drive activity there:
# - baseline: nothing of the coming trial; the previous outcome (disengaged
#   states err more) and the inter-trial interval (log_iti, which grows as a
#   restless mouse restarts its quiescence).
# - stimulus: contrast and side; the outcome is not yet known, but accuracy
#   (side:choice_side, correct when the choice matches the side) is held
#   fixed, since the states are fitted on it and it rises with contrast.
# - feedback: the outcome, and the prediction error's scaling with contrast,
#   one slope per outcome (both on contrast centered over the fiber, so
#   every state's outcome term is correct − error at the fiber's mean contrast;
#   a state whose errors share one contrast drops contrast_error and keeps
#   the rest of its fit).
MODELS = {
    'baseline': ('{response} ~ previous_outcome + log_iti' + COVARIATES,
                 ['Intercept']),
    'stimulus': ('{response} ~ contrast + side + side:choice_side + log_iti'
                 + COVARIATES,
                 ['Intercept', 'contrast', 'side']),
    'feedback': ('{response} ~ reward + contrast_correct + contrast_error'
                 ' + side' + COVARIATES,
                 ['Intercept', 'reward', 'contrast_correct', 'contrast_error']),
}
# The feedback model's per-outcome contrast slopes -> the feedbackType each
# holds contrast on.
OUTCOME_SLOPES = {'contrast_correct': 1, 'contrast_error': -1}
# Trials a (fiber, state) needs to be fitted, and trials of each outcome.
MIN_TRIALS = MIN_TRIALS_PERSESSION
# What one fiber is: its trials are pooled across sessions under these keys.
FIBER_KEYS = ['subject', 'target_NM', 'hemisphere']
# The DDM block of the CCA, each centered over the fiber's states.
PARAMS = ['B', 'k', 'contra_bias']
# A (window, cohort) needs this many (fiber, state) rows for a CCA.
MIN_COHORT_ROWS = 10
N_PERMUTATIONS = 1000
SEED = 42
# The PC1 panel: window -> (feature -> column label). The intercept is the
# response level on an average trial of the state, not the raw mean. Side is
# left out.
PANEL_FEATURES = {
    'baseline': {'Intercept': 'level'},
    'stimulus': {'Intercept': 'level', 'contrast': 'contrast'},
    'feedback': {'Intercept': 'level', 'reward': 'outcome',
                 'contrast_correct': 'contrast\n(correct)',
                 'contrast_error': 'contrast\n(error)'},
}
# The contrast-coding panels: each window's contrast coefficient against PC1,
# one panel per cohort, one line per fiber and window: window -> (feature,
# line color, marker, alpha). At feedback, the correct-trial slope, faded
# behind the stimulus.
CONTRAST_PANEL_TARGETS = ['VTA-DA', 'SNc-DA', 'NBM-ACh']
CONTRAST_WINDOWS = {'stimulus': ('contrast', 'black', 'o', 1.0),
                    'feedback': ('contrast_correct', 'gray', 'v', 0.5)}
RESULTS_DIR = DDM_HMM_RESULTS_DIR / 'cca'
FIGURES_DIR = DDM_HMM_FIGURES_DIR / 'cca'


def prepare_trials(frame: pd.DataFrame, attrs: dict) -> pd.DataFrame:
    """One session's measured frame, narrowed to the trials the models fit.

    First adds, per fiber from the full trial sequence, ``previous_outcome``
    (the trial before's ``feedbackType``) and ``iti`` (stimulus onset less the
    trial before's feedback, seconds); a fiber's first trial has neither. Then
    drops the no-response state's trials (``behavioral_frame``, which also
    sets ``state``), adds ``reaction_time`` and ``response_time`` from
    stimulus onset as ``PhotometrySession.extract_trial_timings`` defines
    them, and keeps the trials clearing ``responses.MODEL_TRIAL_CRITERIA``. A
    midline fiber's missing hemisphere becomes ``''``, so it groups as a
    fiber.

    Parameters
    ----------
    frame : pandas.DataFrame
        One ``ddm_hmm_overview.load_session_measures`` result's ``trials``.
    attrs : dict
        That result's fit ``attrs``.

    Returns
    -------
    pandas.DataFrame
        The kept rows, with ``state``, the two timings, ``previous_outcome``,
        ``iti`` and a filled ``hemisphere``.
    """
    previous = frame.sort_values('trial').groupby('brain_region')[
        ['feedbackType', 'feedback_times']].shift()
    frame = frame.assign(
        previous_outcome=previous['feedbackType'],
        iti=frame['stimOnTrigger_times'] - previous['feedback_times'])
    frame = behavioral_frame(frame, attrs)[0].assign(
        reaction_time=lambda df: _event_diff(df, 'firstMovement_times',
                                             STIM_ONSET_EVENT),
        response_time=lambda df: _event_diff(df, 'response_times',
                                             STIM_ONSET_EVENT),
        hemisphere=lambda df: df['hemisphere'].fillna(''))
    return frame[trial_mask(frame, **MODEL_TRIAL_CRITERIA)]


def fit_fiber_states(frame: pd.DataFrame, window: str) -> pd.DataFrame:
    """One OLS fit of one window's response, by its ``MODELS`` entry, per DDM
    state of one fiber.

    The predictors are coded once over the fiber's trials, before the split by
    state, so centered contrast, ``log_response_time``, ``log_iti`` and
    ``trial_number`` (the within-session ``trial`` index) and the per-outcome
    contrast slopes (``_outcome_contrast_slopes``) mean the same in every
    state. A state is fitted only with at least ``MIN_TRIALS`` trials and
    ``MIN_OUTCOME_TRIALS`` of each outcome; a per-outcome slope whose outcome
    holds one contrast in the state is left out; a state that falls short, or
    whose design ``fit_ols`` still rejects, has no row.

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
        feature of the window's ``MODELS`` entry its coefficient
        (``{feature}``) and standard error (``{feature}_se``), NaN for a term
        left out as undefined. Empty if no state is fitted.
    """
    formula, features = MODELS[window]
    measured = frame[frame[window].notna()].assign(response=lambda df: df[window])
    coded = PhotometrySession.code_predictors(measured).assign(
        trial_number=lambda df: df['trial'] - df['trial'].mean(),
        previous_outcome=lambda df: df['previous_outcome'] / 2,
        log_iti=lambda df: np.log10(df['iti']) - np.log10(df['iti']).mean()
    ).pipe(_outcome_contrast_slopes)
    rows = []
    for state, trials in coded.groupby('state'):
        outcomes = trials['feedbackType'].value_counts()
        if (len(trials) < MIN_TRIALS
                or min(outcomes.get(1, 0), outcomes.get(-1, 0)) < MIN_OUTCOME_TRIALS):
            continue
        fit = fit_ols(_drop_undefined_slopes(formula, trials).format(
            response='response'), trials)
        if fit is None:
            continue
        rows.append({'window': window, 'state': state, 'n_trials': len(trials),
                     **fit.params.reindex(features).to_dict(),
                     **fit.bse.reindex(features).add_suffix('_se').to_dict()})
    return pd.DataFrame(rows)


def _outcome_contrast_slopes(trials: pd.DataFrame) -> pd.DataFrame:
    """Add ``contrast_correct`` and ``contrast_error``: the coded contrast,
    centered over the whole fiber, on that outcome's trials, 0 on the other's.

    Both slopes share the fiber's mean contrast as their zero, so the outcome
    term is the correct − error difference at that one contrast in every
    state. Centering each on its own outcome's mean would compare correct
    trials at high contrast with errors at low contrast."""
    return trials.assign(**{
        name: trials['contrast'].where(trials['feedbackType'] == value, 0.0)
        for name, value in OUTCOME_SLOPES.items()})


def _drop_undefined_slopes(formula: str, trials: pd.DataFrame) -> str:
    """``formula`` less every per-outcome contrast slope whose outcome holds
    one contrast in ``trials``.

    An engaged state may err at one contrast only: its error slope is
    undefined, not zero, so the term is left out and the feature comes back
    NaN while the other terms stand."""
    response, terms = formula.split(' ~ ')
    kept = [term for term in terms.split(' + ')
            if term not in OUTCOME_SLOPES
            or trials.loc[trials['feedbackType'] == OUTCOME_SLOPES[term],
                          'contrast'].nunique() > 1]
    return f"{response} ~ {' + '.join(kept)}"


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


def fiber_state_rows(results: list[dict]) -> pd.DataFrame:
    """Every fiber's per-state fits in both windows, each joined to its DDM block.

    Parameters
    ----------
    results : list of dict
        ``ddm_hmm_overview.load_session_measures`` results. A mouse's sessions
        all carry the one fit, so its first session's attrs serve the mouse.

    Returns
    -------
    pandas.DataFrame
        One row per fitted (window, fiber, state): ``fit_fiber_states``'s
        columns, ``FIBER_KEYS`` and ``PARAMS``. A state with no fit has no row.
    """
    trials = pd.concat([prepare_trials(result['trials'], result['attrs'])
                        for result in results], ignore_index=True)
    attrs = {}
    for result in results:
        attrs.setdefault(result['trials']['subject'].iloc[0], result['attrs'])
    rows = []
    for (subject, target_nm, hemisphere), fiber in trials.groupby(FIBER_KEYS):
        block = ddm_block(subject, attrs[subject], hemisphere)
        fits = pd.concat([fit_fiber_states(fiber, window) for window in WINDOWS])
        if not fits.empty:
            rows.append(fits.merge(block, on='state').assign(
                target_NM=target_nm, hemisphere=hemisphere))
    return pd.concat(rows, ignore_index=True)


def center_params(rows: pd.DataFrame) -> pd.DataFrame:
    """Add ``{param}_centered``: each ``PARAMS`` value less its fiber's mean.

    The mean is over the states the fiber has rows for in that window, so a
    fiber missing a state is centered over the states it has.
    """
    fiber_means = rows.groupby(['window', *FIBER_KEYS])[PARAMS].transform('mean')
    return rows.join((rows[PARAMS] - fiber_means).add_suffix('_centered'))


def _fiber_ids(rows: pd.DataFrame) -> pd.Series:
    """One label per row naming its fiber, ``FIBER_KEYS`` joined by '/'."""
    return rows[FIBER_KEYS].astype(str).agg('/'.join, axis=1)


def _fit_cohort(cohort: pd.DataFrame, features: list[str],
                seed: int) -> CCAResult:
    """One canonical variate of ``features`` against centered parameters.

    The null reassigns DDM rows among each mouse's own states, the same
    reassignment on each of its fibers, since centering left the DDM block
    only within-mouse variation. A row NaN in any feature is left out.
    """
    permute = partial(within_group_permutation, _fiber_ids(cohort).to_numpy(),
                      cohort['subject'].to_numpy(), cohort['state'].to_numpy())
    return fit_cca(cohort[features],
                   cohort[[f'{p}_centered' for p in PARAMS]].set_axis(PARAMS, axis=1),
                   n_components=1, n_permutations=N_PERMUTATIONS, seed=seed,
                   permute=permute)


def cohort_cca(rows: pd.DataFrame,
               seed: int = SEED) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One CCA per (window, cohort) with at least ``MIN_COHORT_ROWS`` rows.

    Signs are aligned across a window's cohorts by ``align_cca_signs``.

    Parameters
    ----------
    rows : pandas.DataFrame
        (fiber, state) rows carrying ``window``, ``FIBER_KEYS``, ``state``,
        that window's ``MODELS`` features and ``{param}_centered``.
    seed : int
        Seed of every cohort's permutation draws.

    Returns
    -------
    scored : pandas.DataFrame
        ``rows`` plus ``neural_score`` and ``ddm_score``, NaN in a cohort too
        small for a CCA.
    cohorts : pandas.DataFrame
        One row per fitted (window, cohort): ``window``, ``target_NM``,
        ``correlation``, ``p_value``, ``n_rows``, each block's share of
        variance its variate captures (``var_neural``, ``var_ddm``),
        ``w_neural_{feature}`` and
        ``w_ddm_{param}`` (NaN for a parameter constant over the cohort).
    """
    scored = rows.assign(neural_score=np.nan, ddm_score=np.nan)
    summaries = []
    for window, window_rows in rows.groupby('window'):
        features = MODELS[window][1]
        # A row with an undefined feature (an error slope where every error
        # shares one contrast) sits out the CCA.
        cohorts = {target_nm: cohort for target_nm, cohort
                   in window_rows.dropna(subset=features).groupby('target_NM')
                   if len(cohort) >= MIN_COHORT_ROWS}
        if not cohorts:
            continue
        results = align_cca_signs({target_nm: _fit_cohort(cohort, features, seed)
                                   for target_nm, cohort in cohorts.items()})
        for target_nm, result in results.items():
            index = cohorts[target_nm].index
            scored.loc[index, 'neural_score'] = result.x_scores[:, 0]
            scored.loc[index, 'ddm_score'] = result.y_scores[:, 0]
            summaries.append({
                'window': window, 'target_NM': target_nm,
                'correlation': result.correlations[0],
                'p_value': result.p_values[0], 'n_rows': result.n_recordings,
                'var_neural': result.x_variance_explained[0],
                'var_ddm': result.y_variance_explained[0],
                **result.x_weights['CC1'].add_prefix('w_neural_'),
                **result.y_weights['CC1'].reindex(PARAMS).add_prefix('w_ddm_')})
    return scored, pd.DataFrame(summaries)


def pair_correlations(rows: pd.DataFrame, params: list[str] = PARAMS,
                      n_permutations: int = N_PERMUTATIONS,
                      seed: int = SEED) -> pd.DataFrame:
    """Within-fiber Spearman ρ of every (neural feature, parameter) pair.

    Per window and cohort, each coefficient against each parameter
    through ``repeated_measures_spearman`` grouped by fiber: both centered
    within fiber, p from ``n_permutations`` reassignments of the parameter
    among each mouse's states (``_permuted_rho``). q is
    Benjamini–Hochberg within each cohort across every window in ``rows``,
    the family a target's conclusions are drawn from; cohorts are never
    compared. Every cohort is tested,
    whatever its size.

    Parameters
    ----------
    rows : pandas.DataFrame
        (fiber, state) rows carrying ``window``, ``FIBER_KEYS``, that
        window's ``MODELS`` features and one column per ``params`` entry.
    params : list of str
        The per-state parameters tested: the DDM parameters, or the
        behavioral ``PC1``.
    n_permutations : int
        Draws in each pair's null.
    seed : int
        Seed of each pair's draws.

    Returns
    -------
    pandas.DataFrame
        One row per (window, cohort, feature, param): ``window``,
        ``target_NM``, ``feature``, ``param``, ``rho``, ``p_value``,
        ``q_value``.
    """
    pairs = pd.DataFrame([
        dict(zip(['window', 'target_NM', 'feature', 'param', 'rho', 'p_value'],
                 [window, target_nm, feature, param, *_permuted_rho(
                     cohort.reset_index(drop=True), feature, param,
                     n_permutations, seed)]))
        for (window, target_nm), cohort in rows.groupby(['window', 'target_NM'])
        for feature in MODELS[window][1] for param in params])
    return add_fdr_qvalues(pairs, group_cols=['target_NM'])


def _permuted_rho(cohort: pd.DataFrame, feature: str, param: str,
                  n_permutations: int, seed: int) -> tuple[float, float]:
    """Within-fiber Spearman ρ of ``feature`` against ``param``, with a
    two-sided p from reassigning ``param`` among each mouse's states.

    A mouse's fibers share its states' parameters, so they take one
    reassignment together (``within_group_permutation``) and the null counts
    mice, not fibers. Each pair draws from its own generator seeded
    ``seed``. Both NaN when ρ is undefined.
    """
    fibers = _fiber_ids(cohort).to_numpy()
    rho = repeated_measures_spearman(cohort[feature], cohort[param], fibers)[0]
    if np.isnan(rho):
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    subjects, states = cohort['subject'].to_numpy(), cohort['state'].to_numpy()
    values = cohort[param].to_numpy()
    null = [repeated_measures_spearman(
                cohort[feature],
                values[within_group_permutation(fibers, subjects, states, rng)],
                fibers)[0]
            for _ in range(n_permutations)]
    return rho, permutation_pvalue(rho, null)


def behavioral_pc1(fits: list[dict]) -> pd.DataFrame:
    """Every mouse's states on the overview's behavioral PC1.

    ``ddm_hmm_overview.param_components`` over every mouse's
    ``state_params``, as the overview computes it, so the PC is the one its
    population figures use. A mouse's sessions all carry its one fit, so its
    first session serves.

    Parameters
    ----------
    fits : list of dict
        ``ddm_hmm_overview.load_session_states`` results over the overview's
        behavioral scope.

    Returns
    -------
    pandas.DataFrame
        One row per (mouse, DDM state): ``subject``, ``state``, ``PC1``.
    """
    attrs = {}
    for fit in fits:
        attrs.setdefault(fit['trials']['subject'].iloc[0], fit['attrs'])
    params, _ = param_components(pd.concat(
        [state_params(subject, mouse_attrs) for subject, mouse_attrs in attrs.items()],
        ignore_index=True))
    return params.rename(columns={'mouse': 'subject'})[['subject', 'state', 'PC1']]


def write_tables(states: pd.DataFrame, cohorts: pd.DataFrame,
                 pairs: pd.DataFrame, pc1_pairs: pd.DataFrame,
                 results_dir: Path = RESULTS_DIR) -> None:
    """Write each window's tables: ``{window}_states.parquet``, one row per
    (fiber, state); ``{window}_cohorts.csv``, one row per cohort CCA; and the
    pairwise ρ tests, ``{window}_rho.csv`` against the DDM parameters and
    ``{window}_pc1_rho.csv`` against behavioral PC1."""
    results_dir.mkdir(parents=True, exist_ok=True)
    for window in WINDOWS:
        states[states['window'] == window].to_parquet(
            results_dir / f'{window}_states.parquet', index=False)
        for name, table in [('cohorts', cohorts), ('rho', pairs),
                            ('pc1_rho', pc1_pairs)]:
            table[table['window'] == window].to_csv(
                results_dir / f'{window}_{name}.csv', index=False)


def draw_contrast_coding(axes: np.ndarray, states: pd.DataFrame,
                         label_size: float | None = None,
                         marker_size: float = 16) -> None:
    """Contrast coefficient against PC1, one axes per ``CONTRAST_PANEL_TARGETS``
    cohort, each with its own y-range; one line per fiber and window, in the
    window's ``CONTRAST_WINDOWS`` color and marker, states colored by their
    within-mouse PC1 rank (``ddm_hmm_overview.engagement_ranks``). Drawn here
    and into the COSYNE figure's panel.

    ``states`` is every ``CONTRAST_WINDOWS`` window's ``{window}_states``
    table, concatenated: one row per (window, fiber, state), with
    ``FIBER_KEYS``, ``state``, ``PC1`` and each window's contrast feature.
    ``label_size`` sets the shared x-label's font size (matplotlib's default
    when None), ``marker_size`` the state markers' area in points².
    """
    ranks = engagement_ranks(states.rename(columns={'subject': 'mouse'}))
    cells = states.assign(
        recording=_fiber_ids(states),
        point_color=states.merge(
            ranks.rename(columns={'mouse': 'subject'}),
            on=['subject', 'state'], how='left')['rank'].set_axis(
                states.index).map(lambda r: STATE_RANK_COLORS[r - 1]))
    for ax, target_nm in zip(axes, CONTRAST_PANEL_TARGETS):
        for window, (feature, color, marker, alpha) in CONTRAST_WINDOWS.items():
            cell = cells[(cells['target_NM'] == target_nm)
                         & (cells['window'] == window)]
            cell = cell.assign(value=cell[feature])
            draw_state_encoding_panel(
                ax, cell, 'PC1', color, dict.fromkeys(cell['recording'], marker),
                cell['point_color'], marker_size, alpha)
        ax.axhline(0, color='gray', linestyle='--', linewidth=0.5)
        ax.set_title(target_nm, color=TARGETNM_COLORS[target_nm])
    axes[0].set_ylabel('Contrast coefficient')
    axes[0].figure.supxlabel('PC1: disengagement', fontsize=label_size)
    axes[0].figure.legend(handles=[
        Line2D([], [], color=color, marker=marker, markersize=3, alpha=alpha,
               label=f'{window} responses')
        for window, (_, color, marker, alpha) in CONTRAST_WINDOWS.items()],
        frameon=False, loc='outside upper right', ncols=2, handlelength=1,
        columnspacing=1)


def plot_pc1_contrast(states: pd.DataFrame) -> plt.Figure:
    """``draw_contrast_coding`` in a figure of its own."""
    fig, axes = plt.subplots(1, len(CONTRAST_PANEL_TARGETS), squeeze=False,
                             figsize=(3.2 * len(CONTRAST_PANEL_TARGETS), 3.2),
                             layout='constrained')
    draw_contrast_coding(axes[0], states)
    return fig


def plot_figures(results_dir: Path = RESULTS_DIR) -> None:
    """Draw each window's figures from its saved tables alone: the CCA summary
    to ``FIGURES_DIR / '{window}.svg'`` and the pairwise ρ grids to
    ``{window}_rho.svg`` (DDM parameters) and ``{window}_pc1_rho.svg``
    (behavioral PC1); then every window's PC1 test in one panel,
    ``pc1_panel.svg``, the model-based counterpart of the COSYNE figure's
    panel F, and the stimulus and feedback contrast coefficients against
    PC1, ``pc1_contrast.svg``."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    figures = {}
    for window in WINDOWS:
        figures[window] = plot_cohort_cca_summary(
            pd.read_parquet(results_dir / f'{window}_states.parquet'),
            pd.read_csv(results_dir / f'{window}_cohorts.csv'),
            MODELS[window][1], PARAMS, window)
        for name, params in [('rho', PARAMS), ('pc1_rho', ['PC1'])]:
            figures[f'{window}_{name}'] = plot_pair_rho_grid(
                pd.read_csv(results_dir / f'{window}_{name}.csv'),
                MODELS[window][1], params, window)
    figures['pc1_contrast'] = plot_pc1_contrast(pd.concat(
        [pd.read_parquet(results_dir / f'{window}_states.parquet')
         for window in CONTRAST_WINDOWS], ignore_index=True))
    figures['pc1_panel'] = plot_pc1_panel(
        pd.concat([pd.read_csv(results_dir / f'{window}_pc1_rho.csv')
                   for window in WINDOWS]), PANEL_FEATURES)
    for name, fig in figures.items():
        fig.savefig(FIGURES_DIR / f'{name}.svg', bbox_inches='tight')
        plt.close(fig)


def fit_all(group: PhotometrySessionGroup, pc1: pd.DataFrame
            ) -> tuple[pd.DataFrame, ...]:
    """Fit and center, then run the CCAs and the pairwise ρ tests over
    the group's sessions.

    A session without a stored K-state fit raises in ``group.process`` and
    drops out. ``pc1`` (``behavioral_pc1``) is joined on by mouse and state.
    Returns ``cohort_cca``'s ``(states, cohorts)`` and ``pair_correlations``'
    tables against the DDM parameters and against ``PC1``.
    """
    results = [result for result in group.process(load_session_measures, k=K)
               if result is not None]
    rows = center_params(fiber_state_rows(results)).merge(
        pc1, on=['subject', 'state'], how='left')
    return (*cohort_cca(rows), pair_correlations(rows),
            pair_correlations(rows, params=['PC1']))


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--plot-only', action='store_true',
        help="redraw the figures from the saved tables without fitting")
    return parser.parse_args(argv)


def main(one=None, plot_only: bool = False) -> None:
    """Write both windows' tables over the responses analysis's sessions, then
    draw their figures; ``plot_only`` skips straight to the figures.

    One group, scoped twice as ``ddm_hmm_overview.main`` scopes it: first its
    behavioral pass (``BEHAVIOR_QC_BLOCKERS``, no photometry QC), over which
    PC1 is computed, then its neural pass (default QC blockers, target-NM and
    photometry-QC filters on), over which everything else is fitted.
    """
    if not plot_only:
        if one is None:
            one = _get_default_connection()
        group = PhotometrySessionGroup.from_catalog(
            pd.read_parquet(SESSIONS_FPATH), one=one, h5_dir=SESSIONS_H5_DIR)
        group.filter_sessions(session_types=('biased', 'ephys'),
                              qc_blockers=BEHAVIOR_QC_BLOCKERS,
                              photometry_qc=False)
        group.deduplicate()
        pc1 = behavioral_pc1([fit for fit in group.process(load_session_states, k=K)
                              if fit is not None])
        group.filter_sessions(session_types=('biased', 'ephys'))
        group.deduplicate()
        states, cohorts, pairs, pc1_pairs = fit_all(group, pc1)
        write_tables(states, cohorts, pairs, pc1_pairs)
        print(f"Wrote {len(states)} (window, fiber, state) rows, "
              f"{len(cohorts)} cohort CCAs and {len(pairs) + len(pc1_pairs)} "
              f"pairwise ρ tests to {RESULTS_DIR}")
    plot_figures()
    print(f"Wrote figures to {FIGURES_DIR}")


if __name__ == '__main__':
    main(plot_only=parse_args().plot_only)
