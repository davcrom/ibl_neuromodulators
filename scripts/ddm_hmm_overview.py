"""DDM-HMM overview.

Reads each mouse's collaborator-fitted drift-diffusion + hidden-Markov model
(DDM-HMM) states from the session store (`hmm/ddm-k{DDM_HMM_K}`) and writes one
behavioral figure per mouse to ``figures/ddm-hmm/behavior/{subject}.svg``, 3x2:

1. Per-state posterior histograms + assigned-state occupancy.
2. Per-state dwell-time distributions.
3. Per-state psychometric curves, empirical points with the fitted overlay.
4. Per-state chronometric curves (median RT by outcome and stimulus side).
5. Per-state posterior traces around L->R block switches.
6. The same around R->L block switches.

It writes one neural figure per recording — a mouse's fiber in one target-NM
and hemisphere, pooled over sessions —
``figures/ddm-hmm/neural/{subject}_{target_NM}_{hemisphere}.svg`` (no
hemisphere suffix where the fiber has none),
3x5, one row per ``config.RESPONSES`` window (baseline, stimulus, feedback):

1. The measure's change around entry into each state, one line per state.
2. The measure's ridge kernel on the state posteriors at lags
   ``-KERNEL_WINDOW … +KERNEL_WINDOW``, one line per state, shaded with the
   weight's standard error. The other panels read against an assigned state;
   this one regresses on the posteriors themselves, so it stands whether or
   not a trial's state is crisp.
3-5. Per-state violins of each session's difference in that measure between
   two levels of a trial variable (``STATE_CONTRASTS``: correct − incorrect,
   contralateral − ipsilateral stimulus, 100 % − 6.25 % contrast), in units of
   the session's own spread over those two levels' trials.

Two across-recording neural figures per target-NM cohort plot each
(recording, DDM state)'s mean response, outcome difference,
side difference and contrast difference, over the recording's trials in that
state pooled across sessions, one row per window, each recording's
states joined by a line in x order.
``figures/ddm-hmm/encoding/raw/{target_NM}.svg`` plots them against the
state's ``k``, its bias toward the fiber's contralateral side (``a0``,
flipped for right fibers; a fiber without a hemisphere is coded as left,
so its bias and contra − ipsi both read rightward) and bias
strength ``|a0 − 0.5|``, one block each.
``figures/ddm-hmm/encoding/pca/{target_NM}.svg`` plots them against the state's PC1 and
PC2 of ``B``, ``k`` and ``|a0 − 0.5|``, each centered within mouse, from one
PCA over every fitted mouse; each block's label lists its loadings. Every
panel carries a within-recording Spearman rho (values centered on their
recording's mean), its repeated-measures p-value (t test on points −
recordings − 1 degrees of freedom), and its
Benjamini–Hochberg q-value over the figure's panels; a panel with q < 0.05 is
bold, starred and framed.

It also writes one across-mouse figure,
``figures/ddm-hmm/ddm_param_scatter.svg``: a 3D scatter of every mouse's
per-state raw ``B``, ``k`` and ``|a0 − 0.5|``, with one 2D scatter per
parameter pair beneath it, one point per (mouse, DDM state) and one color per
NM target (``NM``).

The ``PhotometrySessionGroup`` is the source of truth for which sessions are in
scope, and the two per-mouse figures do not share one: the behavioral figures
take the fit's scope (``BEHAVIOR_QC_BLOCKERS``, no photometry QC), the neural
figures the responses analysis's, so a mouse whose recordings fail photometry
QC has a behavioral figure and no neural one. Each session's stored trials are
joined to its stored fit through ``group.process``; a session with no fit for
``DDM_HMM_K`` raises there and drops out. The fit's no-response state and
trials are removed here, never in the store.

The population figures' tables are saved to ``results/ddm-hmm/``:
``encoding_values.parquet``, one row per (recording, state, measure, quantity)
plotted, and ``encoding_stats.csv``, one row per panel (``target_NM``,
``block`` raw/pca, ``param``, ``measure``, ``quantity``, ``rho``,
``p_value``, ``q_value``).

Usage:
    python scripts/ddm_hmm_overview.py
    python scripts/ddm_hmm_overview.py --show   # rotate the 3D scatter by hand
"""
import argparse
from collections.abc import Callable

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from iblnm.config import (
    BEHAVIOR_QC_BLOCKERS, DDM_HMM_FIGURES_DIR, DDM_HMM_K, DDM_HMM_RESULTS_DIR,
    NM_COLORS, PSYCHOMETRIC_LAPSE_PRIOR, RESPONSES,
    SESSIONS_FPATH, SESSIONS_H5_DIR, STIM_ONSET_EVENT, TARGETNM_COLORS,
)
from iblnm.analysis import (
    add_fdr_qvalues, fit_lagged_kernels, repeated_measures_spearman,
    normalized_outcome_difference, principal_component_scores,
    state_dwell_times, switch_indexers, transition_traces,
)
from iblnm.data import PhotometrySession, PhotometrySessionGroup, trial_mask
from iblnm.io import _get_default_connection
from iblnm.task import (
    PSYCHOMETRIC_PARAMS, add_relative_contrast, fit_psychometric,
)
from iblnm.vis import (
    plot_state_behavior, plot_state_encoding_population, plot_state_neural,
    plot_state_param_scatter,
)

# probabilityLeft (prev, cur) pairs defining each block-transition type.
BLOCK_TRANSITIONS = {'L->R': (0.8, 0.2), 'R->L': (0.2, 0.8)}
BLOCK_WINDOW = 15  # half-window in trials around a transition (spec Decision)
BLOCK_BASELINE = 5  # trials before a transition defining the Δ-posterior baseline
SWITCH_WINDOW = 5  # half-window in trials around a state switch
SWITCH_BASELINE = 2  # trials before a switch defining the Δ-measure baseline
# feedbackType -> outcome label; splits the chronometric curves.
OUTCOMES = {'correct': 1, 'incorrect': -1}
# The DDM parameters read from each fit's attrs, with their plain-English names.
PARAM_LABELS = {'B': 'B (bound)', 'k': 'k (drift-rate gain)', 'a0': 'a₀ (bias)'}
# The `config.RESPONSES` entries measured per trial, in figure row order, with
# their plain-English names.
MEASURE_LABELS = {'baseline': 'pre-stimulus baseline',
                  'stimulus': 'stimulus response',
                  'feedback': 'feedback response'}
# The two-level trial contrasts drawn as per-state violins: column, the level
# subtracted from, the level subtracted, and the panel title. Only the two
# levels' trials enter a cell, so its SD is theirs alone.
STATE_CONTRASTS = {
    'outcome': ('feedbackType', 1, -1, 'correct − incorrect (SD)'),
    'side': ('side', 'contra', 'ipsi', 'contra − ipsi stimulus (SD)'),
    'contrast': ('contrast', 100.0, 6.25, '100 % − 6.25 % contrast (SD)'),
}
# What one violin point is: one session's recording of one target-NM in one
# state, so a mouse recorded from two target-NMs keeps them apart.
CONTRAST_CELL = ['eid', 'target_NM', 'state']
# What one population-figure point is: one recording in one state, its
# sessions' trials pooled, since the state matches trials across sessions.
POPULATION_CELL = ['target_NM', 'state']
# Trials of each level a cell needs to yield a violin point.
MIN_OUTCOME_TRIALS = 5
# What the population figure plots per (mouse, target-NM, state), in column
# order: the mean response, then the STATE_CONTRASTS differences named here.
POPULATION_QUANTITIES = {'magnitude': 'mean response',
                         'outcome': 'correct − incorrect (SD)',
                         'side': 'contra − ipsi stimulus (SD)',
                         'contrast': '100 % − 6.25 % contrast (SD)'}
# The DDM parameters the population figure plots against, one block each.
POPULATION_PARAMS = {'k': 'k', 'contra_bias': 'contralateral bias',
                     'abs_bias': '|a₀ − 0.5|'}
# The DDM parameters the PCA runs on and the parameter scatter plots raw, with
# their names in the PC block labels and on the scatter's axes.
# Bias enters as its strength, |a0 − 0.5|: many mice hold states biased each
# way, and the components should carry how biased a state is, not to which side.
# k comes first, so it is the x-axis of the scatter's 3D axes and first two pairs.
PCA_PARAMS = {'k': 'k', 'B': 'B', 'abs_bias': '|a₀ − 0.5|'}
# Half-window in trials of the posterior kernels, and their ridge penalty.
# Narrower than SWITCH_WINDOW: the median state run is ~2 trials, so the
# outer lags of a wider kernel sit in neighbouring states.
KERNEL_WINDOW = 3
KERNEL_ALPHA = 1.0
# What one measured row is, before the three measures are pivoted apart: one
# fiber's response on one trial.
MEASURE_KEYS = ['trial', 'target_NM', 'brain_region', 'hemisphere']
# What one recording is within a mouse: its fiber, named by target-NM and
# hemisphere and pooled over sessions. The neural figures, the population
# lines and the within-recording statistics all take this unit.
RECORDING_KEYS = ['target_NM', 'hemisphere']


def load_session_states(ps: PhotometrySession, k: int) -> dict:
    """One session's stored trials joined to its stored K-state fit.

    For ``group.process``. The fit's per-trial columns join the stored trials
    on ``trial``; a column both carry keeps the trials' value, because the fit
    codes some of them differently (new-format ``choice`` is sign-flipped). A
    trial the fit does not hold is dropped by the join, after
    ``extract_trial_timings`` has added the timings and the trial history
    (``iti``, ``previous_outcome``) from the full stored sequence.

    Parameters
    ----------
    ps : PhotometrySession
        The session, addressing its file in the store.
    k : int
        Number of DDM states in the fit to read.

    Returns
    -------
    dict
        ``{'trials': DataFrame, 'attrs': dict}``: the joined per-trial frame,
        carrying ``eid``, ``subject`` and the session's NM target ``NM``, and
        the fit's run summary and parameters.

    Raises
    ------
    KeyError
        The session holds no fit for ``k`` (from ``load_hmm``).
    """
    ps.load_h5(groups=['trials'])
    ps.extract_trial_timings()
    fit = ps.load_hmm(k)
    fit_columns = ['trial', *fit['trials'].columns.difference(ps.trials.columns)]
    frame = ps.trials.merge(fit['trials'][fit_columns], on='trial')
    return {'trials': frame.assign(eid=ps.eid, subject=ps.subject, NM=ps.NM),
            'attrs': fit['attrs']}


def load_session_measures(ps: PhotometrySession, k: int) -> dict:
    """One session's trials, its stored fit, and its three response measures.

    For ``group.process``. Extends :func:`load_session_states` with one column
    per :data:`MEASURE_LABELS` entry, measured off the stored photometry
    response cut with that ``config.RESPONSES`` entry's window, masking
    chronology and baseline rule — the measurement
    ``scripts/response_encoding.py`` fits its models on. A session recording from two
    fibers contributes each trial twice, once per fiber, since the measures are
    the fiber's and the trial columns are the session's. A fit column named like
    a measure is dropped for the measure, as the stored trials' columns win over
    the fit's in :func:`load_session_states`.

    Parameters
    ----------
    ps : PhotometrySession
        The session, addressing its file in the store.
    k : int
        Number of DDM states in the fit to read.

    Returns
    -------
    dict
        ``{'trials': DataFrame, 'attrs': dict}``: the joined per-trial frame,
        one row per fiber x trial and carrying ``brain_region``,
        ``hemisphere``, ``target_NM`` and the stimulus ``side`` relative to
        that fiber (``'contra'``/``'ipsi'``, from
        :func:`iblnm.task.add_relative_contrast`), and the fit's run summary
        and parameters.

    Raises
    ------
    KeyError
        The session holds no fit for ``k`` (from ``load_hmm``).
    ValueError
        Nothing was measured: the response cut holds none of the session's
        recordings, or none of the fit's trials. The session contributes no
        neural figure and is skipped rather than carried as an empty frame.
    """
    fit = load_session_states(ps, k)
    ps.load_responses('photometry')
    magnitudes = []
    for measure, entry in ((measure, RESPONSES[measure])
                           for measure in MEASURE_LABELS):
        # Each call overwrites the session's magnitudes, so the columns this
        # one needs are taken before the next entry is measured.
        measured = ps.extract_response_magnitudes(
            entry['window'], entry['masking_events'], entry['baseline_correct'],
            events=[entry['event']])
        magnitudes.append(measured[[*MEASURE_KEYS, 'response']]
                          .assign(measure=measure))
    measures = (pd.concat(magnitudes, ignore_index=True)
                .pivot(index=MEASURE_KEYS, columns='measure', values='response')
                .reset_index())
    # The old format's fit carries a `stimulus` column of its own — the
    # collaborator's stimulus-side coding, unused here — which the measure of
    # that name would otherwise suffix into `stimulus_x`/`stimulus_y`.
    collides = [measure for measure in MEASURE_LABELS if measure in fit['trials']]
    frame = fit['trials'].drop(columns=collides).merge(measures, on='trial')
    if frame.empty:
        raise ValueError(
            f"no measured trial for eid {ps.eid}: the session has no recording "
            f"the response cut holds, or none of the fit's trials")
    return {'trials': add_relative_contrast(frame), 'attrs': fit['attrs']}


def behavioral_frame(
    fit_trials: pd.DataFrame, attrs: dict
) -> tuple[pd.DataFrame, list[int]]:
    """Strip the no-response state from one session's joined fit frame.

    Parameters
    ----------
    fit_trials : pandas.DataFrame
        One session's trials joined to its fit (``load_session_states``).
        New-format fits carry ``omission`` and ``viterbi_state``; old-format
        fits carry ``map_state`` and no no-response state.
    attrs : dict
        The fit's attrs: a per-state ``state`` array and, new format only, a
        matching ``kind`` array (``'ddm'`` or ``'omission'``).

    Returns
    -------
    frame : pandas.DataFrame
        No-response trials dropped; ``state`` holds the assigned state
        (``viterbi_state`` where the fit carries it, else ``map_state``); the
        no-response state's ``p_state_{i}`` column dropped.
    labels : list of int
        The DDM states, ascending.
    """
    # Old-format fits carry no `kind`, and so no no-response state.
    no_response = [int(state) for state, kind
                   in zip(attrs['state'], attrs.get('kind', []))
                   if kind == 'omission']
    if 'omission' in fit_trials:
        fit_trials = fit_trials[~fit_trials['omission'].astype(bool)]
    assigned = 'viterbi_state' if 'viterbi_state' in fit_trials else 'map_state'
    frame = fit_trials.drop(columns=[f'p_state_{state}' for state in no_response])
    frame = frame.assign(state=frame[assigned].astype(int))
    labels = sorted(int(state) for state in attrs['state']
                    if state not in no_response)
    return frame, labels


def state_params(subject: str, attrs: dict) -> pd.DataFrame:
    """One mouse's per-state DDM parameters, the no-response state removed.

    Parameters
    ----------
    subject : str
        The mouse the fit belongs to; becomes the ``mouse`` column.
    attrs : dict
        The fit's attrs, carrying one array per parameter indexed by state:
        ``state`` and the :data:`PARAM_LABELS` keys, plus, new format only, a
        matching ``kind`` array (``'ddm'`` or ``'omission'``). The no-response
        state's DDM parameters are NaN, so it is dropped; old-format attrs
        carry no ``kind`` and no such state, and keep every row.

    Returns
    -------
    pandas.DataFrame
        One row per DDM state, columns ``['mouse', 'state', *PARAM_LABELS]``.
    """
    frame = pd.DataFrame({'mouse': subject, 'state': attrs['state'],
                          **{param: attrs[param] for param in PARAM_LABELS}})
    kind = attrs.get('kind')
    return frame if kind is None else frame[kind != 'omission'].reset_index(drop=True)


def build_state_param_table(mouse_frame: pd.DataFrame) -> pd.DataFrame:
    """Per-state psychometric fit for one mouse.

    Groups the mouse's trials by assigned state and fits, per state, the
    probit psychometric function (via :func:`fit_psychometric`, pooling across
    ``probabilityLeft`` blocks) to its go trials (``choice != 0``). Feeds the
    fitted overlay of the psychometric panel.

    Parameters
    ----------
    mouse_frame : pandas.DataFrame
        One mouse's concatenated :func:`behavioral_frame` output. Must carry
        ``state``, ``choice`` and ``signed_contrast``.

    Returns
    -------
    pandas.DataFrame
        One row per state, columns ``['state', 'alpha', 'beta', 'gamma_left',
        'gamma_right']``. NaN where a state's fit raises, as one with no go
        trial does.
    """
    rows = []
    for state, trials in mouse_frame.groupby('state'):
        go = trials[trial_mask(trials, choice=('!=', 0))]
        try:
            psych = fit_psychometric(go, PSYCHOMETRIC_LAPSE_PRIOR)
        except (ValueError, RuntimeError):
            psych = {}
        rows.append({'state': int(state),
                     **{param: psych.get(param, np.nan)
                        for param in PSYCHOMETRIC_PARAMS}})
    return pd.DataFrame(rows)


def _state_curves(
    mouse_frame: pd.DataFrame, param_table: pd.DataFrame
) -> dict[str, pd.DataFrame]:
    """Assemble one mouse's per-state psychometric + chronometric plot frames.

    Builds the long frames :func:`iblnm.vis.draw_state_psychometric` and
    :func:`iblnm.vis.draw_state_chronometric` consume: the psychometric frame
    combines empirical P(choose right) per signed contrast with the fitted
    params from ``param_table``; the chronometric frame is the empirical median
    RT per signed contrast, split by trial outcome correct/incorrect and by
    stimulus side (drawn as plain lines, no fit; sides are not connected).

    Returns
    -------
    dict of str to pandas.DataFrame
        ``{'psychometric', 'chronometric'}``; see the drawers' docstrings for
        the column layout.
    """
    params = param_table.set_index('state')
    psych_rows, chrono_rows = [], []
    for state, trials in mouse_frame.groupby('state'):
        state = int(state)
        p = params.loc[state]
        p_right = (trials['choice'] == -1).groupby(
            trials['signed_contrast']).mean()
        psych_rows += [
            {'state': state, 'signed_contrast': sc, 'p_right': pr,
             **p[PSYCHOMETRIC_PARAMS].to_dict()}
            for sc, pr in p_right.items()
        ]
        for outcome, feedback in OUTCOMES.items():
            outcome_trials = trials[trials['feedbackType'] == feedback]
            # Split by stimulus side so left/right lines are not connected and
            # zero contrast keeps a separate point per side (two dots at 0).
            for side in ('left', 'right'):
                side_trials = outcome_trials[outcome_trials['stim_side'] == side]
                median_rt = side_trials['rt'].groupby(
                    side_trials['signed_contrast']).median()
                chrono_rows += [
                    {'state': state, 'outcome': outcome, 'side': side,
                     'signed_contrast': sc, 'median_rt': rt}
                    for sc, rt in median_rt.items()
                ]
    return {'psychometric': pd.DataFrame(psych_rows),
            'chronometric': pd.DataFrame(chrono_rows)}


def _block_transition_indexers() -> dict[str, Callable[[pd.DataFrame], np.ndarray]]:
    """Block-transition indexers, one per :data:`BLOCK_TRANSITIONS` entry.

    Each indexer takes one eid's sub-frame and returns the positional row indices
    of the trials at which ``probabilityLeft`` steps from ``prev`` to ``cur``. The
    index is that of the first trial of the new block, so the initial 0.5 block
    never triggers a transition.
    """
    def indexer(prev: float, cur: float) -> Callable[[pd.DataFrame], np.ndarray]:
        def find_transitions(eid_df: pd.DataFrame) -> np.ndarray:
            p_left = eid_df['probabilityLeft'].to_numpy()
            return np.flatnonzero((p_left[:-1] == prev) & (p_left[1:] == cur)) + 1
        return find_transitions

    return {label: indexer(prev, cur)
            for label, (prev, cur) in BLOCK_TRANSITIONS.items()}


def _state_switch_traces(
    frame: pd.DataFrame, measures: list[str], window: int, baseline: int
) -> dict[str, dict[str, np.ndarray]]:
    """Δ traces of per-trial measures around entry into each state, for one mouse.

    Runs :func:`iblnm.analysis.transition_traces` over ``measures`` with one
    group per state present in ``frame``, then transposes its per-state result into a
    per-measure layout: one panel per measure, one line per entered state.

    Parameters
    ----------
    frame : pandas.DataFrame
        One mouse's fit trials, in trial order within each eid, carrying
        ``eid``, ``state`` and the ``measures`` columns.
    measures : list of str
        Measure columns, in the order the result is keyed.
    window : int
        Half-window in trials around each switch.
    baseline : int
        Number of pre-switch trials averaged as each window's own zero.

    Returns
    -------
    dict of str to dict of str to numpy.ndarray
        ``{measure: {'mean': arr, 'sem': arr}}`` with each ``arr`` of shape
        ``(2*window+1, n_entered_states)``, states stacked in ascending order so
        line colors follow state order. States never entered contribute no
        column; a mouse with no switch at all returns an empty dict.
    """
    states = sorted(frame['state'].unique().astype(int))
    traces = transition_traces(frame, measures,
                               switch_indexers('state', states), window, baseline)
    entered = [state for state in states if state in traces]
    if not entered:
        return {}
    return {
        measure: {stat: np.stack([traces[state][stat][:, col]
                                  for state in entered], axis=1)
                  for stat in ('mean', 'sem')}
        for col, measure in enumerate(measures)
    }


def _unconverged(attrs: dict) -> bool:
    """Whether a fit reports it did not converge; a blank (NaN) one does not."""
    converged = attrs.get('converged', np.nan)
    return not pd.isna(converged) and not converged


def behavior_panels(frame: pd.DataFrame) -> dict:
    """One mouse's inputs to :func:`iblnm.vis.plot_state_behavior`.

    Parameters
    ----------
    frame : pandas.DataFrame
        The mouse's concatenated :func:`behavioral_frame` output, in trial
        order within each eid.

    Returns
    -------
    dict
        ``states`` (``state`` + posterior columns), ``dwell`` (run lengths per
        eid), ``curves`` (psychometric + chronometric frames) and
        ``block_traces`` (each :data:`BLOCK_TRANSITIONS` label, in order, to its
        Δ-posterior traces, or ``None`` when the mouse never made it).
    """
    # The chronometric curves' RT, on the pipeline's onset clock rather than
    # the fit's own `rt`.
    frame = frame.assign(rt=frame['response_times'] - frame[STIM_ONSET_EVENT])
    posterior_cols = [c for c in frame.columns if c.startswith('p_state_')]
    traces = transition_traces(frame, posterior_cols,
                               _block_transition_indexers(),
                               BLOCK_WINDOW, BLOCK_BASELINE)
    return {
        'states': frame[['state', *posterior_cols]],
        'dwell': state_dwell_times(frame['state'].to_numpy(),
                                   frame['eid'].to_numpy()),
        'curves': _state_curves(frame, build_state_param_table(frame)),
        'block_traces': {label: traces.get(label) for label in BLOCK_TRANSITIONS},
    }


def neural_panels(frame: pd.DataFrame) -> dict:
    """One mouse's inputs to :func:`iblnm.vis.plot_state_neural`.

    Parameters
    ----------
    frame : pandas.DataFrame
        The mouse's concatenated :func:`behavioral_frame` output, built from
        :func:`load_session_measures`, in trial order within each eid.

    Returns
    -------
    dict
        ``traces`` (each measure's Δ around entry into a state, one line per
        entered state), ``differences`` (per :data:`STATE_CONTRASTS` entry,
        each measure's difference between the entry's two levels per
        :data:`CONTRAST_CELL`, in units of the cell's own SD over those two
        levels' trials) and ``kernels`` (each measure's ridge weights and their
        standard errors on the state posteriors at lags ``-KERNEL_WINDOW …
        +KERNEL_WINDOW``, one column per posterior in ascending state order).
    """
    measures = list(MEASURE_LABELS)
    posteriors = sorted((column for column in frame if column.startswith('p_state_')),
                        key=lambda column: int(column.rsplit('_', 1)[1]))
    return {
        'traces': _state_switch_traces(frame, measures, SWITCH_WINDOW,
                                       SWITCH_BASELINE),
        'differences': state_differences(frame, CONTRAST_CELL),
        'kernels': {
            measure: fit_lagged_kernels(frame, measure, posteriors, 'eid',
                                        KERNEL_WINDOW, KERNEL_ALPHA)
            for measure in measures},
    }


def state_differences(frame: pd.DataFrame, cell: list[str]) -> dict:
    """Each measure's :data:`STATE_CONTRASTS` differences, one per ``cell``.

    ``{contrast: {measure: frame}}``, each frame ``[*cell, measure]``: the
    difference between the contrast's two trial levels in units of the cell's
    SD over those two levels' trials, from
    :func:`iblnm.analysis.normalized_outcome_difference`. A cell short of
    :data:`MIN_OUTCOME_TRIALS` in either level is absent.
    """
    return {
        contrast: {
            measure: normalized_outcome_difference(
                frame[frame[column].isin([positive, negative])], measure, cell,
                column, positive, negative, MIN_OUTCOME_TRIALS)
            for measure in MEASURE_LABELS}
        for contrast, (column, positive, negative, _) in STATE_CONTRASTS.items()}


def state_encoding(frame: pd.DataFrame, params: pd.DataFrame) -> pd.DataFrame:
    """One recording's per-state population values, over its pooled trials.

    Each :data:`POPULATION_QUANTITIES` entry is taken per
    :data:`POPULATION_CELL` over every session's trials at once: the mean
    response for ``magnitude``, the :func:`state_differences` difference for a
    contrast. The state matches trials across sessions, and each session's
    signal is already z-scored, so the trials pool as one sample.

    Parameters
    ----------
    frame : pandas.DataFrame
        The recording's :func:`neural_panels` input: one row per trial,
        carrying :data:`POPULATION_CELL`, the :data:`STATE_CONTRASTS` columns
        and one column per measure.
    params : pandas.DataFrame
        The mouse's :func:`state_params`: ``mouse``, ``state`` and the DDM
        parameters.

    Returns
    -------
    pandas.DataFrame
        One row per (target-NM, state, quantity, measure): ``value`` plus every
        ``params`` column of the state.
    """
    magnitudes = (frame.groupby(POPULATION_CELL)[list(MEASURE_LABELS)].mean()
                  .reset_index().melt(POPULATION_CELL, var_name='measure')
                  .assign(quantity='magnitude'))
    differences = state_differences(frame, POPULATION_CELL)
    contrasts = [cells.rename(columns={measure: 'value'})
                 .assign(measure=measure, quantity=quantity)
                 for quantity in POPULATION_QUANTITIES if quantity in differences
                 for measure, cells in differences[quantity].items()]
    return (pd.concat([magnitudes, *contrasts], ignore_index=True)
            .merge(params, on='state'))


def contra_bias(params: pd.DataFrame, hemisphere: str) -> pd.DataFrame:
    """Add ``contra_bias``: a state's bias toward the fiber's contralateral side.

    ``a0`` above 0.5 is a rightward bias, so it is contralateral to a left
    fiber and kept as is, and ipsilateral to a right fiber and flipped to
    ``1 − a0``. This puts bias on the same fiber-relative footing as the
    contra − ipsi differences it is plotted against. A fiber with no
    hemisphere (the midline DR-5HT fibers) is coded as left, as
    :func:`iblnm.task.add_relative_contrast` codes its contra − ipsi, so for
    those fibers both axes read right versus left.
    """
    sign = -1.0 if hemisphere == 'r' else 1.0
    return params.assign(contra_bias=0.5 + sign * (params['a0'] - 0.5))


def param_components(params: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    """Place every mouse's states on the leading PCs of their DDM parameters.

    Each :data:`PCA_PARAMS` column is centered within mouse, so a mouse's
    states are compared with each other rather than with another mouse's. The
    PCA then z-scores the pooled columns; the pooled mean is already 0, so that
    divides each by its SD over every mouse's states. Neither rate is logged:
    a few states have ``k`` near 0, and ``log10 k`` would let them define the
    components. One PCA over all mice means a PC is the same axis in every
    cohort's figure.

    Parameters
    ----------
    params : pandas.DataFrame
        Every mouse's per-state rows, ``['mouse', 'state', *PARAM_LABELS]``,
        concatenated from :func:`state_params`.

    Returns
    -------
    params : pandas.DataFrame
        The input plus ``abs_bias`` (``|a0 − 0.5|``, bias strength whatever
        its direction), ``PC1`` and ``PC2``.
    pc_labels : dict of str to str
        ``'PC1'``/``'PC2'`` -> block label listing the component's loadings.
    """
    params = params.assign(abs_bias=(params['a0'] - 0.5).abs())
    centered = (params.groupby('mouse')[list(PCA_PARAMS)]
                .transform(lambda column: column - column.mean()))
    scores, loadings = principal_component_scores(centered.to_numpy(),
                                                  n_components=2)
    pcs = [f'PC{i}' for i in range(1, len(loadings) + 1)]
    pc_labels = {pc: f"{pc} ({', '.join(f'{label} {weight:+.2f}' for label, weight
                                        in zip(PCA_PARAMS.values(), weights))})"
                 for pc, weights in zip(pcs, loadings)}
    return params.assign(**dict(zip(pcs, scores.T))), pc_labels


def engagement_ranks(values: pd.DataFrame) -> pd.DataFrame:
    """Rank each mouse's DDM states from most to least engaged.

    State labels are not aligned across mice, so states are compared by their
    position on PC1 (the disengagement axis: lower drift gain, higher bound,
    stronger bias) within the mouse. Rank 1 is the lowest PC1, the most
    engaged state.

    Parameters
    ----------
    values : pandas.DataFrame
        ``encoding_values.parquet`` rows (or any frame with ``mouse``,
        ``state`` and ``PC1``); a (mouse, state) may repeat.

    Returns
    -------
    pandas.DataFrame
        One row per (mouse, state): ``mouse``, ``state``, ``PC1``, ``rank``.
    """
    states = values[['mouse', 'state', 'PC1']].drop_duplicates(['mouse', 'state'])
    return states.assign(
        rank=states.groupby('mouse')['PC1'].rank(method='first').astype(int)
    ).reset_index(drop=True)


def encoding_stats(cohort: pd.DataFrame, param_labels: dict) -> pd.DataFrame:
    """Within-recording Spearman test of every panel of one encoding figure.

    Each panel — one ``param_labels`` parameter against one
    (measure, quantity) value — is tested with
    :func:`iblnm.analysis.repeated_measures_spearman` grouped by
    ``recording``: rho on values centered within recording, p from the t test
    on the repeated-measures degrees of freedom. The figure's
    panels are then corrected together (Benjamini–Hochberg), one family per
    figure, since each figure is read on its own.

    Parameters
    ----------
    cohort : pandas.DataFrame
        One cohort's population rows: ``recording``, ``measure``,
        ``quantity``, ``value`` and the ``param_labels`` columns.
    param_labels : dict
        The figure's block parameters; only the keys are read.

    Returns
    -------
    pandas.DataFrame
        One row per panel: ``param``, ``measure``, ``quantity``, ``rho``,
        ``p_value`` and ``q_value``; NaN where a panel has too few points.
    """
    rows = []
    for (measure, quantity), cell in cohort.groupby(['measure', 'quantity']):
        for param in param_labels:
            rho, p = repeated_measures_spearman(
                cell[param], cell['value'], cell['recording'])
            rows.append({'param': param, 'measure': measure,
                         'quantity': quantity, 'rho': rho, 'p_value': p})
    return add_fdr_qvalues(pd.DataFrame(rows))


def write_population(values: pd.DataFrame, pc_labels: dict[str, str]) -> int:
    """Save each cohort's two population figures and the tables behind them.

    Per target-NM, one figure against :data:`POPULATION_PARAMS` (``raw``) and
    one against the PCs (``pca``), each tested by :func:`encoding_stats`. The
    plotted values go to ``encoding_values.parquet`` and every panel's
    statistics to ``encoding_stats.csv``, both in ``DDM_HMM_RESULTS_DIR``.

    Parameters
    ----------
    values : pandas.DataFrame
        Every recording's :func:`state_encoding` rows, with ``recording``.
    pc_labels : dict of str to str
        ``'PC1'``/``'PC2'`` -> block label, from :func:`param_components`.

    Returns
    -------
    int
        Number of figures written.
    """
    blocks = {'raw': POPULATION_PARAMS, 'pca': pc_labels}
    stats = []
    for target_nm, cohort in values.groupby('target_NM'):
        for folder, param_labels in blocks.items():
            panel_stats = encoding_stats(cohort, param_labels)
            _save(plot_state_encoding_population(
                      cohort, target_nm, MEASURE_LABELS, POPULATION_QUANTITIES,
                      param_labels, TARGETNM_COLORS[target_nm], panel_stats),
                  f'encoding/{folder}/{target_nm}')
            stats.append(panel_stats.assign(target_NM=target_nm, block=folder))
    DDM_HMM_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    values.to_parquet(DDM_HMM_RESULTS_DIR / 'encoding_values.parquet', index=False)
    pd.concat(stats, ignore_index=True).to_csv(
        DDM_HMM_RESULTS_DIR / 'encoding_stats.csv', index=False)
    return len(stats)


def _save(fig: plt.Figure, name: str, keep_open: bool = False) -> None:
    """Save ``fig`` to ``DDM_HMM_FIGURES_DIR/{name}.svg``, then close it.

    ``name`` is a path relative to ``DDM_HMM_FIGURES_DIR`` and may name a
    sub-folder (``'encoding/raw/VTA-DA'``), which is created if absent.
    ``keep_open`` leaves the figure in matplotlib's registry so a later
    ``plt.show()`` can put it on screen — the parameter scatter is 3D and worth
    rotating by hand, where the flat figures are not.
    """
    path = DDM_HMM_FIGURES_DIR / f'{name}.svg'
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches='tight')
    if not keep_open:
        plt.close(fig)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--show', action='store_true',
        help="leave the 3D parameter scatter open for rotating by hand; the "
             "run blocks on the window until it is closed")
    return parser.parse_args(argv)


def _by_subject(results: list[dict]) -> dict[str, list[dict]]:
    """Group ``process`` results by the mouse their trials belong to.

    Mice come out in the order the store returned them; each mouse's sessions
    keep their relative order, which is the order their trials concatenate in.
    """
    subjects = dict.fromkeys(result['trials']['subject'].iloc[0]
                             for result in results)
    return {subject: [result for result in results
                      if result['trials']['subject'].iloc[0] == subject]
            for subject in subjects}


def main(one=None, show: bool = False) -> None:
    """Render each mouse's behavioral and neural K=`DDM_HMM_K` figures.

    Two passes over one group, differing in scope: the behavioral figures take
    every session the fit covers (``BEHAVIOR_QC_BLOCKERS``, no photometry QC),
    the neural figures only those the responses analysis admits, so a mouse's
    two figures need not rest on the same sessions and a mouse may have no
    neural figure at all.

    Parameters
    ----------
    one : ONE, optional
        Connection for offline H5 access; a default read-only connection is
        created when omitted.
    show : bool
        Keep the 3D parameter scatter on screen once every figure is written,
        and block until the window is closed.
    """
    if one is None:
        one = _get_default_connection()
    group = PhotometrySessionGroup.from_catalog(
        pd.read_parquet(SESSIONS_FPATH), one=one, h5_dir=SESSIONS_H5_DIR)
    group.filter_sessions(session_types=('biased', 'ephys'),
                          qc_blockers=BEHAVIOR_QC_BLOCKERS, photometry_qc=False)
    fits = [fit for fit in group.process(load_session_states, k=DDM_HMM_K)
            if fit is not None]

    params = []
    by_subject = _by_subject(fits)
    for subject, mouse_fits in by_subject.items():
        if any(_unconverged(fit['attrs']) for fit in mouse_fits):
            print(f"WARNING {subject}: K={DDM_HMM_K} fit did not converge")
        frame = pd.concat([behavioral_frame(fit['trials'], fit['attrs'])[0]
                           for fit in mouse_fits], ignore_index=True)
        panels = behavior_panels(frame)
        _save(plot_state_behavior(subject, panels['states'], panels['dwell'],
                                  panels['curves'], panels['block_traces']),
              f'behavior/{subject}')
        # Every session of a mouse carries the same fit's attrs and NM target.
        params.append(state_params(subject, mouse_fits[0]['attrs'])
                      .assign(NM=frame['NM'].iloc[0]))
        print(f"  {subject}: {len(mouse_fits)} sessions, {len(frame)} trials")

    # Every mouse's states on shared PC axes, so each cohort's PC figure reads
    # against another's. Built here because it needs every mouse's fit.
    params, pc_labels = param_components(pd.concat(params, ignore_index=True))
    _save(plot_state_param_scatter(params, PCA_PARAMS, NM_COLORS),
          'ddm_param_scatter', keep_open=show)

    # The responses analysis's scope: the target-NM and photometry-QC filters
    # the behavioral pass switches off, since the measures are read off the
    # recordings those filters admit.
    group.filter_sessions(session_types=('biased', 'ephys'))
    measured = [result
                for result in group.process(load_session_measures, k=DDM_HMM_K)
                if result is not None]

    measured_by_subject = _by_subject(measured)
    encoding = []
    n_recordings = 0
    for subject, sessions in measured_by_subject.items():
        frame = pd.concat([behavioral_frame(session['trials'],
                                            session['attrs'])[0]
                           for session in sessions], ignore_index=True)
        # One recording per fiber, pooled over sessions: its hemisphere fixes
        # which side is contralateral, so a bilateral mouse's fibers are
        # analysed apart. A fiber without a hemisphere carries a blank one.
        for (target_nm, hemisphere), recording in frame.groupby(
                RECORDING_KEYS, sort=False):
            panels = neural_panels(recording)
            names = [name for name in (subject, target_nm, hemisphere) if name]
            _save(plot_state_neural(' '.join(names), panels, MEASURE_LABELS,
                                    {contrast: entry[-1] for contrast, entry
                                     in STATE_CONTRASTS.items()},
                                    SWITCH_WINDOW, KERNEL_WINDOW),
                  f"neural/{'_'.join(names)}")
            label = f'{subject} {hemisphere}'.strip()
            encoding.append(
                state_encoding(recording,
                               contra_bias(params[params['mouse'] == subject],
                                           hemisphere))
                .assign(recording=label, hemisphere=hemisphere))
            n_recordings += 1
        print(f"  {subject}: {len(sessions)} measured sessions")

    n_population = (write_population(pd.concat(encoding, ignore_index=True),
                                     pc_labels) if encoding else 0)

    n_figures = len(by_subject) + n_recordings + n_population + 1
    print(f"Wrote {n_figures} figures to {DDM_HMM_FIGURES_DIR}")
    if show:
        print("Close the parameter-scatter window to finish.")
        plt.show()


if __name__ == '__main__':
    main(show=parse_args().show)
