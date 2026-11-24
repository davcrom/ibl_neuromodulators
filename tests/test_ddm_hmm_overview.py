"""Tests for scripts/ddm_hmm_overview.py assembly functions."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

import scripts.ddm_hmm_overview as ddm
from iblnm.data import PhotometrySession


# =========================================================================
# load_session_states
# =========================================================================

class _FitSession:
    """Stand-in session: stored trials plus one K's fit, read through the API."""

    def __init__(self, trials, fit, eid='e1', subject='M1', nm='DA'):
        self.eid, self.subject, self.NM = eid, subject, nm
        self._trials, self._fit = trials, fit

    def load_h5(self, groups=None):
        self.trials = self._trials

    def load_hmm(self, k):
        if k not in self._fit:
            raise KeyError(k)
        return self._fit[k]

    extract_trial_timings = PhotometrySession.extract_trial_timings


def test_load_session_states_joins_the_fit_on_trial_keeping_trial_columns():
    """Fit columns join on ``trial``; a shared column keeps the stored value.

    The fit's ``choice`` is sign-flipped against the store's, so the stored
    ``choice`` must survive the join. The fit's rows come in reverse order, so
    only a join on ``trial`` puts each state on its own trial.
    """
    trials = pd.DataFrame({'trial': [0, 1, 2], 'choice': [1, -1, 1]})
    fit_trials = pd.DataFrame({'trial': [2, 1, 0], 'choice': [-1, 1, -1],
                               'viterbi_state': [3, 2, 1]})
    attrs = {'state': np.array([1, 2, 3])}
    ps = _FitSession(trials, {4: {'trials': fit_trials, 'attrs': attrs}})

    fit = ddm.load_session_states(ps, k=4)

    frame = fit['trials']
    assert list(frame['choice']) == [1, -1, 1]
    assert list(frame['viterbi_state']) == [1, 2, 3]
    assert set(frame['eid']) == {'e1'} and set(frame['subject']) == {'M1'}
    assert set(frame['NM']) == {'DA'}
    assert fit['attrs'] is attrs


def test_load_session_states_takes_trial_history_before_the_fit_join():
    """``iti`` and ``previous_outcome`` read the trial before in the stored
    sequence, so a trial the fit does not hold still serves as the previous
    one of the trial after it."""
    trials = pd.DataFrame({
        'trial': [0, 1, 2],
        'stimOnTrigger_times': [10.0, 20.0, 30.0],
        'feedback_times': [11.0, 21.5, 31.0],
        'feedbackType': [1, -1, 1],
    })
    fit_trials = pd.DataFrame({'trial': [0, 2], 'viterbi_state': [1, 2]})
    ps = _FitSession(trials, {4: {'trials': fit_trials, 'attrs': {}}})

    frame = ddm.load_session_states(ps, k=4)['trials'].set_index('trial')

    assert frame.loc[2, 'iti'] == pytest.approx(30.0 - 21.5)
    assert frame.loc[2, 'previous_outcome'] == -1
    assert np.isnan(frame.loc[0, 'iti'])


# =========================================================================
# behavioral_frame
# =========================================================================

def _new_format_fit():
    """K=2 new-format session: states 1, 2 are DDM, state 3 is no-response.

    Trial 2 is the omission, assigned state 3 with posterior 1.0 there.
    ``map_state`` is absent, as in every new-format fit.
    """
    trials = pd.DataFrame({
        'trial': [0, 1, 2, 3],
        'omission': [False, False, True, False],
        'viterbi_state': [1, 2, 3, 2],
        'p_state_1': [0.9, 0.2, 0.0, 0.1],
        'p_state_2': [0.1, 0.8, 0.0, 0.9],
        'p_state_3': [0.0, 0.0, 1.0, 0.0],
    })
    attrs = {'state': np.array([1, 2, 3]),
             'kind': np.array(['ddm', 'ddm', 'omission'])}
    return trials, attrs


def test_behavioral_frame_strips_the_no_response_state_from_a_new_format_fit():
    """Omission rows and the omission posterior go; ``state`` is Viterbi's."""
    trials, attrs = _new_format_fit()

    frame, labels = ddm.behavioral_frame(trials, attrs)

    assert list(frame['trial']) == [0, 1, 3]
    assert list(frame['state']) == [1, 2, 2]
    assert 'p_state_3' not in frame.columns
    assert {'p_state_1', 'p_state_2'} <= set(frame.columns)
    assert labels == [1, 2]


def test_behavioral_frame_keeps_every_row_of_an_old_format_fit():
    """No ``omission``, no ``kind``: nothing dropped, ``state`` is the MAP state."""
    trials = pd.DataFrame({
        'trial': [0, 1, 2],
        'map_state': [2, 1, 2],
        'p_state_1': [0.3, 0.7, 0.4],
        'p_state_2': [0.7, 0.3, 0.6],
    })

    frame, labels = ddm.behavioral_frame(trials, {'state': np.array([1, 2])})

    assert list(frame['trial']) == [0, 1, 2]
    assert list(frame['state']) == [2, 1, 2]
    assert {'p_state_1', 'p_state_2'} <= set(frame.columns)
    assert labels == [1, 2]


# =========================================================================
# state_params
# =========================================================================

def test_state_params_drops_the_no_response_state_of_a_new_format_fit():
    """The `kind == 'omission'` row carries NaN DDM params and must not plot."""
    attrs = {'state': np.array([1, 2, 3]),
             'kind': np.array(['ddm', 'ddm', 'omission']),
             'B': np.array([1.0, 2.0, np.nan]),
             'k': np.array([3.0, 4.0, np.nan]),
             'a0': np.array([5.0, 6.0, np.nan])}

    params = ddm.state_params('M1', attrs)

    assert list(params['state']) == [1, 2]
    assert list(params['mouse']) == ['M1', 'M1']
    assert list(params['B']) == [1.0, 2.0]
    assert list(params['k']) == [3.0, 4.0]
    assert list(params['a0']) == [5.0, 6.0]


def test_state_params_keeps_every_state_of_an_old_format_fit():
    """Old-format attrs carry no `kind`, and so no no-response state."""
    attrs = {'state': np.array([1, 2, 3, 4]),
             'B': np.array([1.0, 2.0, 3.0, 4.0]),
             'k': np.array([1.0, 2.0, 3.0, 4.0]),
             'a0': np.array([1.0, 2.0, 3.0, 4.0])}

    params = ddm.state_params('M2', attrs)

    assert list(params['state']) == [1, 2, 3, 4]
    assert set(params['mouse']) == {'M2'}


# =========================================================================
# build_state_param_table, _state_curves
# =========================================================================

def _make_state_trials(state, p_choose_right, rt_base, rt_slope, seed):
    """Synthetic trials for one state with a known psychometric bias and RT slope.

    ``p_choose_right`` is the (contrast-independent) probability of choosing right
    (IBL ``choice == -1``), so a value far from 0.5 plants a strong choice bias.
    Reaction time is ``rt_base + rt_slope * |contrast|`` plus small noise, planting
    a known chronometric slope. Covers both stimulus sides at each of the five
    canonical contrasts. ``contrastLeft``/``contrastRight`` are carried as
    fractions with NaN off the stimulus side, matching the stored ONE table.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for contrast in [0, 6.25, 12.5, 25, 100]:
        for side in ['left', 'right']:
            n = 40
            signed = contrast if side == 'right' else -contrast
            choice = np.where(rng.random(n) < p_choose_right, -1, 1)
            correct_side = -1 if side == 'right' else 1
            rt = rt_base + rt_slope * contrast + rng.normal(0, 0.02, n)
            rows += [dict(state=state, choice=choice[i],
                          feedbackType=1 if choice[i] == correct_side else -1,
                          probabilityLeft=0.5, stim_side=side, contrast=contrast,
                          contrastLeft=contrast / 100 if side == 'left' else np.nan,
                          contrastRight=contrast / 100 if side == 'right' else np.nan,
                          signed_contrast=signed, rt=rt[i]) for i in range(n)]
    return pd.DataFrame(rows)


def test_build_state_param_table_recovers_per_state_param_signs():
    """Each state gets one row whose fitted psychometric bias matches the plant.

    State 1 chooses right most of the time (rightward bias, positive
    ``alpha``); state 2 is the mirror image (leftward bias, negative
    ``alpha``). Its no-go trials are dropped before the fit, which rejects them.
    """
    frame = pd.concat([
        _make_state_trials(1, p_choose_right=0.85, rt_base=1.0, rt_slope=-0.004,
                           seed=1),
        _make_state_trials(2, p_choose_right=0.15, rt_base=0.3, rt_slope=0.004,
                           seed=2),
    ], ignore_index=True)
    frame.loc[::7, 'choice'] = 0

    table = ddm.build_state_param_table(frame)

    assert list(table['state']) == [1, 2]
    by_state = table.set_index('state')
    assert by_state.loc[1, 'alpha'] > 0 > by_state.loc[2, 'alpha']
    assert by_state[['beta', 'gamma_left', 'gamma_right']].notna().all().all()


def test_build_state_param_table_leaves_unfittable_state_nan():
    """A state with no go trial cannot be fitted: its parameters are NaN."""
    frame = pd.concat([
        _make_state_trials(1, p_choose_right=0.85, rt_base=1.0, rt_slope=-0.004,
                           seed=1),
        _make_state_trials(2, p_choose_right=0.15, rt_base=0.3, rt_slope=0.004,
                           seed=2).assign(choice=0),
    ], ignore_index=True)

    by_state = ddm.build_state_param_table(frame).set_index('state')

    params = ['alpha', 'beta', 'gamma_left', 'gamma_right']
    assert by_state.loc[1, params].notna().all()
    assert by_state.loc[2, params].isna().all()


def test_state_curves_chronometric_median_rt_by_outcome_and_side():
    """Chronometric frame is median RT per (state, outcome, side); zero splits.

    Correct trials (feedbackType 1) resolve fast (0.3 s), incorrect (feedbackType
    -1) slow (0.9 s). Zero contrast appears on both sides (signed -0.0 left, +0.0
    right), so it yields two separate rows rather than one merged point.
    """
    rows = []
    for feedback, rt in [(1, 0.3), (-1, 0.9)]:
        for sc in [-100.0, -25.0, 25.0, 100.0]:
            rows += [{'state': 1, 'choice': 1, 'signed_contrast': sc,
                      'contrast': abs(sc), 'rt': rt, 'feedbackType': feedback,
                      'stim_side': 'left' if sc < 0 else 'right'}
                     for _ in range(3)]
        rows += [{'state': 1, 'choice': 1, 'signed_contrast': -0.0,
                  'contrast': 0.0, 'rt': rt, 'feedbackType': feedback,
                  'stim_side': 'left'} for _ in range(3)]
        rows += [{'state': 1, 'choice': 1, 'signed_contrast': 0.0,
                  'contrast': 0.0, 'rt': rt, 'feedbackType': feedback,
                  'stim_side': 'right'} for _ in range(3)]
    frame = pd.DataFrame(rows)
    param_table = pd.DataFrame({
        'state': [1], 'alpha': [0.0], 'beta': [0.05],
        'gamma_left': [0.05], 'gamma_right': [0.05],
    })

    chrono = ddm._state_curves(frame, param_table)['chronometric']

    assert set(chrono['outcome']) == {'correct', 'incorrect'}
    assert set(chrono['side']) == {'left', 'right'}
    corr = chrono.query("outcome == 'correct' and signed_contrast == -100")
    assert np.isclose(corr['median_rt'].iloc[0], 0.3)
    # Zero contrast keeps a row per side (two dots at 0), not one merged point.
    zero = chrono.query("outcome == 'correct' and signed_contrast == 0")
    assert len(zero) == 2
    assert set(zero['side']) == {'left', 'right'}


# =========================================================================
# _state_switch_traces
# =========================================================================

MEASURES = ['baseline', 'stimulus', 'feedback']


def _states_frame(eids, states, **measures):
    """Fit-trial frame carrying ``state`` and the three :data:`MEASURES` columns.

    Any measure left unspecified is filled with zeros, so a test only names the
    columns whose values it asserts on.
    """
    n = len(states)
    columns = {measure: measures.get(measure, np.zeros(n)) for measure in MEASURES}
    return pd.DataFrame({'eid': eids, 'state': states, **columns})


def test_state_switch_detection_is_per_eid():
    """A state change across a session boundary is not a switch.

    ``state`` steps 1 -> 2 exactly once, at the boundary between the two eids,
    so no state is ever entered and the mouse contributes no trace. The same
    sequence inside one eid is one switch into state 2 — and state 1, which
    only ever opens a session, is still not entered.
    """
    across = ddm._state_switch_traces(
        _states_frame(['e1', 'e1', 'e2', 'e2'], [1, 1, 2, 2]), MEASURES,
        window=1, baseline=1)
    within = ddm._state_switch_traces(
        _states_frame(['e1'] * 4, [1, 1, 2, 2]), MEASURES, window=1, baseline=1)

    assert across == {}
    assert set(within) == set(MEASURES)
    assert within['baseline']['mean'].shape == (3, 1)


def test_state_switch_traces_pool_over_the_origin_state():
    """Switches into a state pool into one line whatever they came from.

    ``state`` enters state 2 twice in one eid, once from 3 and once from 1.
    Both windows land in state 2's single column: their lag-0 baseline (0.0)
    deltas of 1.0 and 3.0 average to 2.0 with a finite SEM. Were the origin part
    of the key they would occupy two columns and each carry zero SEM.
    """
    frame = _states_frame(['e1'] * 5, [1, 3, 2, 1, 2],
                          baseline=[0.0, 0.0, 1.0, 0.0, 3.0])

    traces = ddm._state_switch_traces(frame, MEASURES, window=1, baseline=1)

    mean, sem = traces['baseline']['mean'], traces['baseline']['sem']
    assert mean.shape == (3, 3)  # states 1, 2 and 3 are each entered
    assert np.isclose(mean[1, 1], 2.0)  # column 1 is state 2
    assert np.isclose(sem[1, 1], 1.0)  # std([1, 3], ddof=1) / sqrt(2)


def test_state_switch_traces_stack_states_in_ascending_order():
    """Each measure gets one array whose columns are the states, low to high.

    Runs of three trials alternate between states 1 and 2, with every measure
    held at ``10 * state``. Entering state 2 is then a +10 step and entering
    state 1 a -10 step, so the sign at lag 0 says which column belongs to which
    state — the plotter colors columns positionally, so a swapped order would
    silently mismatch the state colors.
    """
    states = [1, 1, 1, 2, 2, 2] * 2
    frame = _states_frame(['e1'] * len(states), states,
                          **{measure: 10.0 * np.array(states)
                             for measure in MEASURES})

    traces = ddm._state_switch_traces(frame, MEASURES, ddm.SWITCH_WINDOW,
                                      ddm.SWITCH_BASELINE)

    assert set(traces) == set(MEASURES)
    for measure in MEASURES:
        mean = traces[measure]['mean']
        assert mean.shape == (2 * ddm.SWITCH_WINDOW + 1, 2)
        assert np.isclose(mean[ddm.SWITCH_WINDOW, 0], -10.0)  # column 0: state 1
        assert np.isclose(mean[ddm.SWITCH_WINDOW, 1], 10.0)  # column 1: state 2


def test_state_switch_traces_zero_the_two_trials_before_the_switch():
    """Δ is measured from the ``SWITCH_BASELINE`` trials just before the switch.

    ``baseline`` holds 0.0 through state 1 and 1.0 from the switch into state 2
    onward, so every pre-switch lag is 0 and every lag from the switch on is 1.
    """
    states = [1] * 6 + [2] * 6
    frame = _states_frame(['e1'] * len(states), states,
                          baseline=[0.0] * 6 + [1.0] * 6)

    traces = ddm._state_switch_traces(frame, MEASURES, ddm.SWITCH_WINDOW,
                                      ddm.SWITCH_BASELINE)

    mean = traces['baseline']['mean']
    assert mean.shape == (2 * ddm.SWITCH_WINDOW + 1, 1)  # only state 2 is entered
    assert np.allclose(mean[:ddm.SWITCH_WINDOW, 0], 0.0)
    assert np.allclose(mean[ddm.SWITCH_WINDOW:, 0], 1.0)


# =========================================================================
# load_session_measures
# =========================================================================

class _MeasureSession(_FitSession):
    """`_FitSession` that also measures one response magnitude per entry.

    Each ``extract_response_magnitudes`` call answers for the entry's own
    event, as the real method does, so the caller's per-measure loop gets a
    different column of values each time. ``responses_loaded`` records that the
    stored cut was read before any measurement.
    """

    def __init__(self, trials, fit, magnitudes, **kwargs):
        super().__init__(trials, fit, **kwargs)
        self._magnitudes = magnitudes
        self.responses_loaded = False

    def load_responses(self, modality):
        self.responses_loaded = True

    def extract_response_magnitudes(self, window, masking_events,
                                    baseline_correct, events=None):
        assert self.responses_loaded
        return self._magnitudes[events[0], window]


def _side_trials(trials):
    """Stored trials carrying the stimulus columns the side coding reads."""
    return pd.DataFrame({'trial': trials, 'stim_side': 'right',
                         'signed_contrast': 25.0})


def _magnitude_frame(trials, response, region='VTA', hemisphere='l'):
    """One event's magnitudes: one row per trial of one recording."""
    return pd.DataFrame({
        'trial': trials, 'target_NM': 'VTA-DA', 'brain_region': region,
        'hemisphere': hemisphere, 'event': 'x', 'response': response,
        'masked_fraction': 0.0,
    })


def test_load_session_measures_codes_stimulus_side_relative_to_the_fiber():
    """``side`` is contra/ipsi to each fiber's hemisphere, per recording row.

    Trial 0 shows a right stimulus, trial 1 a left one. For the left fiber the
    right stimulus is contralateral; for the right fiber it is ipsilateral.
    """
    trials = pd.DataFrame({'trial': [0, 1], 'stim_side': ['right', 'left'],
                           'signed_contrast': [25.0, -25.0]})
    fit_trials = pd.DataFrame({'trial': [0, 1], 'viterbi_state': [1, 2]})
    entries = {measure: ddm.RESPONSES[measure] for measure in ddm.MEASURE_LABELS}
    magnitudes = {
        (entry['event'], entry['window']): pd.concat(
            [_magnitude_frame([0, 1], [1.0, 2.0], region='VTA', hemisphere='l'),
             _magnitude_frame([0, 1], [3.0, 4.0], region='SNc', hemisphere='r')],
            ignore_index=True)
        for entry in entries.values()
    }
    ps = _MeasureSession(trials, {4: {'trials': fit_trials, 'attrs': {}}},
                         magnitudes)

    frame = ddm.load_session_measures(ps, k=4)['trials'].sort_values(
        ['brain_region', 'trial'])

    assert list(frame['brain_region']) == ['SNc', 'SNc', 'VTA', 'VTA']
    assert list(frame['side']) == ['ipsi', 'contra', 'contra', 'ipsi']


def test_load_session_measures_puts_one_column_per_measure_on_the_trials():
    """The three RESPONSES entries become three columns, aligned on ``trial``.

    The fit holds trials 0-2 and the magnitudes 1-3, so the inner joins keep
    trials 1 and 2 — and the magnitudes arrive in a different row order than
    the trials, so only a join on ``trial`` puts each value on its own trial.
    """
    trials = _side_trials([0, 1, 2]).assign(choice=[1, -1, 1])
    fit_trials = pd.DataFrame({'trial': [0, 1, 2], 'viterbi_state': [1, 2, 1]})
    entries = {measure: ddm.RESPONSES[measure] for measure in ddm.MEASURE_LABELS}
    magnitudes = {
        (entry['event'], entry['window']):
            _magnitude_frame([3, 2, 1], [30.0 + i, 20.0 + i, 10.0 + i])
        for i, entry in enumerate(entries.values())
    }
    ps = _MeasureSession(trials, {4: {'trials': fit_trials, 'attrs': {}}},
                         magnitudes)

    frame = ddm.load_session_measures(ps, k=4)['trials']

    assert list(frame['trial']) == [1, 2]
    assert set(ddm.MEASURE_LABELS) <= set(frame.columns)
    # Measure i's value on trial 1 is 10 + i, on trial 2 it is 20 + i.
    for i, measure in enumerate(ddm.MEASURE_LABELS):
        assert list(frame[measure]) == [10.0 + i, 20.0 + i]
    assert list(frame['brain_region']) == ['VTA', 'VTA']


def test_load_session_measures_keeps_one_row_per_recording_and_trial():
    """A two-fiber session contributes both fibers' measures, not one merged row."""
    trials = _side_trials([0, 1])
    fit_trials = pd.DataFrame({'trial': [0, 1], 'viterbi_state': [1, 2]})
    entries = {measure: ddm.RESPONSES[measure] for measure in ddm.MEASURE_LABELS}
    magnitudes = {
        (entry['event'], entry['window']): pd.concat(
            [_magnitude_frame([0, 1], [1.0, 2.0], region='VTA'),
             _magnitude_frame([0, 1], [3.0, 4.0], region='SNc')],
            ignore_index=True)
        for entry in entries.values()
    }
    ps = _MeasureSession(trials, {4: {'trials': fit_trials, 'attrs': {}}},
                         magnitudes)

    frame = ddm.load_session_measures(ps, k=4)['trials']

    assert len(frame) == 4
    assert sorted(frame['brain_region']) == ['SNc', 'SNc', 'VTA', 'VTA']


def test_load_session_measures_measure_wins_a_name_shared_with_the_fit():
    """A fit column named like a measure is dropped, not suffixed.

    The old format's posteriors carry a ``stimulus`` column (the collaborator's
    stimulus-side coding, unused here) that collides with the ``stimulus``
    measure; pandas would suffix both to ``stimulus_x``/``stimulus_y`` and the
    per-mouse figure would find neither.
    """
    trials = _side_trials([0, 1])
    fit_trials = pd.DataFrame({'trial': [0, 1], 'map_state': [1, 2],
                               'stimulus': [-1, 1]})
    entries = {measure: ddm.RESPONSES[measure] for measure in ddm.MEASURE_LABELS}
    magnitudes = {
        (entry['event'], entry['window']):
            _magnitude_frame([0, 1], [10.0 + i, 20.0 + i])
        for i, entry in enumerate(entries.values())
    }
    ps = _MeasureSession(trials, {4: {'trials': fit_trials, 'attrs': {}}},
                         magnitudes)

    frame = ddm.load_session_measures(ps, k=4)['trials']

    stimulus = list(ddm.MEASURE_LABELS).index('stimulus')
    assert list(frame['stimulus']) == [10.0 + stimulus, 20.0 + stimulus]
    assert not [column for column in frame.columns if column.endswith('_x')]


def test_load_session_measures_raises_when_nothing_was_measured():
    """A session with nothing measured fails loud rather than empty.

    Returning the empty frame would put a mouse with no measured trial into
    the per-mouse loop.
    """
    trials = pd.DataFrame({'trial': [0, 1]})
    fit_trials = pd.DataFrame({'trial': [0, 1], 'viterbi_state': [1, 2]})
    entries = {measure: ddm.RESPONSES[measure] for measure in ddm.MEASURE_LABELS}
    magnitudes = {(entry['event'], entry['window']): _magnitude_frame([], [])
                  for entry in entries.values()}
    ps = _MeasureSession(trials, {4: {'trials': fit_trials, 'attrs': {}}},
                         magnitudes)

    with pytest.raises(ValueError, match='e1'):
        ddm.load_session_measures(ps, k=4)


# =========================================================================
# neural_panels
# =========================================================================

def _contrast_frame():
    """Two sessions of one state each; every contrast's two levels differ by 2.

    Each session holds ten trials: five correct, contralateral, 100 % trials
    at 2.0 and five incorrect, ipsilateral, 6.25 % trials at 0.0 in every
    measure, so each contrast's normalized difference in every cell is
    2 / std([2]*5 + [0]*5, ddof=1) = 1.897.
    """
    rows = []
    for eid, state in [('e1', 1), ('e2', 2)]:
        for feedback, side, contrast, value in [(1, 'contra', 100.0, 2.0),
                                                (-1, 'ipsi', 6.25, 0.0)]:
            rows += [{'eid': eid, 'target_NM': 'VTA-DA', 'state': state,
                      'feedbackType': feedback, 'side': side,
                      'contrast': contrast,
                      'p_state_1': 0.9, 'p_state_2': 0.1,
                      **{measure: value for measure in ddm.MEASURE_LABELS}}
                     for _ in range(5)]
    return pd.DataFrame(rows)


def test_neural_panels_differences_are_per_contrast_session_and_state():
    """One frame per contrast and measure, one row per (eid, target-NM, state)."""
    panels = ddm.neural_panels(_contrast_frame())

    assert list(panels['differences']) == list(ddm.STATE_CONTRASTS)
    for contrast in ddm.STATE_CONTRASTS:
        assert set(panels['differences'][contrast]) == set(ddm.MEASURE_LABELS)
        differences = panels['differences'][contrast]['stimulus']
        assert list(differences['eid']) == ['e1', 'e2']
        assert list(differences['target_NM']) == ['VTA-DA', 'VTA-DA']
        assert list(differences['state']) == [1, 2]
        assert np.allclose(differences['stimulus'], 1.8974, atol=1e-4)
    # No state is ever entered within a session, so no mouse trace exists.
    assert panels['traces'] == {}


def test_neural_panels_contrast_ignores_intermediate_contrasts():
    """Only 100 % and 6.25 % trials enter the contrast difference."""
    frame = _contrast_frame()
    extra = frame[frame['contrast'] == 100.0].assign(contrast=25.0, stimulus=50.0)
    frame = pd.concat([frame, extra], ignore_index=True)

    differences = ddm.neural_panels(frame)['differences']['contrast']['stimulus']

    assert np.allclose(differences['stimulus'], 1.8974, atol=1e-4)


def test_neural_panels_kernels_span_the_states_and_kernel_lags():
    """One kernel per measure, a column per posterior, a row per kernel lag.

    The measure follows ``p_state_1`` one trial back, so its kernel peaks on
    that state at lag -1 — the posteriors themselves carry the fit, with no
    state assignment involved.
    """
    rng = np.random.default_rng(0)
    p1 = rng.random(400)
    frame = pd.DataFrame({
        'eid': 'e1', 'target_NM': 'VTA-DA', 'state': 1,
        'feedbackType': np.tile([1, -1], len(p1) // 2),
        'side': 'contra', 'contrast': 100.0,
        'p_state_1': p1, 'p_state_2': 1.0 - p1,
        **{measure: np.r_[np.nan, 2.0 * p1[:-1]]
           for measure in ddm.MEASURE_LABELS},
    })

    kernels = ddm.neural_panels(frame)['kernels']

    assert set(kernels) == set(ddm.MEASURE_LABELS)
    kernel = kernels['stimulus']['mean']
    assert kernel.shape == (2 * ddm.KERNEL_WINDOW + 1, 2)
    assert kernels['stimulus']['sem'].shape == kernel.shape
    peak = np.unravel_index(np.argmax(np.abs(kernel)), kernel.shape)
    assert peak == (ddm.KERNEL_WINDOW - 1, 0)


# =========================================================================
# state_encoding
# =========================================================================

def test_state_encoding_pools_the_fiber_trials_of_a_state_over_sessions():
    """One value per (target-NM, state, quantity, measure), over pooled trials.

    State 1 holds 5 contralateral trials at 2.0 in ``e1`` and 15 ipsilateral
    trials at 0.0 in ``e2``. Pooled, the mean is 0.5 (not the session average
    1.0), and contra − ipsi is 2.0 over the SD of all 20 trials, although no
    single session holds both sides. Each row carries its state's parameters.
    """
    values = [2.0] * 5 + [0.0] * 15
    frame = pd.DataFrame({
        'eid': ['e1'] * 5 + ['e2'] * 15, 'target_NM': 'VTA-DA', 'state': 1,
        'side': ['contra'] * 5 + ['ipsi'] * 15, 'feedbackType': 1,
        'contrast': 100.0,
        **{measure: values for measure in ddm.MEASURE_LABELS},
    })
    params = pd.DataFrame({'mouse': 'M1', 'state': [1, 2], 'B': [1.0, 2.0],
                           'k': [3.0, 4.0], 'a0': [0.4, 0.6]})

    table = ddm.state_encoding(frame, params)

    stimulus = table[table['measure'] == 'stimulus'].set_index('quantity')
    assert stimulus.loc['magnitude', 'value'] == pytest.approx(0.5)
    assert stimulus.loc['side', 'value'] == pytest.approx(2.0 / np.std(values, ddof=1))
    # One outcome and one contrast level only: no difference to take.
    assert set(stimulus.index) == {'magnitude', 'side'}
    assert set(table['mouse']) == {'M1'} and set(table['target_NM']) == {'VTA-DA'}
    assert set(table['k']) == {3.0} and set(table['a0']) == {0.4}


# =========================================================================
# main
# =========================================================================

def _session_fit(eid, subject, converged, nm='DA'):
    """One old-format session fit as `load_session_states` returns it."""
    trials = pd.DataFrame({
        'trial': [0, 1, 2], 'map_state': [1, 2, 1],
        'p_state_1': [0.9, 0.1, 0.8], 'p_state_2': [0.1, 0.9, 0.2],
        'probabilityLeft': [0.5, 0.5, 0.5],
        ddm.STIM_ONSET_EVENT: [1.0, 2.0, 3.0],
        'response_times': [1.5, 2.5, 3.5],
        'eid': eid, 'subject': subject, 'NM': nm,
    })
    return {'trials': trials,
            'attrs': {'state': np.array([1, 2]), 'converged': converged,
                      'B': np.array([1.0, 2.0]), 'k': np.array([3.0, 4.0]),
                      'a0': np.array([5.0, 6.0])}}


def _measured_session(eid, subject, target_nm='SNc-DA', repeats=4,
                      hemispheres=('l',)):
    """One session as `load_session_measures` returns it: a fit plus measures.

    The fit's three trials are repeated so the session outlives the kernel
    window, which drops ``KERNEL_WINDOW`` trials at each end of every session.
    One fiber per ``hemispheres`` entry, each contributing every trial.
    """
    fit = _session_fit(eid, subject, True)
    trials = pd.concat([fit['trials']] * repeats, ignore_index=True)
    trials['trial'] = np.arange(len(trials))
    trials = trials.assign(
        target_NM=target_nm, brain_region='SNc',
        feedbackType=np.tile([1, -1, 1], repeats),
        side=np.tile(['contra', 'ipsi', 'contra'], repeats),
        contrast=np.tile([100.0, 6.25, 25.0], repeats),
        **{measure: np.tile([0.1, 0.2, 0.3], repeats)
           for measure in ddm.MEASURE_LABELS})
    trials = pd.concat([trials.assign(hemisphere=hemisphere)
                        for hemisphere in hemispheres], ignore_index=True)
    return {'trials': trials, 'attrs': fit['attrs']}


def _group(results_by_fn, process_calls=None):
    """Stand-in group whose ``process`` answers per loaded function."""
    def process(fn, **kwargs):
        if process_calls is not None:
            process_calls.append((fn, kwargs))
        return results_by_fn.get(fn, [])

    return SimpleNamespace(filter_sessions=lambda **kwargs: None,
                           process=process)


def test_main_saves_one_behavior_figure_per_mouse_and_warns_unconverged(
        monkeypatch, capsys):
    """One ``behavior/{subject}`` save per mouse with a fit; one warning.

    ``M1``'s fit did not converge and spans two sessions, so it must still be
    warned about once. ``M2``'s ``converged`` is blank (an old-format fit) and
    warns nothing. A session ``process`` returned ``None`` for holds no fit and
    adds no mouse.
    """
    results = [_session_fit('e1', 'M1', False), None,
               _session_fit('e2', 'M1', False), _session_fit('e3', 'M2', np.nan)]
    process_calls = []
    group = _group({ddm.load_session_states: results}, process_calls)
    monkeypatch.setattr(ddm.pd, 'read_parquet', lambda *a, **k: pd.DataFrame())
    monkeypatch.setattr(ddm, 'PhotometrySessionGroup',
                        SimpleNamespace(from_catalog=lambda *a, **k: group))
    monkeypatch.setattr(ddm, 'build_state_param_table', lambda frame: None)
    monkeypatch.setattr(ddm, '_state_curves', lambda frame, params: {})
    figures = []
    monkeypatch.setattr(ddm, 'plot_state_behavior',
                        lambda subject, *args: figures.append(subject) or subject)
    saved = []
    monkeypatch.setattr(ddm, '_save', lambda fig, name, **kwargs: saved.append(name))

    ddm.main(one=object())

    assert process_calls == [(ddm.load_session_states, {'k': ddm.DDM_HMM_K}),
                             (ddm.load_session_measures, {'k': ddm.DDM_HMM_K})]
    # No session survives the neural scope here, so no mouse gets a neural figure.
    assert saved == ['behavior/M1', 'behavior/M2', 'ddm_param_scatter']
    warnings = [line for line in capsys.readouterr().out.splitlines()
                if 'converge' in line]
    assert len(warnings) == 1 and 'M1' in warnings[0]


def test_main_scatters_one_row_per_mouse_and_state(monkeypatch):
    """The scatter takes each mouse's fit once, not once per session.

    ``M1`` has two sessions of the same K=2 fit, so it must contribute two
    rows, not four.
    """
    results = [_session_fit('e1', 'M1', True), _session_fit('e2', 'M1', True),
               _session_fit('e3', 'M2', np.nan, nm='NE')]
    group = _group({ddm.load_session_states: results})
    monkeypatch.setattr(ddm.pd, 'read_parquet', lambda *a, **k: pd.DataFrame())
    monkeypatch.setattr(ddm, 'PhotometrySessionGroup',
                        SimpleNamespace(from_catalog=lambda *a, **k: group))
    monkeypatch.setattr(ddm, 'build_state_param_table', lambda frame: None)
    monkeypatch.setattr(ddm, '_state_curves', lambda frame, params: {})
    monkeypatch.setattr(ddm, 'plot_state_behavior', lambda *args: None)
    scattered = []
    monkeypatch.setattr(
        ddm, 'plot_state_param_scatter',
        lambda params, labels, colors: scattered.append((params, labels, colors)))
    monkeypatch.setattr(ddm, '_save', lambda fig, name, **kwargs: None)

    ddm.main(one=object())

    params, labels, colors = scattered[0]
    assert len(scattered) == 1
    assert list(params['mouse']) == ['M1', 'M1', 'M2', 'M2']
    assert list(params['state']) == [1, 2, 1, 2]
    # Each state carries its mouse's NM target, colored by the NM palette.
    assert list(params['NM']) == ['DA', 'DA', 'NE', 'NE']
    assert colors is ddm.NM_COLORS
    # Raw parameters, bias as its strength: the PCA's columns, uncentered.
    assert labels is ddm.PCA_PARAMS
    assert np.allclose(params['abs_bias'], (params['a0'] - 0.5).abs())


def test_main_saves_one_neural_figure_per_recording_in_the_neural_scope(
        monkeypatch, tmp_path):
    """``M1`` is measured from two fibers; ``M2`` is behavior-only.

    The neural scope applies the photometry filters the behavioral one skips,
    so a mouse with a fit need not have a measured session. Each of ``M1``'s
    fibers is its own recording: its own neural figure, titled by mouse,
    target-NM and hemisphere, and its own unit in the population table.
    """
    behavior = [_session_fit('e1', 'M1', True), _session_fit('e3', 'M2', True)]
    measured = [_measured_session('e1', 'M1', hemispheres=('l', 'r')), None]
    group = _group({ddm.load_session_states: behavior,
                    ddm.load_session_measures: measured})
    monkeypatch.setattr(ddm.pd, 'read_parquet', lambda *a, **k: pd.DataFrame())
    monkeypatch.setattr(ddm, 'PhotometrySessionGroup',
                        SimpleNamespace(from_catalog=lambda *a, **k: group))
    monkeypatch.setattr(ddm, 'build_state_param_table', lambda frame: None)
    monkeypatch.setattr(ddm, '_state_curves', lambda frame, params: {})
    monkeypatch.setattr(ddm, 'plot_state_behavior', lambda *args: None)
    monkeypatch.setattr(ddm, 'plot_state_param_scatter', lambda *args: None)
    titles = []
    monkeypatch.setattr(ddm, 'plot_state_neural',
                        lambda title, *args: titles.append(title))
    population = []
    monkeypatch.setattr(
        ddm, 'plot_state_encoding_population',
        lambda table, title, measures, quantities, params, *args:
            population.append((table, title, params)))
    saved = []
    monkeypatch.setattr(ddm, '_save', lambda fig, name, **kwargs: saved.append(name))
    monkeypatch.setattr(ddm, 'DDM_HMM_RESULTS_DIR', tmp_path / 'results')

    ddm.main(one=object())

    assert [name for name in saved if name.startswith('neural/')] == [
        'neural/M1_SNc-DA_l', 'neural/M1_SNc-DA_r']
    assert titles == ['M1 SNc-DA l', 'M1 SNc-DA r']
    # Two population figures per cohort, raw parameters then PCs; only the
    # measured mouse enters them, with its states' parameters attached.
    assert saved[-2:] == ['encoding/raw/SNc-DA', 'encoding/pca/SNc-DA']
    assert len(population) == 2
    (raw, raw_title, raw_params), (pca, pca_title, pca_params) = population
    assert raw_title == pca_title == 'SNc-DA'
    assert raw_params is ddm.POPULATION_PARAMS
    assert list(pca_params) == ['PC1', 'PC2']
    assert set(raw['mouse']) == {'M1'}
    assert set(raw['recording']) == {'M1 l', 'M1 r'}
    assert set(raw['k']) == {3.0, 4.0}
    assert {'PC1', 'PC2'} <= set(pca.columns)
    # The plotted values and every panel's statistics are saved as tables.
    # pd.read_parquet is patched above, so the table is read through pyarrow.
    values = pq.read_table(tmp_path / 'results' / 'encoding_values.parquet').to_pandas()
    pd.testing.assert_frame_equal(values, raw.reset_index(drop=True))
    stats = pd.read_csv(tmp_path / 'results' / 'encoding_stats.csv')
    panels = len(raw[['measure', 'quantity']].drop_duplicates())
    assert stats.groupby('block')['param'].size().to_dict() == {
        'raw': panels * len(ddm.POPULATION_PARAMS), 'pca': panels * 2}
    assert set(stats['target_NM']) == {'SNc-DA'}
    assert {'measure', 'quantity', 'rho', 'p_value', 'q_value'} <= set(stats)


def _offset_mice():
    """Two mice whose states differ only by a per-mouse offset in ``B`` and ``k``.

    ``a0`` of M2 mirrors M1's about 0.5, so both mice hold the same bias
    strength in opposite directions.
    """
    return pd.DataFrame({
        'mouse': ['M1'] * 3 + ['M2'] * 3,
        'state': [1, 2, 3, 1, 2, 3],
        'B': [1.0, 3.0, 2.0, 6.0, 8.0, 7.0],
        'k': [4.0, 1.0, 2.0, 14.0, 11.0, 12.0],
        'a0': [0.2, 0.5, 0.6, 0.8, 0.5, 0.4],
    })


def test_param_components_remove_each_mouse_offset_before_the_pca():
    """Centering within mouse leaves M1 and M2 on identical PC coordinates."""
    params, _ = ddm.param_components(_offset_mice())

    m1 = params[params['mouse'] == 'M1'][['PC1', 'PC2']].to_numpy()
    m2 = params[params['mouse'] == 'M2'][['PC1', 'PC2']].to_numpy()
    np.testing.assert_allclose(m1, m2, atol=1e-12)
    assert np.ptp(m1[:, 0]) > 0


def test_param_components_abs_bias_ignores_the_direction_of_the_bias():
    """``a0`` of 0.2 and 0.8 are equally biased, one to each side."""
    params, _ = ddm.param_components(_offset_mice())

    np.testing.assert_allclose(params['abs_bias'],
                               [0.3, 0.0, 0.1, 0.3, 0.0, 0.1])


def test_param_components_label_each_pc_with_its_signed_loadings():
    params, pc_labels = ddm.param_components(_offset_mice())

    assert list(pc_labels) == ['PC1', 'PC2']
    for pc, label in pc_labels.items():
        assert label.startswith(f'{pc} (')
        assert all(f'{name} +' in label or f'{name} -' in label
                   for name in ddm.PCA_PARAMS.values())


def test_engagement_ranks_one_row_per_state_lowest_pc1_first():
    # Two mice x three states, each state repeated once per measure, as
    # encoding_values.parquet holds them.
    pc1 = {('M1', 1): 0.5, ('M1', 2): -2.4, ('M1', 3): 2.0,
           ('M2', 1): -1.0, ('M2', 2): 0.0, ('M2', 3): 1.0}
    values = pd.DataFrame([
        {'mouse': mouse, 'state': state, 'PC1': value, 'measure': measure}
        for (mouse, state), value in pc1.items()
        for measure in ('baseline', 'stimulus')])
    ranks = ddm.engagement_ranks(values).set_index(['mouse', 'state'])['rank']
    assert len(ranks) == 6
    assert ranks.to_dict() == {('M1', 1): 2, ('M1', 2): 1, ('M1', 3): 3,
                               ('M2', 1): 1, ('M2', 2): 2, ('M2', 3): 3}


def test_save_writes_into_the_sub_folder_its_name_names(monkeypatch, tmp_path):
    monkeypatch.setattr(ddm, 'DDM_HMM_FIGURES_DIR', tmp_path)

    ddm._save(ddm.plt.figure(), 'encoding/raw/VTA-DA')

    assert (tmp_path / 'encoding/raw/VTA-DA.svg').exists()


def test_show_keeps_the_parameter_scatter_open(monkeypatch):
    """``--show`` leaves the 3D scatter on screen; every other figure closes."""
    closed = []
    monkeypatch.setattr(ddm.plt, 'close', lambda fig: closed.append(fig))
    fig = ddm.plt.figure()

    ddm._save(fig, 'ddm_param_scatter', keep_open=True)

    assert closed == []
    ddm._save(fig, 'ddm_param_scatter')
    assert closed == [fig]


@pytest.mark.parametrize('hemisphere, expected', [
    ('l', [0.3, 0.8]), ('r', [0.7, 0.2]), ('', [0.3, 0.8])])
def test_contra_bias_codes_bias_toward_the_fiber_s_contralateral_side(
        hemisphere, expected):
    """``a0`` above 0.5 is a rightward bias, contralateral to a left fiber.

    A fiber with no hemisphere is coded as left, as its contra − ipsi is.
    """
    params = pd.DataFrame({'mouse': 'M1', 'state': [1, 2], 'a0': [0.3, 0.8]})

    coded = ddm.contra_bias(params, hemisphere)

    assert np.allclose(coded['contra_bias'], expected, equal_nan=True)


def test_encoding_stats_tests_every_panel_within_recording_and_corrects_per_figure():
    """One row per (parameter, measure, quantity); rho is within recording.

    In every panel, each recording's value rises with ``k`` while the
    recording with larger ``k`` sits lower overall, so only a within-recording
    rho is +1. The q-values correct the figure's panels as one family.
    """
    recordings = pd.DataFrame({'recording': np.repeat(['M1 l', 'M2 l'], 3),
                               'k': [1.0, 2.0, 3.0, 11.0, 12.0, 13.0],
                               'value': [10.0, 11.0, 12.0, 0.0, 1.0, 2.0]})
    table = pd.concat([recordings.assign(measure=measure, quantity=quantity)
                       for measure in ddm.MEASURE_LABELS
                       for quantity in ddm.POPULATION_QUANTITIES],
                      ignore_index=True)

    stats = ddm.encoding_stats(table, {'k': 'k'})

    assert len(stats) == len(ddm.MEASURE_LABELS) * len(ddm.POPULATION_QUANTITIES)
    assert set(stats['param']) == {'k'}
    assert np.allclose(stats['rho'], 1.0)
    assert (stats['q_value'] >= stats['p_value']).all()
