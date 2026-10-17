"""Tests for scripts/ddm_hmm_cca.py."""
import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pd
import pytest
from matplotlib import pyplot as plt

import scripts.ddm_hmm_cca as cca


# =========================================================================
# prepare_trials
# =========================================================================

def _session_frame():
    """Six trials of one session's measured frame, new-format fit.

    Trial 0 is kept; 1 falls in the no-response state; 2 is a nogo; 3 has a
    0.03 s response time; 4 a negative reaction time; 5 is kept and sits on a
    midline fiber's blank hemisphere.
    """
    return pd.DataFrame({
        'trial': [0, 1, 2, 3, 4, 5],
        'stimOnTrigger_times': [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
        'firstMovement_times': [10.2, 20.3, 30.4, 40.01, 49.9, 60.1],
        'response_times': [10.5, 20.6, 30.7, 40.03, 50.4, 60.8],
        'feedback_times': [10.6, 20.7, 30.8, 40.13, 50.5, 60.9],
        'brain_region': ['VTA'] * 6,
        'choice': [1, 1, 0, -1, 1, -1],
        'contrast': [25.0] * 6,
        'stim_side': ['left'] * 6,
        'feedbackType': [1, -1, 1, 1, -1, 1],
        'omission': [0, 1, 0, 0, 0, 0],
        'viterbi_state': [0, 2, 1, 0, 1, 1],
        'p_state_0': [0.9, 0.0, 0.1, 0.8, 0.2, 0.1],
        'p_state_1': [0.1, 0.0, 0.9, 0.2, 0.8, 0.9],
        'p_state_2': [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
        'hemisphere': ['l', 'l', 'l', 'l', 'l', None],
    })


_ATTRS = {'state': np.array([0, 1, 2]),
          'kind': np.array(['ddm', 'ddm', 'omission'])}


def test_prepare_trials_adds_timings_and_applies_the_model_criteria():
    """No-response, nogo, false-start and negative-RT trials all drop out.

    Both durations are measured from stimulus onset, as
    `extract_trial_timings` defines them: `reaction_time` to first movement,
    `response_time` to the choice.
    """
    prepared = cca.prepare_trials(_session_frame(), _ATTRS)

    assert list(prepared['trial']) == [0, 5]
    np.testing.assert_allclose(prepared['reaction_time'], [0.2, 0.1])
    np.testing.assert_allclose(prepared['response_time'], [0.5, 0.8])
    assert list(prepared['state']) == [0, 1]
    assert list(prepared['hemisphere']) == ['l', '']


def test_prepare_trials_adds_previous_outcome_and_iti_within_each_fiber():
    """Taken from the trial before in the full sequence, dropped trials
    included, and never across fibers: each fiber's first trial has none.

    The ITI is stimulus onset less the previous trial's feedback.
    """
    session = _session_frame()
    frame = pd.concat([session, session.assign(brain_region='SNc')],
                      ignore_index=True)

    prepared = cca.prepare_trials(frame, _ATTRS).set_index(
        ['brain_region', 'trial'])

    for region in ('VTA', 'SNc'):
        assert np.isnan(prepared.loc[(region, 0), 'previous_outcome'])
        assert np.isnan(prepared.loc[(region, 0), 'iti'])
        assert prepared.loc[(region, 5), 'previous_outcome'] == -1
        assert prepared.loc[(region, 5), 'iti'] == pytest.approx(60.0 - 50.5)


# =========================================================================
# fit_fiber_states
# =========================================================================

def _state_trials(rng, state, n, n_errors, log_rt_mean):
    """`n` prepared trials in one state, `n_errors` of them incorrect, at
    random within-session trial indices."""
    return pd.DataFrame({
        'state': state,
        'trial': rng.integers(0, 900, n),
        'contrast': rng.choice([0.0, 6.25, 12.5, 25.0, 100.0], n),
        'side': rng.choice(['contra', 'ipsi'], n),
        'choice_side': rng.choice(['contra', 'ipsi'], n),
        'feedbackType': rng.permutation([-1] * n_errors + [1] * (n - n_errors)),
        'response_time': 10 ** rng.normal(log_rt_mean, 0.2, n),
        'previous_outcome': rng.choice([-1, 1], n),
        'iti': rng.uniform(2, 8, n),
        'eid': rng.choice(['session_a', 'session_b'], n),
    })


def _fiber(slopes, offset_state_rt=0.0, rt_weight=0.0, intercepts=None,
           extra=()):
    """One fiber's pooled trials, response built from the fiber-coded design.

    The response is `intercept + slope × contrast + rt_weight × log RT +
    noise` per state, with contrast and log RT coded over the whole fiber.
    State 0's response times are shifted by `offset_state_rt` in log10 units.
    `extra` adds (state, n, n_errors) states with a flat response.
    """
    rng = np.random.default_rng(0)
    intercepts = intercepts or {state: 0.0 for state in slopes}
    frames = [_state_trials(rng, state, 300, 60,
                            offset_state_rt if state == 0 else 0.0)
              for state in slopes]
    frames += [_state_trials(rng, state, n, n_errors, 0.0)
               for state, n, n_errors in extra]
    frame = pd.concat(frames, ignore_index=True)
    coded = cca.PhotometrySession.code_predictors(frame)
    frame['stimulus'] = (frame['state'].map(intercepts).fillna(0.0)
                         + frame['state'].map(slopes).fillna(0.0)
                         * coded['contrast']
                         + rt_weight * coded['log_response_time']
                         + rng.normal(0, 0.1, len(frame)))
    return frame


def test_fit_fiber_states_recovers_each_states_contrast_slope():
    """Each state's own slope; under-sized states get no row.

    State 3 has only 4 errors and state 4 only 40 trials, both under the
    thresholds that keep `reward` estimable.
    """
    slopes = {0: 1.0, 1: -0.5, 2: 2.0}
    frame = _fiber(slopes, extra=[(3, 200, 4), (4, 40, 10)])

    fits = cca.fit_fiber_states(frame, 'stimulus')

    assert sorted(fits['state']) == [0, 1, 2]
    assert (fits['window'] == 'stimulus').all()
    assert list(fits.set_index('state').loc[[0, 1, 2], 'n_trials']) == [300] * 3
    recovered = fits.set_index('state')['contrast']
    for state, slope in slopes.items():
        assert recovered[state] == pytest.approx(slope, abs=0.05)
    assert {f'{feature}_se' for feature in cca.MODELS['stimulus'][1]} \
        <= set(fits.columns)
    assert (fits['contrast_se'] > 0).all()


def _feedback_fiber(correct_slopes, error_slopes, engaged=None):
    """One fiber's trials with a feedback response scaling with contrast at
    one slope on correct trials and another on errors, per state. State
    `engaged`, if named, errs only at the hardest contrast."""
    frame = _fiber({state: 0.0 for state in correct_slopes})
    if engaged is not None:
        rows = frame['state'] == engaged
        frame.loc[rows, 'feedbackType'] = np.where(
            frame.loc[rows, 'contrast'] == 0.0,
            np.resize([1, -1], rows.sum()), 1)
    coded = cca.PhotometrySession.code_predictors(frame)
    correct = frame['feedbackType'] == 1
    slope = np.where(correct, frame['state'].map(correct_slopes),
                     frame['state'].map(error_slopes))
    return frame.assign(feedback=frame['stimulus'] + slope * coded['contrast'])


def test_fit_fiber_states_feedback_contrast_slopes_by_outcome():
    """Positive and negative prediction errors: correct and error trials each
    get their own contrast slope."""
    frame = _feedback_fiber({0: 1.0, 1: 0.5}, {0: -1.0, 1: -0.2})

    fits = cca.fit_fiber_states(frame, 'feedback').set_index('state')

    assert fits.loc[0, 'contrast_correct'] == pytest.approx(1.0, abs=0.05)
    assert fits.loc[1, 'contrast_correct'] == pytest.approx(0.5, abs=0.05)
    assert fits.loc[0, 'contrast_error'] == pytest.approx(-1.0, abs=0.1)
    assert fits.loc[1, 'contrast_error'] == pytest.approx(-0.2, abs=0.1)


def test_fit_fiber_states_feedback_reward_is_outcome_at_mean_contrast():
    """`reward` is correct − error at the fiber's mean contrast, whatever the
    state's contrast slopes and whatever contrasts it errs at.

    Both states hold a correct − error difference of 1 at the fiber's mean
    contrast, with different slopes; state 0 errs only at low contrast.
    """
    slopes = {0: (1.0, -1.0), 1: (0.2, -0.2)}
    frame = _feedback_fiber({0: 0.0, 1: 0.0}, {0: 0.0, 1: 0.0})
    rng = np.random.default_rng(4)
    rows = frame['state'] == 0
    low = frame['contrast'] <= 6.25
    frame.loc[rows, 'feedbackType'] = np.where(
        low[rows], rng.choice([-1, 1], rows.sum()), 1)
    coded = cca.PhotometrySession.code_predictors(frame)
    correct = frame['feedbackType'] == 1
    slope = np.where(correct, frame['state'].map(lambda s: slopes[s][0]),
                     frame['state'].map(lambda s: slopes[s][1]))
    frame['feedback'] = (correct + slope * coded['contrast']
                         + rng.normal(0, 0.1, len(frame)))

    fits = cca.fit_fiber_states(frame, 'feedback').set_index('state')

    assert fits.loc[0, 'reward'] == pytest.approx(1.0, abs=0.1)
    assert fits.loc[1, 'reward'] == pytest.approx(1.0, abs=0.1)


def test_fit_fiber_states_keeps_a_state_whose_errors_share_one_contrast():
    """An engaged state errs only at the hardest contrast: its error slope is
    undefined (NaN), and the rest of its fit stands."""
    frame = _feedback_fiber({0: 1.0, 1: 1.0}, {0: 0.0, 1: 0.0}, engaged=1)

    fits = cca.fit_fiber_states(frame, 'feedback').set_index('state')

    assert sorted(fits.index) == [0, 1]
    assert np.isnan(fits.loc[1, 'contrast_error'])
    assert fits.loc[1, 'contrast_correct'] == pytest.approx(1.0, abs=0.05)
    assert np.isfinite(fits.loc[1, ['Intercept', 'reward']].astype(float)).all()


def test_fit_fiber_states_baseline_level_holds_previous_outcome_fixed():
    """A state with more errors before its trials keeps its built level: the
    pre-stimulus response rises after an error, and state 0 has many more."""
    frame = _fiber({0: 0.0, 1: 0.0})
    state0 = frame['state'] == 0
    rng = np.random.default_rng(1)
    frame.loc[state0, 'previous_outcome'] = rng.choice([-1, 1], state0.sum(),
                                                       p=[0.8, 0.2])
    frame['baseline'] = (frame['previous_outcome'] == -1) \
        + rng.normal(0, 0.1, len(frame))

    fits = cca.fit_fiber_states(frame, 'baseline').set_index('state')

    assert fits.loc[0, 'Intercept'] == pytest.approx(fits.loc[1, 'Intercept'],
                                                     abs=0.05)


def test_fit_fiber_states_centers_response_time_over_the_whole_fiber():
    """A state off the fiber's mean response time keeps its own intercept.

    State 0's response times run 0.3 log10 units long. Coded over the fiber,
    its intercept is the response at the fiber's mean response time, which is
    the intercept the response was built with; coded within the state, it
    would shift by `rt_weight × offset`.
    """
    frame = _fiber({0: 1.0, 1: 1.0}, offset_state_rt=0.3, rt_weight=2.0,
                   intercepts={0: 0.5, 1: -0.5})

    fits = cca.fit_fiber_states(frame, 'stimulus').set_index('state')

    assert fits.loc[0, 'Intercept'] == pytest.approx(0.5, abs=0.05)
    assert fits.loc[1, 'Intercept'] == pytest.approx(-0.5, abs=0.05)


def test_fit_fiber_states_compares_state_levels_at_the_same_trial_number():
    """A state sitting late in the session keeps the level it was built with.

    The response drifts with trial number and is otherwise flat, the same in
    both states; state 0's trials come late, state 1's early. Without a
    trial-number term the late state's intercept would carry the drift.
    """
    rng = np.random.default_rng(0)
    frame = pd.concat([_state_trials(rng, 0, 300, 60, 0.0).assign(
                           trial=np.arange(600, 900)),
                       _state_trials(rng, 1, 300, 60, 0.0).assign(
                           trial=np.arange(0, 300))], ignore_index=True)
    frame['stimulus'] = (0.004 * (frame['trial'] - frame['trial'].mean())
                         + rng.normal(0, 0.1, len(frame)))

    fits = cca.fit_fiber_states(frame, 'stimulus').set_index('state')

    assert fits.loc[0, 'Intercept'] == pytest.approx(0.0, abs=0.1)
    assert fits.loc[1, 'Intercept'] == pytest.approx(0.0, abs=0.1)


def test_fit_fiber_states_stimulus_contrast_slope_holds_accuracy_fixed():
    """A response that differs only between correct and error trials leaves
    no contrast slope, though accuracy rises with contrast.

    Correct means the choice matched the stimulus side, so accuracy is the
    `side:choice_side` interaction of the stimulus model.
    """
    rng = np.random.default_rng(3)
    frame = _state_trials(rng, 0, 600, 0, 0.0)
    p_correct = np.where(frame['contrast'] >= 25.0, 0.95, 0.55)
    correct = rng.random(len(frame)) < p_correct
    other = {'contra': 'ipsi', 'ipsi': 'contra'}
    frame['choice_side'] = np.where(correct, frame['side'],
                                    frame['side'].map(other))
    frame['feedbackType'] = np.where(correct, 1, -1)
    frame['stimulus'] = correct + rng.normal(0, 0.1, len(frame))

    fits = cca.fit_fiber_states(frame, 'stimulus').set_index('state')

    assert fits.loc[0, 'contrast'] == pytest.approx(0.0, abs=0.03)


@pytest.mark.parametrize('window', cca.WINDOWS)
def test_fit_fiber_states_compares_state_levels_within_session(window):
    """States filling different sessions keep the same level.

    The response is flat in both states but offset by session, +1 in one and
    −1 in the other; state 0 sits mostly in the first session, state 1 mostly
    in the second. Without a session term each intercept would carry its
    sessions' offset.
    """
    rng = np.random.default_rng(5)
    frame = pd.concat([
        _state_trials(rng, state, 300, 60, 0.0).assign(
            eid=rng.choice(['session_a', 'session_b'], 300, p=p))
        for state, p in ((0, [0.9, 0.1]), (1, [0.1, 0.9]))], ignore_index=True)
    frame[window] = (np.where(frame['eid'] == 'session_a', 1.0, -1.0)
                     + rng.normal(0, 0.1, len(frame)))

    fits = cca.fit_fiber_states(frame, window).set_index('state')

    assert fits.loc[0, 'Intercept'] == pytest.approx(0.0, abs=0.05)
    assert fits.loc[1, 'Intercept'] == pytest.approx(0.0, abs=0.05)


def test_fit_fiber_states_drops_trials_with_no_response_in_the_window():
    """A trial NaN in the window's column is not counted or fitted."""
    frame = _fiber({0: 1.0})
    frame.loc[:9, 'stimulus'] = np.nan

    fits = cca.fit_fiber_states(frame, 'stimulus')

    assert list(fits['n_trials']) == [290]


def test_fit_fiber_states_returns_an_empty_frame_when_no_state_fits():
    frame = _fiber({}, extra=[(4, 40, 10)])

    assert cca.fit_fiber_states(frame, 'stimulus').empty


# =========================================================================
# ddm_block, center_params
# =========================================================================

_FIT_ATTRS = {'state': np.array([0, 1, 2, 3]),
              'kind': np.array(['ddm', 'ddm', 'ddm', 'omission']),
              'B': np.array([1.0, 2.0, 3.0, np.nan]),
              'k': np.array([0.5, 1.0, 1.5, np.nan]),
              'a0': np.array([0.6, 0.5, 0.3, np.nan])}


def test_ddm_block_flips_a_right_fibers_bias_and_drops_no_response_state():
    block = cca.ddm_block('m1', _FIT_ATTRS, 'r')

    assert list(block['state']) == [0, 1, 2]
    assert (block['subject'] == 'm1').all()
    np.testing.assert_allclose(block['contra_bias'], [0.4, 0.5, 0.7])
    np.testing.assert_allclose(block['B'], [1.0, 2.0, 3.0])


def test_center_params_centers_over_the_states_each_fiber_has():
    """Fiber `l` has all three states, fiber `r` only states 0 and 2."""
    rows = pd.concat([
        cca.ddm_block('m1', _FIT_ATTRS, 'l').assign(hemisphere='l'),
        cca.ddm_block('m1', _FIT_ATTRS, 'r').assign(hemisphere='r')
        .query('state != 1'),
    ], ignore_index=True).assign(window='stimulus', target_NM='VTA-DA')

    centered = cca.center_params(rows)

    sums = centered.groupby('hemisphere')[
        [f'{p}_centered' for p in cca.PARAMS]].sum()
    np.testing.assert_allclose(sums.values, 0.0, atol=1e-12)
    right = centered[centered['hemisphere'] == 'r']
    np.testing.assert_allclose(right['B_centered'], [-1.0, 1.0])
    np.testing.assert_allclose(right['contra_bias_centered'], [-0.15, 0.15])


# =========================================================================
# fiber_state_rows
# =========================================================================

def test_fiber_state_rows_joins_each_fibers_ddm_block(monkeypatch):
    """One mouse, two fibers: trial 0 on fiber `l` (state 0), trial 5 on the
    blank-hemisphere fiber (state 1), each carrying its own fiber's keys and
    its state's parameters, bias coded as for a left fiber."""
    def fake_fit(fiber, window):
        return pd.DataFrame({'window': window,
                             'state': sorted(fiber['state'].unique()),
                             'n_trials': len(fiber)})
    monkeypatch.setattr(cca, 'fit_fiber_states', fake_fit)
    attrs = {**_ATTRS, 'B': np.array([1.0, 2.0, np.nan]),
             'k': np.array([0.5, 1.0, np.nan]),
             'a0': np.array([0.6, 0.3, np.nan])}
    frame = _session_frame().assign(subject='m1', target_NM='DR-5HT')

    rows = cca.fiber_state_rows([{'trials': frame, 'attrs': attrs}])

    rows = rows.set_index(['window', 'hemisphere'])
    assert len(rows) == 2 * len(cca.WINDOWS)
    for window in cca.WINDOWS:
        assert rows.loc[(window, 'l'), 'state'] == 0
        assert rows.loc[(window, ''), 'state'] == 1
        assert rows.loc[(window, ''), 'B'] == 2.0
        assert rows.loc[(window, ''), 'contra_bias'] == pytest.approx(0.3)
    assert (rows['subject'] == 'm1').all()
    assert (rows['target_NM'] == 'DR-5HT').all()


# =========================================================================
# cohort_cca
# =========================================================================

STIMULUS_FEATURES = cca.MODELS['stimulus'][1]


def _cohort_rows(rng, target_nm, n_fibers, tracking):
    """`n_fibers` one-fiber mice × 3 states of stimulus-window coefficients
    and DDM block.

    With `tracking`, `B_centered` follows the state's `contrast` less the
    fiber's mean; otherwise the DDM block is noise.
    """
    rows = pd.DataFrame([
        {'window': 'stimulus', 'target_NM': target_nm,
         'subject': f'{target_nm}-{fiber}', 'hemisphere': 'l', 'state': state,
         **{f: rng.normal() + fiber for f in STIMULUS_FEATURES}}
        for fiber in range(n_fibers) for state in range(3)])
    noise = {p: rng.normal(0, 1, len(rows)) for p in cca.PARAMS}
    if tracking:
        within = rows['contrast'] - rows.groupby('subject')[
            'contrast'].transform('mean')
        noise['B'] = within + rng.normal(0, 0.1, len(rows))
    for p in cca.PARAMS:
        rows[p] = noise[p] + rows['subject'].factorize()[0]
        rows[f'{p}_centered'] = noise[p] - pd.Series(noise[p]).groupby(
            rows['subject']).transform('mean')
    return rows


def test_cohort_cca_finds_the_tracking_cohort_and_skips_small_ones(monkeypatch):
    monkeypatch.setattr(cca, 'N_PERMUTATIONS', 200)
    rng = np.random.default_rng(2)
    rows = pd.concat([_cohort_rows(rng, 'VTA-DA', 12, tracking=True),
                      _cohort_rows(rng, 'LC-NE', 8, tracking=False),
                      _cohort_rows(rng, 'DR-5HT', 3, tracking=True)],
                     ignore_index=True)

    scored, cohorts = cca.cohort_cca(rows)

    cohorts = cohorts.set_index('target_NM')
    assert set(cohorts.index) == {'VTA-DA', 'LC-NE'}
    assert {'window', 'correlation', 'p_value', 'n_rows',
            *(f'w_neural_{f}' for f in STIMULUS_FEATURES),
            *(f'w_ddm_{p}' for p in cca.PARAMS)} <= set(cohorts.columns)
    assert cohorts.loc['VTA-DA', 'p_value'] < 0.05
    assert cohorts.loc['VTA-DA', 'n_rows'] == 36
    in_cca = scored['target_NM'] != 'DR-5HT'
    assert scored.loc[in_cca, ['neural_score', 'ddm_score']].notna().all().all()
    assert scored.loc[~in_cca, ['neural_score', 'ddm_score']].isna().all().all()
    vta = scored[scored['target_NM'] == 'VTA-DA']
    assert np.corrcoef(vta['neural_score'], vta['ddm_score'])[0, 1] == \
        pytest.approx(cohorts.loc['VTA-DA', 'correlation'])


def test_cohort_cca_leaves_out_a_row_with_an_undefined_feature(monkeypatch):
    """A row NaN in a feature sits out its cohort's CCA and gets no scores."""
    monkeypatch.setattr(cca, 'N_PERMUTATIONS', 10)
    rows = _cohort_rows(np.random.default_rng(2), 'VTA-DA', 12, tracking=True)
    rows.loc[0, 'side'] = np.nan

    scored, cohorts = cca.cohort_cca(rows)

    assert cohorts.loc[0, 'n_rows'] == 35
    assert scored.loc[0, ['neural_score', 'ddm_score']].isna().all()
    assert scored.loc[1:, ['neural_score', 'ddm_score']].notna().all().all()


def test_cohort_cca_reports_each_blocks_variance_explained(monkeypatch):
    """Each block's share of variance its variate captures: the mean squared
    correlation of the block's columns with their score."""
    monkeypatch.setattr(cca, 'N_PERMUTATIONS', 10)
    rows = _cohort_rows(np.random.default_rng(2), 'VTA-DA', 12, tracking=True)

    scored, cohorts = cca.cohort_cca(rows)

    def mean_squared_loading(columns, score):
        return np.mean([np.corrcoef(scored[c], scored[score])[0, 1] ** 2
                        for c in columns])

    assert cohorts.loc[0, 'var_neural'] == pytest.approx(mean_squared_loading(
        STIMULUS_FEATURES, 'neural_score'))
    assert cohorts.loc[0, 'var_ddm'] == pytest.approx(mean_squared_loading(
        [f'{p}_centered' for p in cca.PARAMS], 'ddm_score'))


# =========================================================================
# pair_correlations
# =========================================================================

def test_pair_correlations_tests_every_pair_and_corrects_within_cohort():
    """Every (stimulus feature, parameter) pair per cohort; the tracking pair
    stands out; q corrects each cohort's p-values on their own."""
    from statsmodels.stats.multitest import multipletests
    rng = np.random.default_rng(2)
    rows = pd.concat([_cohort_rows(rng, 'VTA-DA', 12, tracking=True),
                      _cohort_rows(rng, 'LC-NE', 12, tracking=False)],
                     ignore_index=True)

    pairs = cca.pair_correlations(rows, n_permutations=200)

    assert len(pairs) == 2 * len(STIMULUS_FEATURES) * len(cca.PARAMS)
    tracking = pairs.set_index(['target_NM', 'feature', 'param']).loc[
        ('VTA-DA', 'contrast', 'B')]
    assert tracking['rho'] > 0.9
    assert tracking['p_value'] == pytest.approx(2 / 201)
    for _, cohort in pairs.groupby('target_NM'):
        np.testing.assert_allclose(
            cohort['q_value'],
            multipletests(cohort['p_value'], method='fdr_bh')[1])


def test_pair_correlations_corrects_each_target_across_windows():
    """One target's tests in every window form one family: a target's
    conclusions draw on all its windows."""
    from statsmodels.stats.multitest import multipletests
    rng = np.random.default_rng(2)
    stimulus = _cohort_rows(rng, 'VTA-DA', 6, tracking=True)
    rows = pd.concat([stimulus, stimulus.assign(window='baseline')],
                     ignore_index=True)

    pairs = cca.pair_correlations(rows, params=['B_centered'],
                                  n_permutations=200)

    assert set(pairs['window']) == {'baseline', 'stimulus'}
    np.testing.assert_allclose(
        pairs['q_value'], multipletests(pairs['p_value'], method='fdr_bh')[1])


def test_pair_correlations_counts_mice_not_fibers():
    """A second fiber per mouse carrying the same values adds no evidence:
    every p-value matches the one-fiber cohort's, since a mouse's fibers share
    its states' parameters."""
    rng = np.random.default_rng(2)
    rows = _cohort_rows(rng, 'VTA-DA', 6, tracking=True)
    doubled = pd.concat([rows, rows.assign(hemisphere='r')], ignore_index=True)

    single = cca.pair_correlations(rows, n_permutations=200)
    both = cca.pair_correlations(doubled, n_permutations=200)

    np.testing.assert_allclose(both['rho'], single['rho'])
    np.testing.assert_allclose(both['p_value'], single['p_value'])


def test_pair_correlations_takes_the_parameters_to_test():
    """One parameter, e.g. behavioral PC1: one pair per feature, q over them."""
    from statsmodels.stats.multitest import multipletests
    rng = np.random.default_rng(2)
    rows = _cohort_rows(rng, 'VTA-DA', 12, tracking=True)
    rows['PC1'] = rows['B_centered']

    pairs = cca.pair_correlations(rows, params=['PC1'], n_permutations=200)

    assert list(pairs['param'].unique()) == ['PC1']
    assert list(pairs['feature']) == STIMULUS_FEATURES
    assert pairs.set_index('feature').loc['contrast', 'rho'] > 0.9
    np.testing.assert_allclose(
        pairs['q_value'], multipletests(pairs['p_value'], method='fdr_bh')[1])


def test_behavioral_pc1_is_the_overviews_pc1_one_row_per_mouse_state():
    """Each mouse's states on the overview's PC1, from its first session's
    fit; a mouse's other sessions add no rows."""
    from scripts.ddm_hmm_overview import param_components, state_params
    attrs = {'m1': _FIT_ATTRS,
             'm2': {**_FIT_ATTRS, 'k': np.array([2.0, 0.2, 0.9, np.nan]),
                    'a0': np.array([0.9, 0.4, 0.5, np.nan])}}
    fits = [{'trials': pd.DataFrame({'subject': [subject]}), 'attrs': attrs[subject]}
            for subject in ('m1', 'm2', 'm1')]

    pc1 = cca.behavioral_pc1(fits)

    expected, _ = param_components(pd.concat(
        [state_params(subject, attrs[subject]) for subject in ('m1', 'm2')],
        ignore_index=True))
    assert list(pc1.columns) == ['subject', 'state', 'PC1']
    np.testing.assert_allclose(pc1['PC1'], expected['PC1'])
    assert list(pc1['subject']) == ['m1'] * 3 + ['m2'] * 3


# =========================================================================
# write_tables
# =========================================================================

def test_write_tables_round_trips_each_windows_tables(tmp_path):
    states = pd.DataFrame({
        'window': ['baseline', 'stimulus', 'stimulus', 'feedback'],
        'subject': ['m1'] * 4, 'target_NM': ['VTA-DA'] * 4,
        'hemisphere': ['l', 'l', '', 'l'], 'state': [0, 0, 1, 0],
        'contrast': [0.0, 0.1, 0.2, 0.3],
        'neural_score': [0.5, 1.0, np.nan, 2.0]})
    cohorts = pd.DataFrame({
        'window': list(cca.WINDOWS), 'target_NM': ['VTA-DA'] * 3,
        'correlation': [0.3, 0.8, 0.5], 'p_value': [0.4, 0.01, 0.2],
        'n_rows': [12, 12, 11], 'w_ddm_k': [0.1, 0.3, np.nan]})
    pairs = pd.DataFrame({
        'window': list(cca.WINDOWS), 'target_NM': ['VTA-DA'] * 3,
        'feature': ['Intercept', 'contrast', 'side'],
        'param': ['B', 'k', 'contra_bias'], 'rho': [-0.5, 0.6, -0.1],
        'p_value': [0.01, 0.002, 0.7], 'q_value': [0.04, 0.02, 0.8]})
    pc1_pairs = pairs.assign(param='PC1', rho=[-0.2, -0.4, 0.3])

    cca.write_tables(states, cohorts, pairs, pc1_pairs, tmp_path)

    for window in cca.WINDOWS:
        pd.testing.assert_frame_equal(
            pd.read_csv(tmp_path / f'{window}_pc1_rho.csv'),
            pc1_pairs[pc1_pairs['window'] == window].reset_index(drop=True))
        pd.testing.assert_frame_equal(
            pd.read_csv(tmp_path / f'{window}_rho.csv'),
            pairs[pairs['window'] == window].reset_index(drop=True))
        pd.testing.assert_frame_equal(
            pd.read_parquet(tmp_path / f'{window}_states.parquet'),
            states[states['window'] == window].reset_index(drop=True))
        pd.testing.assert_frame_equal(
            pd.read_csv(tmp_path / f'{window}_cohorts.csv'),
            cohorts[cohorts['window'] == window].reset_index(drop=True))


# =========================================================================
# draw_contrast_coding, plot_figures, CLI
# =========================================================================

def test_draw_contrast_coding_one_axes_per_target_lines_by_window():
    """Each target: one fiber, three states, both windows, each window's line
    drawn from its own contrast feature. The value encodes target, window and
    state so a misplaced line reads wrong, and the other window's feature is
    set to a decoy; PC1 is out of state order, so the line must be sorted by
    PC1; points in their within-mouse PC1 rank color."""
    from matplotlib.colors import to_rgb
    from iblnm.config import STATE_RANK_COLORS
    pc1 = {1: 0.5, 2: -1.0, 3: 2.0}
    features = {window: spec[0] for window, spec
                in cca.CONTRAST_WINDOWS.items()}
    states = pd.DataFrame([
        {'window': window, 'target_NM': target_nm, 'subject': f'M{c}',
         'hemisphere': 'l', 'state': state, 'PC1': pc1[state],
         **{feature: 99.0 for feature in features.values()},
         features[window]: (1 if window == 'stimulus' else -1)
         * (10 * c + state)}
        for c, target_nm in enumerate(cca.CONTRAST_PANEL_TARGETS)
        for window in cca.CONTRAST_WINDOWS for state in pc1])
    _, axes = plt.subplots(1, len(cca.CONTRAST_PANEL_TARGETS))

    cca.draw_contrast_coding(axes, states)

    for c, (ax, target_nm) in enumerate(zip(axes, cca.CONTRAST_PANEL_TARGETS)):
        assert ax.get_title() == target_nm
        lines = {line.get_color(): line.get_ydata().tolist()
                 for line in ax.lines if line.get_color() != 'gray'
                 or line.get_linestyle() == '-'}
        for window, (_, color, _, _) in cca.CONTRAST_WINDOWS.items():
            sign = 1 if window == 'stimulus' else -1
            assert lines[color] == [sign * (10 * c + s) for s in (2, 1, 3)]
        colors = [tuple(p.get_facecolor()[0][:3]) for p in ax.collections]
        assert colors[0] == pytest.approx(to_rgb(STATE_RANK_COLORS[0]))
    plt.close('all')

def test_draw_contrast_coding_window_alpha_and_dots_over_lines():
    """Stimulus drawn opaque, feedback faded; every state dot above every
    line, so no fiber's line hides another's dot."""
    states = pd.DataFrame([
        {'window': window, 'target_NM': target_nm, 'subject': 'M0',
         'hemisphere': 'l', 'state': state, 'PC1': float(state),
         'contrast': 1.0, 'contrast_correct': 1.0}
        for target_nm in cca.CONTRAST_PANEL_TARGETS
        for window in ('stimulus', 'feedback') for state in (1, 2, 3)])
    _, axes = plt.subplots(1, len(cca.CONTRAST_PANEL_TARGETS))

    cca.draw_contrast_coding(axes, states)

    ax = axes[0]
    fiber_lines = [line for line in ax.lines if line.get_linestyle() == '-']
    assert [line.get_alpha() for line in fiber_lines] == [1.0, 0.5]
    assert [dots.get_alpha() for dots in ax.collections] == [1.0, 0.5]
    assert (min(dots.get_zorder() for dots in ax.collections)
            > max(line.get_zorder() for line in fiber_lines))
    plt.close('all')


def test_plot_figures_writes_the_cca_and_rho_figures_per_window(tmp_path,
                                                                monkeypatch):
    monkeypatch.setattr(cca, 'FIGURES_DIR', tmp_path / 'figures')
    rng = np.random.default_rng(0)
    for window in cca.WINDOWS:
        features = cca.MODELS[window][1]
        pd.DataFrame({'window': window,
                      'target_NM': ['VTA-DA'] * 2 + ['SNc-DA'] * 2,
                      'subject': ['m1', 'm1', 'm2', 'm2'], 'hemisphere': 'l',
                      'state': [0, 1, 0, 1], 'PC1': rng.normal(size=4),
                      **{f: rng.normal(size=4) for f in features},
                      'neural_score': rng.normal(size=4),
                      'ddm_score': rng.normal(size=4)}).to_parquet(
            tmp_path / f'{window}_states.parquet')
        pd.DataFrame({'target_NM': ['VTA-DA'], 'correlation': [0.5],
                      'p_value': [0.1], 'var_neural': [0.3], 'var_ddm': [0.4],
                      **{f'w_neural_{f}': [0.1] for f in features},
                      **{f'w_ddm_{p}': [0.2] for p in cca.PARAMS}}).to_csv(
            tmp_path / f'{window}_cohorts.csv', index=False)
        pd.DataFrame([{'target_NM': 'VTA-DA', 'feature': f, 'param': p,
                       'rho': 0.1, 'p_value': 0.5, 'q_value': 0.6}
                      for f in features for p in cca.PARAMS]).to_csv(
            tmp_path / f'{window}_rho.csv', index=False)
        pd.DataFrame([{'window': window, 'target_NM': 'VTA-DA', 'feature': f,
                       'param': 'PC1', 'rho': 0.1, 'p_value': 0.5,
                       'q_value': 0.6}
                      for f in features]).to_csv(
            tmp_path / f'{window}_pc1_rho.csv', index=False)

    cca.plot_figures(tmp_path)

    assert sorted(p.name for p in (tmp_path / 'figures').iterdir()) == \
        sorted([f'{window}{suffix}.svg' for window in cca.WINDOWS
                for suffix in ('', '_rho', '_pc1_rho')]
               + ['pc1_panel.svg', 'pc1_contrast.svg'])


def test_parse_args_plot_only():
    assert cca.parse_args(['--plot-only']).plot_only is True
    assert cca.parse_args([]).plot_only is False
