"""Tests for scripts/response_encoding.py."""
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from iblnm.config import (RESPONSE_DROPPED_TERMS, RESPONSE_MAGNITUDE_COLUMNS,
                          RESPONSES, STIM_ONSET_EVENT)
from iblnm.data import WHEEL_LABEL, PhotometrySession

# The fullest label table: five mains and one interaction.
_FEEDBACK_TERMS = RESPONSE_DROPPED_TERMS['feedback']


def _make_group(magnitudes, regressors):
    """Build a group over ``magnitudes``, beside the merged frame it covers.

    The two frames are given as the store produces them — magnitudes per
    recording x event x trial, regressors per session x trial — and merged
    here, because the pipeline's own frame is merged and the hemisphere-relative
    ``side`` / ``choice_side`` are derived on it.
    """
    from iblnm.data import PhotometrySessionGroup
    from iblnm.task import add_relative_contrast
    recs = pd.DataFrame([{
        'eid': eid, 'subject': subj,
        'brain_region': tnm.split('-')[0], 'hemisphere': 'r',
        'target_NM': tnm, 'NM': tnm.split('-')[1],
        'session_type': 'biased', 'start_time': '2024-01-01T10:00:00',
        'number': 1, 'task_protocol': 'biased_protocol',
    } for eid, subj, tnm in
        magnitudes[['eid', 'subject', 'target_NM']]
        .drop_duplicates().itertuples(index=False)])
    group = PhotometrySessionGroup(recs, one=MagicMock())
    merged = add_relative_contrast(
        magnitudes.merge(regressors, on=['eid', 'trial'], how='left'))
    return group, merged


def _make_movement_group(n_per_cell=50, seed=0):
    """Synthetic group: 2 target_NMs, 3 subjects, 3 contrasts, both events."""
    rng = np.random.default_rng(seed)
    resp_rows, reg_rows = [], []
    trial = 0
    for tnm in ['VTA-DA', 'DR-5HT']:
        for s in range(3):
            eid = f'eid-{tnm}-{s}'
            subj_slope = 0.4 + rng.normal(0, 0.1)
            for contrast in [0.0, 25.0, 100.0]:
                for stim_side in ['left', 'right']:
                    for fb in [1, -1]:
                        for _ in range(n_per_cell):
                            log_rt = rng.normal(-0.7, 0.3)
                            response = (0.3 * (contrast / 100)
                                        + subj_slope * log_rt
                                        + rng.normal(0, 0.5))
                            for event in ['stimOnTrigger_times',
                                          'firstMovement_times',
                                          'feedback_times']:
                                resp_rows.append({
                                    'eid': eid, 'subject': f'subj-{s}',
                                    'target_NM': tnm, 'NM': tnm.split('-')[1],
                                    'brain_region': tnm.split('-')[0],
                                    'hemisphere': 'r', 'event': event,
                                    'trial': trial, 'response': response,
                                })
                            reg_rows.append({
                                'eid': eid, 'trial': trial,
                                'signed_contrast': (contrast if stim_side == 'right'
                                                    else -contrast),
                                'contrast': contrast, 'stim_side': stim_side,
                                'choice': rng.choice([-1, 1]), 'feedbackType': fb,
                                'probabilityLeft': 0.5,
                                'reaction_time': 10 ** log_rt,
                                'movement_time': abs(rng.normal(0.3, 0.1)),
                                'response_time': abs(rng.normal(0.8, 0.2)) + 0.1,
                            })
                            trial += 1
    return _make_group(pd.DataFrame(resp_rows), pd.DataFrame(reg_rows))


class _TraceSession:
    """Session stub carrying the real correction methods over injected data.

    ``mask_subsequent_events`` reads ``trials`` and ``subtract_baseline`` reads
    nothing but its argument, so the correction under test is the pipeline's
    own, not a re-implementation.
    """

    mask_subsequent_events = PhotometrySession.mask_subsequent_events
    subtract_baseline = PhotometrySession.subtract_baseline

    def __init__(self, trials, photometry_responses):
        self.trials = trials
        self.photometry_responses = photometry_responses


class TestConditionTraces:
    """The plotting pass's correction-and-aggregation step: per-trial traces
    in, per-condition means and SEMs out."""

    # Five samples spanning the (-0.1, 0) baseline window, which covers the
    # -0.1 sample alone, so a hand-computed baseline is one number per trial.
    _TIMES = np.array([-0.2, -0.1, 0.0, 0.1, 0.2])

    def _recording(self, traces, feedback_lags=None, eid='e1', subject='m1',
                   hemisphere='r'):
        """One ``(recording row, session)`` pair holding the given traces.

        ``traces`` is one row per trial, one column per entry of ``_TIMES``.
        ``feedback_lags`` places each trial's feedback relative to its stimulus
        onset; the default puts it past the last sample, so nothing is masked.
        """
        n = len(traces)
        if feedback_lags is None:
            feedback_lags = [10.0] * n
        onsets = np.arange(n, dtype=float) * 100
        trials = pd.DataFrame({
            'trial': np.arange(n),
            'stimOnTrigger_times': onsets,
            'feedback_times': onsets + np.asarray(feedback_lags, dtype=float),
        })
        responses = xr.DataArray(
            np.asarray(traces, dtype=float)[None, :, :],
            dims=['event', 'trial', 'time'],
            coords={'event': [STIM_ONSET_EVENT], 'trial': np.arange(n),
                    'time': self._TIMES})
        rec = pd.Series({'eid': eid, 'subject': subject, 'brain_region': 'VTA',
                         'hemisphere': hemisphere, 'target_NM': 'VTA-DA'})
        return rec, _TraceSession(trials, {'VTA': responses})

    def _trials(self, n, eid='e1', subject='m1', contrast=100.0,
                feedback_type=1, probability_left=0.5, hemisphere='r'):
        """The merged trial frame the selection runs on, one row per trial."""
        return pd.DataFrame({
            'eid': eid, 'subject': subject, 'target_NM': 'VTA-DA',
            'brain_region': 'VTA', 'hemisphere': hemisphere,
            'event': STIM_ONSET_EVENT,
            'trial': np.arange(n), 'response': 1.0,
            'contrast': contrast, 'feedbackType': feedback_type,
            'choice': 1, 'response_time': 1.0, 'reaction_time': 0.2,
            'probabilityLeft': probability_left,
            'side': 'contra',
        })

    def test_uncorrected_means_are_the_raw_trace_means(self):
        """With the correction off, each condition's mean at each time point is
        the plain trial mean of the traces as stored."""
        from scripts.response_encoding import condition_traces
        rec, ps = self._recording([[0., 1., 2., 3., 4.],
                                   [2., 3., 4., 5., 6.]])
        agg = condition_traces([(rec, ps)], self._trials(2),
                               ['feedback_times'], correct=False)

        assert agg['mean'].tolist() == [1., 2., 3., 4., 5.]
        assert agg['time'].tolist() == self._TIMES.tolist()
        assert (agg['n'] == 1).all()

    def test_correction_masks_the_next_event_and_subtracts_the_baseline(self):
        """With the correction on, each trial loses the samples past its
        feedback and is shifted by its own ``BASELINE_WINDOW`` mean — here the
        single sample at -0.1 s. The first trial's feedback lands at 0.15 s, so
        its 0.2 s sample is masked and only the second trial is averaged there.
        """
        from scripts.response_encoding import condition_traces
        rec, ps = self._recording([[0., 1., 2., 3., 4.],
                                   [2., 3., 4., 5., 6.]],
                                  feedback_lags=[0.15, 10.0])
        agg = condition_traces([(rec, ps)], self._trials(2), ['feedback_times'],
                               correct=True)

        assert agg['mean'].tolist() == [-1., 0., 1., 2., 3.]

    def test_the_runs_masking_chronology_is_the_traces(self):
        """The masking events come from the run's ``config.RESPONSES`` entry,
        so a window with none — the pre-stimulus ``baseline`` — averages every
        sample the cut holds, feedback included: the first trial's 0.2 s
        sample (3 after its baseline) joins the second's (7)."""
        from scripts.response_encoding import condition_traces
        rec, ps = self._recording([[0., 1., 2., 3., 4.],
                                   [2., 3., 4., 5., 10.]],
                                  feedback_lags=[0.15, 10.0])
        masked, unmasked = (
            condition_traces([(rec, ps)], self._trials(2), masking,
                             correct=True)
            for masking in (['feedback_times'], []))

        assert masked['mean'].iloc[-1] == pytest.approx(7.)
        assert unmasked['mean'].iloc[-1] == pytest.approx(5.)

    def _uneven_cohort(self):
        """Four recordings, flat traces, deliberately unbalanced.

        Mouse m1's right fiber is recorded twice — 4 trials at 0, then 2
        trials at 2 — and its left fiber once, 1 trial at 6. Mouse m2's one
        fiber holds 1 trial at 10.
        """
        recordings = [
            self._recording([[0.] * 5] * 4, eid='e1', subject='m1'),
            self._recording([[2.] * 5] * 2, eid='e2', subject='m1'),
            self._recording([[6.] * 5], eid='e3', subject='m1',
                            hemisphere='l'),
            self._recording([[10.] * 5], eid='e4', subject='m2')]
        trials = pd.concat([self._trials(4, eid='e1', subject='m1'),
                            self._trials(2, eid='e2', subject='m1'),
                            self._trials(1, eid='e3', subject='m1',
                                         hemisphere='l'),
                            self._trials(1, eid='e4', subject='m2')],
                           ignore_index=True)
        return recordings, trials

    def test_averages_fiber_means(self):
        """Fibers are the units: a fiber's sessions are pooled over their
        trials (m1's right fiber means 4/6), a mouse's two hemispheres are two
        fibers, and every fiber weighs the same."""
        from scripts.response_encoding import condition_traces
        recordings, trials = self._uneven_cohort()

        agg = condition_traces(recordings, trials, ['feedback_times'],
                               correct=False)

        assert agg['mean'].tolist() == pytest.approx(
            [(4 / 6 + 6 + 10) / 3] * 5)
        assert agg['n'].tolist() == [3] * 5

    def test_reduces_each_recording_before_reading_the_next(self):
        """Peak memory is what bounds this pass, so no per-trial sample
        survives the recording that produced it: the frame handed to the
        reduction carries one row per condition per recording — here 4
        recordings x 5 time points — not one per trial x time point."""
        import scripts.response_encoding as responses
        from scripts.response_encoding import condition_traces
        recordings, trials = self._uneven_cohort()

        with patch.object(responses, 'aggregate_conditions') as reduce_:
            condition_traces(recordings, trials, ['feedback_times'],
                             correct=False)

        cells = reduce_.call_args.args[0]
        assert len(cells) == 20

    def test_trace_cells_aggregate_to_the_condition_traces(self):
        """The per-recording cells are what ``condition_traces`` pools: one
        row per recording x condition, keyed by the fiber and the condition
        factors, and aggregating them reproduces its output exactly."""
        from iblnm.analysis import aggregate_conditions, aggregation_keys
        from scripts.response_encoding import (
            FIBER_COLS, TRACE_CELL_FACTORS, TRACE_CONDITIONS,
            TRACE_GROUP_COLS, condition_traces, trace_cells)
        recordings, trials = self._uneven_cohort()

        cells = trace_cells(recordings, trials, ['feedback_times'])

        assert cells.columns.tolist() == [
            *aggregation_keys([*TRACE_GROUP_COLS, *TRACE_CELL_FACTORS],
                              FIBER_COLS), 'value', 'n_trials']
        pd.testing.assert_frame_equal(
            aggregate_conditions(cells, 'value', TRACE_GROUP_COLS,
                                 unit_cols=FIBER_COLS, count_col='n_trials',
                                 center_across=TRACE_CONDITIONS),
            condition_traces(recordings, trials, ['feedback_times']))

    def test_averages_the_trials_the_models_are_fitted_on(self):
        """The frame handed in is the trial set, with no selection re-derived:
        the stored magnitudes already carry the trials the models fitted, so
        every row of them is averaged."""
        from scripts.response_encoding import condition_traces
        rec, ps = self._recording([[0.] * 5, [10.] * 5, [100.] * 5])
        trials = self._trials(3)
        trials['probabilityLeft'] = [0.5, 0.8, 0.5]
        trials['choice'] = [1, 1, 0]

        agg = condition_traces([(rec, ps)], trials, ['feedback_times'],
                               correct=False)

        assert agg['mean'].tolist() == [pytest.approx(110 / 3)] * 5

    def test_averages_a_frame_carrying_only_the_stored_columns(self):
        """The magnitude frame the script hands in carries
        ``RESPONSE_MAGNITUDE_COLUMNS`` plus whichever factors the run's
        ``RESPONSES`` entry derived, so the conditions averaged within must be
        drawn from that set alone."""
        from scripts.response_encoding import condition_traces
        rec, ps = self._recording([[0., 1., 2., 3., 4.],
                                   [2., 3., 4., 5., 6.]])
        trials = self._trials(2)
        stored = trials[[col for col in RESPONSE_MAGNITUDE_COLUMNS
                         if col in trials]]

        agg = condition_traces([(rec, ps)], stored, ['feedback_times'],
                               correct=False)

        assert agg['mean'].tolist() == [1., 2., 3., 4., 5.]


class _LinkSession:
    """Session stub exposing what the fitting link function calls and reads.

    The link function is the only place a session's state becomes group data,
    so what it is responsible for is sequencing the calls and handing back the
    right views — not the modelling itself, which is covered against real
    sessions in ``tests/test_data.py``. This stub records the arguments it was
    passed and plants the frames those steps would have produced, including
    the one piece of state the ordering turns on: ``filter_trials`` narrows
    the ``trials`` and ``response_magnitudes`` views, and trial 2 is the row it
    drops.
    """

    _MASKED_AWAY_TRIAL = 2

    def __init__(self):
        self._magnitudes = pd.DataFrame(
            {'trial': [0, 1, 2], 'response': [0.5, 0.7, np.nan],
             'hemisphere': ['r', 'r', 'r']})
        self._trials = pd.DataFrame(
            {'trial': [0, 1, 2], 'signed_contrast': [-25.0, 25.0, 100.0],
             'stim_side': ['left', 'right', 'right'], 'choice': [1, -1, 1],
             'reaction_time': [0.15, 0.30, 0.45],
             'stimOnTrigger_times': [2.0, 5.0, 8.0],
             'feedback_times': [2.5, 5.5, 8.5]})
        self.trials = self._trials
        # Constant |velocity| per trial over 0–0.5 s, so any window mean is
        # that trial's value.
        self.wheel_responses = {WHEEL_LABEL: xr.DataArray(
            np.repeat([[-1.5], [2.0], [-2.5]], 6, axis=1)[None],
            dims=['event', 'trial', 'time'],
            coords={'event': ['stimOnTrigger_times'], 'trial': [0, 1, 2],
                    'time': np.arange(6) / 10})}
        self.fits = pd.DataFrame({'predictor': ['contrast'],
                                  'delta_r2': [0.04]})
        self.fitted = None
        self.filtered = None
        self.called = []

    def __getattr__(self, name):
        """Record the load and extract calls and do nothing else.

        The measurement sequence is what the link function is responsible for
        ordering, not for computing; the stub plants the frames those steps
        would have produced.
        """
        if name.startswith(('load_', 'extract_')):
            return lambda *args, **kwargs: self.called.append(
                (name, args, kwargs))
        raise AttributeError(name)

    def window_mean_speed(self, window, masking_events):
        """The real reduction of the planted wheel cut."""
        return PhotometrySession.window_mean_speed(self, window,
                                                   masking_events)

    def mask_subsequent_events(self, responses, masking_events):
        return PhotometrySession.mask_subsequent_events(self, responses,
                                                        masking_events)

    def add_trial_columns(self, frame, name='mean_speed'):
        """The real join, kept on the frame ``filter_trials`` narrows.

        Unlike the load and extract steps, this one leaves something the fit
        reads back — the wheel speed — so the stub does the work rather than
        only recording the call.
        """
        self.called.append(('add_trial_columns', (frame,), {}))
        self._trials = PhotometrySession.add_trial_columns(self, frame, name)
        return self._trials

    @property
    def response_magnitudes(self):
        return self._magnitudes[self._magnitudes['trial']
                                .isin(self.trials['trial'])]

    def masking_diagnostics(self):
        return self._magnitudes

    def fit_responses(self, dropped_terms, donors, **criteria):
        self.fitted = (dropped_terms, donors, criteria)
        return self.fits

    def filter_trials(self, **criteria):
        self.filtered = criteria
        self.trials = self._trials[self._trials['trial']
                                   != self._MASKED_AWAY_TRIAL]


class TestLinkFunctions:
    """The module-level functions ``group.process`` maps over the sessions:
    each sequences one session's own calls and returns plain data, holding no
    reference to a group."""

    def test_fit_session_forwards_its_arguments_and_returns_three_frames(self):
        from scripts.response_encoding import MODEL_TRIAL_CRITERIA, fit_session
        ps = _LinkSession()
        dropped_terms = {'contrast': ('{response} ~ contrast + mean_speed',
                                      ['contrast'])}
        donors = {'eid-1': 'donor'}

        magnitudes, fits, unfiltered = fit_session(
            ps, RESPONSES['stimulus'], dropped_terms, donors)

        # The focal session's trials must carry the wheel-speed control too;
        # the shared criteria, which the donors read, do not require it.
        criteria = {**MODEL_TRIAL_CRITERIA,
                    'complete': [*MODEL_TRIAL_CRITERIA['complete'],
                                 'mean_speed']}
        assert ps.fitted == (dropped_terms, donors, criteria)
        assert fits is ps.fits
        # The fitting loop leaves the mask on one fiber x event; the same
        # criteria are re-applied without one before the view is read.
        assert ps.filtered == criteria
        assert list(magnitudes['trial']) == [0, 1]
        # Right-hemisphere fiber, so the left stimulus of trial 0 is contra.
        assert list(magnitudes['side']) == ['contra', 'ipsi']

    @pytest.mark.parametrize('formula, control', [
        ('{response} ~ contrast + mean_speed', ['mean_speed']),
        ('{response} ~ contrast', [])])
    def test_fit_session_applies_the_criteria_it_is_passed(self, formula,
                                                           control):
        """A caller's own trial selection replaces the module's, with the
        wheel-speed control required present on top only when a formula
        holds it."""
        from scripts.response_encoding import MODEL_TRIAL_CRITERIA, fit_session
        ps = _LinkSession()
        dropped_terms = {'contrast': (formula, ['contrast'])}
        custom = {**MODEL_TRIAL_CRITERIA,
                  'complete': [*MODEL_TRIAL_CRITERIA['complete'],
                               'quiescencePeriod']}

        fit_session(ps, RESPONSES['stimulus'], dropped_terms, {},
                    criteria=custom)

        expected = {**custom, 'complete': [*custom['complete'], *control]}
        assert ps.fitted[2] == expected
        assert ps.filtered == expected

    def test_fit_session_returns_the_masking_frame_unfiltered(self):
        """The third frame is taken before the mask exists, so it keeps the
        trial the filtered view drops — the trial whose window was masked end
        to end is exactly what the masking diagnostic counts."""
        from scripts.response_encoding import fit_session
        ps = _LinkSession()

        magnitudes, _, unfiltered = fit_session(
            ps, RESPONSES['stimulus'],
            {'contrast': ('{response} ~ contrast', ['contrast'])}, {})

        assert list(unfiltered['trial']) == [0, 1, 2]
        assert ps._MASKED_AWAY_TRIAL not in set(magnitudes['trial'])
        # Trial-level columns are joined on either side of the mask.
        assert 'side' in unfiltered.columns

    def test_stimulus_run_joins_the_window_mean_speed(self):
        """The stimulus formulas hold `mean_speed`, so the run joins the mean
        |velocity| over its own window, magnitudes and unfiltered frame
        alike."""
        from scripts.response_encoding import fit_session
        ps = _LinkSession()

        magnitudes, _, unfiltered = fit_session(
            ps, RESPONSES['stimulus'], RESPONSE_DROPPED_TERMS['stimulus'], {})

        assert ('load_responses', ('wheel',), {}) in ps.called
        assert unfiltered['mean_speed'].tolist() == [1.5, 2.0, 2.5]
        assert magnitudes['mean_speed'].tolist() == [1.5, 2.0]

    def test_mean_speed_is_measured_over_the_entry_window(self):
        """The window and masking come from the entry: a window past the
        trial's feedback leaves no sample, so the speed is NaN."""
        from scripts.response_encoding import fit_session
        ps = _LinkSession()
        entry = {**RESPONSES['stimulus'], 'window': (0.55, 0.65)}

        _, _, unfiltered = fit_session(
            ps, entry, RESPONSE_DROPPED_TERMS['stimulus'], {})

        assert unfiltered['mean_speed'].isna().all()

    @pytest.mark.parametrize('window', ['baseline', 'feedback'])
    def test_runs_without_the_control_never_load_the_wheel(self, window):
        from scripts.response_encoding import fit_session
        ps = _LinkSession()

        _, _, unfiltered = fit_session(
            ps, RESPONSES[window], RESPONSE_DROPPED_TERMS[window], {})

        assert 'mean_speed' not in unfiltered.columns
        assert not [call for call in ps.called
                    if call[0] == 'load_responses' and call[1] == ('wheel',)]

    @pytest.mark.parametrize('window', list(RESPONSES))
    def test_the_entry_defines_the_measurement(self, window):
        """The run's entry — not a module-level default — supplies the window
        averaged, the events masked past, whether the baseline is subtracted
        and the one event measured, so a `baseline` run measures the
        pre-stimulus interval and a run carries a single event throughout."""
        from scripts.response_encoding import fit_session
        ps = _LinkSession()
        entry = RESPONSES[window]

        fit_session(
            ps, entry, {'contrast': ('{response} ~ contrast', ['contrast'])},
            {})

        measured = [(args, kwargs) for name, args, kwargs in ps.called
                    if name == 'extract_response_magnitudes']
        assert measured == [((entry['window'], entry['masking_events'],
                              entry['baseline_correct']),
                             {'events': [entry['event']]})]


class TestPrepareDonor:
    """The first pass's link function, against real sessions.

    A donor frame is the response-independent selection coded on one frame per
    session, so what has to hold is the row set, the columns and the trial
    order — not the modelling, which never sees a donor's responses because it
    has none.
    """

    def test_donor_frame_is_built_without_loading_photometry(self, monkeypatch):
        from iblnm.config import PERSESSION_REGRESSORS
        from scripts.response_encoding import prepare_donor
        from tests.test_data import _donorless_session

        ps = _donorless_session(unusable_trials=True)
        monkeypatch.setattr(
            PhotometrySession, 'load_responses',
            lambda *args, **kwargs: pytest.fail('photometry was loaded'))

        donor = prepare_donor(ps)
        assert set(PERSESSION_REGRESSORS) <= set(donor.frame.columns)
        assert 'response' not in donor.frame.columns
        assert donor.frame[PERSESSION_REGRESSORS].notna().all().all()

    def test_donor_rows_are_the_response_independent_selection(self):
        """Only the trials-only exclusions bite, so a donor frame is longer
        than the same session's focal cells, which also drop the trials whose
        response is null."""
        from iblnm.data import response_column
        from scripts.response_encoding import (MODEL_TRIAL_CRITERIA,
                                       prepare_donor)
        from tests.test_data import (_add_second_recording, _donorless_session,
                                     _make_session_for_persession,
                                     _measured_session)

        # The second recording carries no signal on its first 30 trials, so
        # its cells lose those rows and the donor frame does not.
        ps = _measured_session(_add_second_recording(
            _make_session_for_persession(unusable_trials=True), n_missing=30))
        trials = ps.trials
        expected = ((trials['choice'] != 0)
                    & (trials['response_times']
                       - trials['stimOnTrigger_times'] > 0.05)
                    & trials[['contrast', 'stim_side', 'feedbackType',
                              'iti']].notna().all(axis=1)).sum()

        criteria = dict(MODEL_TRIAL_CRITERIA)
        ps.add_trial_columns(ps.cell_magnitudes('DR-l', STIM_ONSET_EVENT))
        ps.filter_trials(
            **{**criteria,
               'complete': [*criteria['complete'],
                            response_column('DR-l', STIM_ONSET_EVENT)]})
        donor = prepare_donor(_donorless_session(unusable_trials=True,
                                                 n_trials=len(trials)))

        assert len(donor.frame) == expected
        assert len(donor.frame) > len(ps.trials)

    def test_donor_frame_drops_the_trials_coding_would_falsify(self):
        """A blank the coding hides is still a hole.

        `code_predictors` codes `side`, `choice_side` and `reward` through
        `np.where`, so a blank `stim_side` or `feedbackType` comes out as the
        opposite level rather than as a blank — nothing downstream could catch
        it. Four of the fixture's defective trials are the criteria's whole
        job: no ``iti`` on the first, and the three blanks. The fifth, trial
        1, lacks only a mean speed, which a donor never carries, so it
        survives.
        """
        from scripts.response_encoding import prepare_donor
        from tests.test_data import _donorless_session

        donor = prepare_donor(_donorless_session(unusable_trials=True))

        assert set(donor.frame['trial']).isdisjoint({0, 2, 3, 4})
        assert 1 in set(donor.frame['trial'])

    def test_donor_frame_applies_the_criteria_it_is_passed(self):
        """A bound the caller adds drops the trials outside it."""
        from scripts.response_encoding import MODEL_TRIAL_CRITERIA, prepare_donor
        from tests.test_data import _donorless_session

        custom = {**MODEL_TRIAL_CRITERIA,
                  'bounds': {**MODEL_TRIAL_CRITERIA['bounds'],
                             'trial': ('<', 50)}}

        default = prepare_donor(_donorless_session()).frame['trial']
        bounded = prepare_donor(_donorless_session(), criteria=custom).frame

        assert (default >= 50).any()
        assert list(bounded['trial']) == [t for t in default if t < 50]

    def test_donor_frame_preserves_trial_order(self):
        from scripts.response_encoding import prepare_donor
        from tests.test_data import _donorless_session

        ps = _donorless_session()
        every_trial = set(ps.trials['trial'])
        trial = prepare_donor(ps).frame['trial']
        assert trial.is_monotonic_increasing
        assert set(trial) <= every_trial


class TestComputeMaskingDiagnostics:
    """How much of the response window the masking removed, per trial type and
    cohort, reported alongside every contrast-dependent result."""

    _WINDOW = (0.1, 0.35)

    def _magnitudes(self, masked_fractions, reaction_times=None):
        """One recording-event cell, one trial per entry of the given lists.

        Every trial is a go trial with a real response time and a
        non-negative reaction time, so nothing is dropped by the modeling
        selection and the trial count equals the list length.
        """
        n = len(masked_fractions)
        if reaction_times is None:
            reaction_times = [0.2] * n
        magnitudes = pd.DataFrame({
            'eid': 'e1', 'subject': 'm1', 'session_type': 'biased',
            'NM': 'DA', 'target_NM': 'VTA-DA', 'brain_region': 'VTA',
            'hemisphere': 'r', 'event': 'stimOnTrigger_times',
            'trial': np.arange(n), 'response': 1.0,
            'masked_fraction': masked_fractions,
        })
        regressors = pd.DataFrame({
            'eid': 'e1', 'trial': np.arange(n), 'contrast': 100.0,
            'stim_side': 'right', 'signed_contrast': 100.0,
            'feedbackType': 1, 'choice': 1, 'response_time': 1.0,
            'reaction_time': reaction_times, 'probabilityLeft': 0.5,
        })
        return _make_group(magnitudes, regressors)[1]

    def _cell(self, masked_fractions, reaction_times=None):
        from scripts.response_encoding import compute_masking_diagnostics
        frame = compute_masking_diagnostics(
            self._magnitudes(masked_fractions, reaction_times),
            window=self._WINDOW)
        assert len(frame) == 1
        return frame.iloc[0]

    def test_partially_masked_cell(self):
        """Half the trials lose half their window: a quarter of the window is
        masked on average, over half the trials, none of them end to end."""
        cell = self._cell([0.5] * 5 + [0.0] * 5)
        assert cell['n_trials'] == 10
        assert cell['masked_fraction_mean'] == pytest.approx(0.25)
        assert cell['pct_any_masked'] == pytest.approx(50.0)
        assert cell['pct_fully_masked'] == pytest.approx(0.0)

    def test_fully_masked_trial_counts_as_masked_too(self):
        """A window masked end to end is one of the trials with any masking."""
        cell = self._cell([1.0, 0.0, 0.0, 0.0])
        assert cell['pct_any_masked'] == pytest.approx(25.0)
        assert cell['pct_fully_masked'] == pytest.approx(25.0)

    def test_movement_inside_the_window_is_counted_by_reaction_time(self):
        """First movement at 0.2 s falls inside a (0.1, 0.35) window; one at
        0.5 s does not."""
        cell = self._cell([0.0] * 4, reaction_times=[0.2, 0.2, 0.5, 0.5])
        assert cell['pct_move_in_window'] == pytest.approx(50.0)

    def test_counts_the_trials_no_model_saw(self):
        """The frame is counted as handed in, not re-selected.

        A no-go trial whose window was masked end to end carries no response
        and is fitted by nothing; it is exactly what the diagnostic exists to
        report, so it must survive into the count. Re-deriving a modeling
        selection here would drop it and report no masking at all.
        """
        from scripts.response_encoding import compute_masking_diagnostics
        magnitudes = self._magnitudes([1.0, 0.0])
        magnitudes['choice'] = [0, 1]
        magnitudes['response'] = [np.nan, 1.0]

        cell = compute_masking_diagnostics(
            magnitudes, window=self._WINDOW).iloc[0]

        assert cell['n_trials'] == 2
        assert cell['pct_fully_masked'] == pytest.approx(50.0)

    def test_cells_split_by_target_event_contrast_and_feedback(self):
        """The frame's grain: one row per (target_NM, event, contrast,
        feedbackType), carrying the schema's columns."""
        from scripts.response_encoding import compute_masking_diagnostics
        from iblnm.config import MASKING_DIAGNOSTIC_COLUMNS
        magnitudes = self._magnitudes([0.0] * 4)
        magnitudes['contrast'] = [100.0, 100.0, 0.0, 0.0]
        magnitudes['feedbackType'] = [1, -1, 1, -1]
        frame = compute_masking_diagnostics(magnitudes, window=self._WINDOW)
        assert list(frame.columns) == MASKING_DIAGNOSTIC_COLUMNS
        assert len(frame) == 4
        assert (frame['n_trials'] == 1).all()


class TestPlotTraceFigures:
    """The event-triggered averages: one figure per cohort, from the saved
    trace-cell table."""

    _TIMES = (-0.1, 0.0, 0.1)

    def _group(self):
        """Group stub whose two recordings are one cohort each."""
        group = MagicMock()
        group.recordings = pd.DataFrame({
            'eid': ['e1', 'e2'], 'subject': ['m1', 'm2'],
            'brain_region': ['VTA', 'DR'], 'hemisphere': ['r', 'r'],
            'target_NM': ['VTA-DA', 'DR-5HT']})
        return group

    def _cells(self, vta_values=(0.5, 0.5, 0.5), dr_values=(0.5, 0.5, 0.5)):
        """A trace-cell table as ``trace_cells`` writes it: one recording per
        cohort, one condition, one row per time point."""
        rows = [{'target_NM': target_nm, 'event': STIM_ONSET_EVENT,
                 'contrast': 100.0, 'feedbackType': 1, 'time': t,
                 'side': 'contra', 'probabilityLeft': 0.5, 'eid': eid,
                 'brain_region': region, 'subject': subject,
                 'hemisphere': 'r', 'value': value, 'n_trials': 4}
                for target_nm, eid, region, subject, values in (
                    ('VTA-DA', 'e1', 'VTA', 'm1', vta_values),
                    ('DR-5HT', 'e2', 'DR', 'm2', dr_values))
                for t, value in zip(self._TIMES, values)]
        return pd.DataFrame(rows)

    def test_one_figure_per_cohort_without_opening_a_session(self, tmp_path):
        from scripts import response_encoding as responses
        with patch.object(PhotometrySession, 'load_h5') as load_h5:
            responses.plot_trace_figures(self._cells(),
                                         self._group().recordings, tmp_path)

        assert {p.name for p in tmp_path.glob('*.svg')} == {
            'VTA-DA_traces.svg', 'DR-5HT_traces.svg'}
        load_h5.assert_not_called()

    def test_draws_each_cohorts_aggregated_cells(self, tmp_path):
        """The drawer receives ``aggregate_conditions`` over that cohort's rows
        of the table: fibers pooled over sessions by ``n_trials``, then
        averaged with equal weight."""
        from iblnm.analysis import aggregate_conditions
        from scripts import response_encoding as responses
        cells = self._cells(vta_values=(1.0, 2.0, 3.0))
        with patch.object(responses, 'plot_mean_response_traces') as drawer:
            responses.plot_trace_figures(cells, self._group().recordings,
                                         tmp_path)

        drawn = {call.args[1]: call.args[0] for call in drawer.call_args_list}
        for target_nm, cohort_cells in cells.groupby('target_NM'):
            pd.testing.assert_frame_equal(
                drawn[target_nm],
                aggregate_conditions(
                    cohort_cells, 'value', responses.TRACE_GROUP_COLS,
                    unit_cols=responses.FIBER_COLS, count_col='n_trials',
                    center_across=responses.TRACE_CONDITIONS))

    def test_reads_each_file_once_and_skips_regions_without_a_cut(self,
                                                                  tmp_path):
        """A two-region session is read once and yields both its recordings;
        a region carrying no stored cut yields nothing, as in the modelling
        pass, rather than aborting the cohort."""
        from scripts.response_encoding import _cohort_recordings
        (tmp_path / 'e1.h5').touch()
        session = MagicMock(filepath=tmp_path / 'e1.h5')
        session.photometry_responses = {'VTA': 'cut'}
        group = MagicMock(_sessions={'e1': session})
        group._get_session.return_value = session
        cohort = pd.DataFrame({'eid': ['e1', 'e1'],
                               'brain_region': ['VTA', 'SNc'],
                               'target_NM': ['VTA-DA', 'SNc-DA']})

        yielded = list(_cohort_recordings(group, cohort))

        assert [rec['brain_region'] for rec, _ in yielded] == ['VTA']
        assert session.load_h5.call_count == 1

    def test_insets_only_where_configured(self, tmp_path):
        """The small-response cohorts named in ``TRACE_INSET_TARGETNMS`` get
        their panels redrawn on their own scale; the others do not."""
        from scripts import response_encoding as responses
        from iblnm.config import TRACE_INSET_TARGETNMS
        with patch.object(responses, 'plot_mean_response_traces') as drawer:
            responses.plot_trace_figures(
                self._cells(), self._group().recordings, tmp_path)

        insets = {call.args[1]: call.kwargs['inset']
                  for call in drawer.call_args_list}
        assert insets == {'VTA-DA': False,
                          'DR-5HT': 'DR-5HT' in TRACE_INSET_TARGETNMS}

    def test_normalize_scales_each_cohort_by_its_peak_absolute_mean(
            self, tmp_path):
        """One factor per cohort, the largest absolute mean across its panels,
        divides the means and the SEMs alike: the trough that sets the peak
        lands on -1. The y-limits are one range for every cohort, spanning
        the lowest and highest band among them plus a margin, so no trace is
        clipped and the figures still read side by side. The drawer is told
        the scale changed, and no inset is drawn on it."""
        from scripts import response_encoding as responses
        cells = self._cells(vta_values=(-0.5, 1.0, 2.0),
                            dr_values=(0.5, -2.0, 1.0))
        with patch.object(responses, 'plot_mean_response_traces') as drawer:
            responses.plot_trace_figures(
                cells, self._group().recordings, tmp_path, normalize=True)

        drawn = {call.args[1]: call.args[0] for call in drawer.call_args_list}
        assert drawn['DR-5HT']['mean'].tolist() == [0.25, -1.0, 0.5]
        assert drawn['VTA-DA']['mean'].tolist() == [-0.25, 0.5, 1.0]
        for call in drawer.call_args_list:
            # One fiber per cohort: no SEM, so the bands are the means alone,
            # -1 to 1, and the margin is 5% of that span.
            assert call.args[0]['sem'].isna().all()
            assert call.kwargs['ylim'] == pytest.approx((-1.1, 1.1))
            assert call.kwargs['ylabel'] == responses.NORMALIZED_TRACE_YLABEL
            assert call.kwargs['inset'] is False
        saved = {call.args[0].name
                 for call in drawer.return_value.savefig.call_args_list}
        assert saved == {'VTA-DA_traces_normalized.svg',
                         'DR-5HT_traces_normalized.svg'}


class TestPlotResponseFigures:
    """The contrast curves: aggregated in the script, drawn by ``vis``."""

    def test_one_file_per_target_event_and_unit(self, tmp_path):
        from scripts.response_encoding import plot_response_figures
        plot_response_figures(_make_movement_group(n_per_cell=5)[1], tmp_path)

        names = {p.name for p in tmp_path.glob('*.svg')}
        assert names == {
            f'{target_nm}_{event}_response{suffix}.svg'
            for target_nm in ('VTA-DA', 'DR-5HT')
            for event in ('stimOnTrigger', 'firstMovement', 'feedback')
            for suffix in ('_trials', '_mice')}

    def test_targets_share_ylim_within_event_and_unit(self, tmp_path):
        """Every target's figure of one event and unit spans the same y-range,
        one covering every target's error bars."""
        from scripts import response_encoding as responses
        _, magnitudes = _make_movement_group(n_per_cell=5)

        with patch.object(responses, 'plot_relative_contrast') as drawer:
            responses.plot_response_figures(magnitudes, tmp_path,
                                            units={'trials': None})

        by_title = {}
        for call in drawer.call_args_list:
            agg_df = call.args[0]
            by_title.setdefault(agg_df['event'].iloc[0], []).append(
                (call.kwargs['ylim'], agg_df))
        for event, figures in by_title.items():
            assert len(figures) == 2
            assert figures[0][0] == figures[1][0]
            low, high = figures[0][0]
            for _, agg_df in figures:
                assert low <= (agg_df['mean'] - agg_df['sem']).min()
                assert high >= (agg_df['mean'] + agg_df['sem']).max()

    def test_hands_the_drawer_pooled_condition_means(self, tmp_path):
        """The frame ``plot_relative_contrast`` receives is the pooled mean of
        that cohort-event's trials, one row per (side, contrast, outcome)."""
        from scripts import response_encoding as responses
        _, magnitudes = _make_movement_group(n_per_cell=5)
        magnitudes = magnitudes[magnitudes['event'] == 'stimOnTrigger_times']

        with patch.object(responses, 'plot_relative_contrast') as drawer:
            responses.plot_response_figures(magnitudes, tmp_path,
                                            units={'trials': None})

        agg_df, target_nm, _ = drawer.call_args_list[0].args
        cell = magnitudes[magnitudes['target_NM'] == target_nm]
        expected = (cell.groupby(['side', 'contrast', 'feedbackType'])
                    ['response'].mean().sort_index())
        drawn = (agg_df.set_index(['side', 'contrast', 'feedbackType'])
                 ['mean'].sort_index())
        pd.testing.assert_series_equal(drawn, expected, check_names=False)


class TestPlotMaskingFigures:
    """The masking diagnostics save loop: one figure per cohort-event."""

    def test_one_file_per_target_and_event(self, tmp_path):
        from scripts.response_encoding import plot_masking_figures
        diagnostics = pd.DataFrame([
            {'target_NM': target_nm, 'event': event, 'contrast': 100.0,
             'feedbackType': 1, 'n_trials': 50, 'masked_fraction_mean': 0.2,
             'pct_any_masked': 20.0, 'pct_fully_masked': 5.0,
             'pct_move_in_window': 60.0}
            for target_nm in ['VTA-DA', 'DR-5HT']
            for event in ['stimOnTrigger_times', 'feedback_times']
        ])
        plot_masking_figures(diagnostics, tmp_path)
        assert {p.name for p in tmp_path.glob('*.svg')} == {
            'VTA-DA_stimOnTrigger_masking.svg', 'VTA-DA_feedback_masking.svg',
            'DR-5HT_stimOnTrigger_masking.svg', 'DR-5HT_feedback_masking.svg'}


class TestTargetPvalueTable:
    """The per-target swap test, derived from the stored nulls without
    refitting and corrected within target × window × term class."""

    def test_qvalue_families_are_target_window_term_class(self):
        """One target, the stimulus and feedback windows' labels: the q-values
        form four families — 3 and 1 stimulus labels, 5 and 1 feedback — and
        each family's q-values are the Benjamini-Hochberg correction of that
        family's p-values alone. Rows are kept apart by window, which the
        table carries."""
        from iblnm.analysis import add_fdr_qvalues
        from scripts.response_encoding import target_pvalue_table
        rng = np.random.default_rng(0)
        ols = pd.DataFrame([
            {'eid': f'e{i}', 'subject': f'm{i % 2}', 'window': window,
             'target_NM': 'VTA-DA', 'brain_region': 'VTA',
             'event': RESPONSES[window]['event'], 'predictor': predictor,
             'delta_r2': 0.01, 'delta_r2_above_null': 0.008,
             'likelihood_ratio': rng.chisquare(1),
             'null': rng.chisquare(1, size=20), 'n_donors': 20}
            for window in ('stimulus', 'feedback') for i in range(4)
            for predictor in RESPONSE_DROPPED_TERMS[window]])

        table = target_pvalue_table(ols)

        families = table.groupby(['window', 'term_class'], sort=False)
        assert families.size().to_dict() == {
            ('stimulus', 'main'): 3, ('stimulus', 'interaction'): 1,
            ('feedback', 'main'): 5, ('feedback', 'interaction'): 1}
        for _, family in families:
            alone = add_fdr_qvalues(family.drop(columns='q_value'))
            assert family['q_value'].to_numpy() == pytest.approx(
                alone['q_value'].to_numpy())


class TestPlotPersessionFigures:
    """The persession figure step plots from the merged OLS frame it is
    handed, at the grain the caller read it in."""

    def _stub_frame(self):
        """Per-recording OLS rows over all twelve drop-one labels.

        Main-effect ΔR² above null runs 0.12-0.22 and interaction 0.021-0.022,
        the order-of-magnitude gap the two shared y-scales exist for. The raw
        ``delta_r2`` sits 0.5 above, so a range taken from it is out of place.
        """
        rows = []
        for s in range(3):
            for p in _FEEDBACK_TERMS:
                delta = (0.001 if ':' in p else 0.1) * (1 + s / 2)
                rows.append({
                    'eid': f'e{s}', 'subject': f's{s}', 'target_NM': 'VTA-DA',
                    'brain_region': 'VTA', 'event': 'stimOnTrigger_times',
                    'predictor': p, 'n_trials': 100, 'r2_reference': 0.5,
                    'r2_reference_adj': 0.45, 'delta_r2': delta + 0.52,
                    'delta_r2_above_null': delta + 0.02,
                    'delta_r2_adj': delta,
                    'coef': 0.2, 'coef_se': 0.05, 'p_value': 0.01,
                    'q_value': 0.02, 'n_donors': 700})
        return pd.DataFrame(rows)

    def _two_target_frame(self):
        """The stub frame for VTA-DA plus a DR-5HT copy with its own mice and
        three times the ΔR², so the two targets span different ranges."""
        frame = self._stub_frame()
        return pd.concat([frame, frame.assign(
            target_NM='DR-5HT', brain_region='DR',
            subject='d' + frame['subject'], eid='d' + frame['eid'],
            delta_r2_above_null=3 * frame['delta_r2_above_null'])],
            ignore_index=True)

    @staticmethod
    def _target_table(results):
        """A per-target table over ``results``: one row per target × event ×
        label, pooled ΔR² above null at the cell mean and the interval at its
        range."""
        return (results.groupby(['target_NM', 'event', 'predictor'])
                ['delta_r2_above_null']
                .agg(delta_r2_above_null='mean',
                     delta_r2_above_null_low='min',
                     delta_r2_above_null_high='max')
                .reset_index().assign(p_value=0.005, q_value=0.01))

    def test_ylim_padded_around_the_class_values(self):
        """``dropone_ylim`` spans the class's ``delta_r2_above_null`` with a
        5% pad, and has no range to give when the values are absent or all
        equal."""
        from scripts.response_encoding import dropone_ylim
        from iblnm.vis import dropone_term_classes
        frame = self._stub_frame()

        low, high = dropone_ylim(
            frame, dropone_term_classes(_FEEDBACK_TERMS)['main'])
        assert (low, high) == pytest.approx((0.12 - 0.005, 0.22 + 0.005))
        flat = frame.assign(delta_r2_above_null=0.03)
        assert dropone_ylim(flat, ['contrast']) is None  # one value repeated
        assert dropone_ylim(frame, ['no_such_term']) is None

    def test_two_files_per_target_nm_and_the_total_r2(self, tmp_path):
        """The frame, the per-target table and the output directory are the
        whole input — no group. Each target-NM gets a main-effect and an
        interaction figure, plus the single full-model R² figure, and no
        per-label figure. This exercises the real figures rather than a
        mock."""
        from scripts import response_encoding as responses
        results = self._two_target_frame()

        fig_dir = tmp_path / 'models'
        fig_dir.mkdir()
        responses.plot_model_figures(results, self._target_table(results),
                                     fig_dir, _FEEDBACK_TERMS)

        names = {p.name for p in fig_dir.glob('*.svg')}
        assert names == {'VTA-DA_main.svg', 'VTA-DA_interaction.svg',
                         'DR-5HT_main.svg', 'DR-5HT_interaction.svg',
                         'response_ols_models_total_r2.svg'}
        assert all(p.stat().st_size > 0 for p in fig_dir.glob('*.svg'))

    def test_a_window_without_interactions_draws_its_mains_alone(
            self, tmp_path):
        """The baseline window tests one main effect and no interaction: each
        target gets its main-effect figure and no empty interaction figure,
        and the full-model R² is read off that main effect, whose reference
        is the window's only model."""
        from scripts import response_encoding as responses
        baseline = RESPONSE_DROPPED_TERMS['baseline']
        results = self._stub_frame()
        results = results[results['predictor'] == 'log_iti'].assign(
            event=STIM_ONSET_EVENT)
        fig_dir = tmp_path / 'models'
        fig_dir.mkdir()

        responses.plot_model_figures(results, self._target_table(results),
                                     fig_dir, baseline)

        assert {p.name for p in fig_dir.glob('*.svg')} == {
            'VTA-DA_main.svg', 'response_ols_models_total_r2.svg'}

    def test_ylim_per_target_and_term_class_from_its_own_rows(self, tmp_path):
        """Each figure spans its own target's ΔR² over its own term class, and
        is handed that class's labels, from the label table given, and the
        per-target table."""
        import matplotlib.pyplot as plt
        from scripts import response_encoding as responses
        from iblnm.vis import dropone_term_classes

        fig_dir = tmp_path / 'models'
        fig_dir.mkdir()
        results = self._two_target_frame()
        table = self._target_table(results)
        target_mock = MagicMock(side_effect=lambda *a, **k: plt.figure())
        with patch.object(responses, 'plot_unique_contribution', target_mock):
            responses.plot_model_figures(results, table, fig_dir,
                                         _FEEDBACK_TERMS)

        calls = {(call.kwargs['target_nm'], tuple(call.kwargs['terms'])):
                 call.kwargs for call in target_mock.call_args_list}
        classes = dropone_term_classes(_FEEDBACK_TERMS)
        mains = tuple(classes['main'])
        interactions = tuple(classes['interaction'])
        assert set(calls) == {(t, terms) for t in ('VTA-DA', 'DR-5HT')
                              for terms in (mains, interactions)}
        # VTA-DA's mains span 0.12-0.22, its interactions 0.021-0.022;
        # DR-5HT's are three times VTA-DA's.
        assert calls[('VTA-DA', mains)]['ylim'] == pytest.approx(
            (0.12 - 0.005, 0.22 + 0.005))
        assert calls[('DR-5HT', mains)]['ylim'] == pytest.approx(
            (0.36 - 0.015, 0.66 + 0.015))
        assert calls[('VTA-DA', interactions)]['ylim'] == pytest.approx(
            (0.021 - 0.00005, 0.022 + 0.00005))
        assert all(kwargs['target_pvalues'] is table
                   for kwargs in calls.values())


class TestWindowOutputs:
    """One window per run, one directory tree per window."""

    def test_directories_are_created_under_the_window(self, tmp_path,
                                                      monkeypatch):
        from scripts import response_encoding as responses
        monkeypatch.setattr(responses, 'RESPONSES_DIR', tmp_path / 'results')
        monkeypatch.setattr(responses, 'RESPONSE_FIGURES_DIR',
                            tmp_path / 'figures')

        data_dir, fig_dirs = responses.output_dirs('baseline')

        assert data_dir == tmp_path / 'results/baseline'
        assert fig_dirs['models'] == tmp_path / 'figures/baseline/models'
        assert data_dir.is_dir()
        assert all(d.is_dir() for d in fig_dirs.values())

    def test_result_paths_sit_in_the_window_directory(self, tmp_path):
        """The frame names are relative, so the run's directory decides where
        they are written and read back."""
        from scripts.response_encoding import RESULT_FPATHS, result_paths
        paths = result_paths(tmp_path / 'stimulus')

        assert set(paths) == set(RESULT_FPATHS)
        assert paths['magnitudes'] == (tmp_path / 'stimulus'
                                       / 'response_magnitudes.parquet')

    @pytest.mark.parametrize('window', list(RESPONSES))
    def test_run_config_round_trips(self, tmp_path, window):
        """The entry the run used is written beside its tables; the tuple
        window comes back as a list, and every other value unchanged."""
        import json
        from scripts.response_encoding import write_run_config
        entry = RESPONSES[window]

        path = write_run_config(entry, tmp_path)
        read = json.loads(path.read_text())

        assert read['window'] == list(entry['window'])
        assert {k: v for k, v in read.items() if k != 'window'} == {
            k: v for k, v in entry.items() if k != 'window'}


class TestParseArgs:
    """The CLI: one ``config.RESPONSES`` window per invocation, named."""

    @pytest.mark.parametrize('window', list(RESPONSES))
    def test_each_window_is_accepted(self, window):
        from scripts.response_encoding import parse_args
        args = parse_args([window])

        assert args.window == window

    def test_unknown_window_is_rejected(self):
        from scripts.response_encoding import parse_args
        with pytest.raises(SystemExit):
            parse_args(['no_such_window'])

    def test_window_is_mandatory(self):
        """No window means no analysis unit, so the run cannot be inferred."""
        from scripts.response_encoding import parse_args
        with pytest.raises(SystemExit):
            parse_args([])

    @pytest.mark.parametrize('flags, process, plot', [
        ([], True, True),
        (['--process'], True, False),
        (['--plot'], False, True)])
    def test_flags_name_the_steps_that_run(self, flags, process, plot):
        """``--process`` alone fits, ``--plot`` alone draws, neither does
        both."""
        from scripts.response_encoding import parse_args
        args = parse_args(['feedback', *flags])

        assert (args.process, args.plot) == (process, plot)

    @pytest.mark.parametrize('flags', [['--process', '--plot'],
                                       ['--reprocess']])
    def test_both_flags_or_the_old_flag_are_rejected(self, flags):
        from scripts.response_encoding import parse_args
        with pytest.raises(SystemExit):
            parse_args(['feedback', *flags])

    def test_normalize_eta_is_off_unless_named(self):
        from scripts.response_encoding import parse_args

        assert parse_args(['feedback']).normalize_eta is False
        assert parse_args(['feedback', '--normalize-eta']).normalize_eta is True


class TestReadResultFrames:
    """The ``--plot`` read: written parquet in, narrowed frames out,
    with neither fitting pass touched."""

    _ROWS = [('eid-0', 'subj-0', 'VTA-r', 'r', 'VTA-DA'),
             ('eid-1', 'subj-1', 'DR-l', 'l', 'DR-5HT')]

    def _group(self, tmp_path):
        """Real group over two recordings, filtered to the first session."""
        from tests.test_data import _bare_group
        group = _bare_group(self._ROWS, tmp_path)
        group.filter_sessions(session_types=False, exclude_subjects=False,
                              exclude_eids=('eid-1',), qc_blockers=False,
                              targetnms=False, photometry_qc=False,
                              min_performance=False, required_contrasts=False)
        return group

    @staticmethod
    def _write(tmp_path):
        """One eid-keyed frame, as the branch reads it."""
        path = tmp_path / 'ols.parquet'
        pd.DataFrame({'eid': ['eid-0', 'eid-1'],
                      'brain_region': ['VTA-r', 'DR-l'],
                      'value': [1.0, 2.0]}).to_parquet(path, index=False)
        return {'ols': path}

    def test_narrows_keyed_frames(self, tmp_path):
        """A file covering a session the group's filters dropped is narrowed on
        load."""
        from scripts.response_encoding import read_result_frames
        frames = read_result_frames(self._group(tmp_path),
                                    self._write(tmp_path))

        assert list(frames['ols']['eid']) == ['eid-0']

    def test_trace_cells_are_read_and_narrowed(self, tmp_path):
        """The trace-cell table is one of the frames ``--process`` writes,
        and its rows, keyed by recording, are narrowed like the others."""
        from scripts.response_encoding import (RESULT_FPATHS,
                                               read_result_frames,
                                               result_paths)
        paths = result_paths(tmp_path)
        pd.DataFrame({'eid': ['eid-0', 'eid-1'],
                      'brain_region': ['VTA-r', 'DR-l'],
                      'value': [1.0, 2.0], 'n_trials': [3, 4]}).to_parquet(
            paths['trace_cells'], index=False)

        frames = read_result_frames(self._group(tmp_path),
                                    {'trace_cells': paths['trace_cells']})

        assert 'trace_cells' in RESULT_FPATHS
        assert list(frames['trace_cells']['eid']) == ['eid-0']

    def test_neither_pass_runs(self, tmp_path):
        """Both passes go through ``process``; reading the cached files runs
        neither."""
        from iblnm.data import PhotometrySessionGroup
        from scripts.response_encoding import read_result_frames
        group = self._group(tmp_path)
        paths = self._write(tmp_path)

        with patch.object(PhotometrySessionGroup, 'process') as process:
            read_result_frames(group, paths)

        process.assert_not_called()


class TestTwoPassRun:
    """Both passes over a two-session store, and the files they write.

    The passes run for real — `group.process` over a written store, the
    script's own link functions — because what the wiring has to get right is
    the shape of what comes back: three frames per session, collected into the
    output files at their own grains.
    """

    @staticmethod
    def _run(tmp_path, window='stimulus'):
        from tests.test_data import _persession_group
        from scripts.response_encoding import fit_session, prepare_donor
        group = _persession_group(
            tmp_path, [('eid-0', 'subj-0', 'VTA-r', 'r', 'VTA-DA'),
                       ('eid-1', 'subj-1', 'DR-l', 'l', 'DR-5HT')],
            unusable_trials=True)

        donors = group.collect_donor_frames(group.process(prepare_donor))
        returns = [frames for frames in
                   group.process(fit_session, entry=RESPONSES[window],
                                 dropped_terms=RESPONSE_DROPPED_TERMS[window],
                                 donors=donors)
                   if frames is not None]
        magnitudes = pd.concat([frames[0] for frames in returns],
                               ignore_index=True)
        ols = group.collect_fits([frames[1] for frames in returns])
        unfiltered = pd.concat([frames[2] for frames in returns],
                               ignore_index=True)
        return donors, magnitudes, ols, unfiltered

    def test_donor_pool_holds_every_session(self, tmp_path):
        """Pass 1 emits no trial-level output and admits every session,
        including ones that produce no scorable fit."""
        donors = self._run(tmp_path)[0]
        assert list(donors) == ['eid-0', 'eid-1']

    @pytest.mark.parametrize('window, labels', [
        ('baseline', {'log_iti'}),
        ('stimulus', {'log_iti', 'contrast', 'side', 'contrast:side'})])
    def test_each_window_scores_its_own_labels(self, tmp_path, window,
                                               labels):
        """The window's label table decides what is scored: the baseline
        tests the inter-trial interval alone, the stimulus window adds the
        stimulus terms."""
        _, _, ols, _ = self._run(tmp_path, window)

        assert set(ols['predictor']) == labels

    def test_mean_speed_is_held_but_never_scored(self, tmp_path):
        """The stored magnitudes carry the movement control every model held,
        on every row, and no fit is scored for it."""
        _, magnitudes, ols, _ = self._run(tmp_path)

        assert 'mean_speed' not in set(ols['predictor'])
        assert magnitudes['mean_speed'].notna().all()

    def test_written_magnitudes_are_the_fitted_trials(self, tmp_path):
        """The stored table carries the rows the models were fitted on: every
        fiber x event of a session covers the same trials, and that trial count
        is the ``n_trials`` its fits report."""
        _, magnitudes, ols, _ = self._run(tmp_path)

        for eid, rows in magnitudes.groupby('eid'):
            per_cell = rows.groupby(['brain_region', 'event'])['trial'].apply(
                frozenset)
            assert len(set(per_cell)) == 1
            assert set(ols.loc[ols['eid'] == eid, 'n_trials']) == {
                len(per_cell.iloc[0])}

    def test_written_files_carry_the_schema_column_sets(self, tmp_path):
        """Round-tripped through parquet, each file holds its schema's columns
        at its own grain."""
        from iblnm.config import (OLS_PERSESSION_COLUMNS,
                                  RESPONSE_MAGNITUDE_COLUMNS)
        _, magnitudes, ols, _ = self._run(tmp_path)

        paths = {}
        for name, frame in (('magnitudes', magnitudes[
                                RESPONSE_MAGNITUDE_COLUMNS]),
                            ('ols', ols)):
            paths[name] = tmp_path / f'{name}.parquet'
            frame.to_parquet(paths[name], index=False)
        read = {name: pd.read_parquet(path) for name, path in paths.items()}

        assert list(read['magnitudes'].columns) == RESPONSE_MAGNITUDE_COLUMNS
        assert list(read['ols'].columns) == OLS_PERSESSION_COLUMNS
        # Recording x event x trial, and recording x event x predictor.
        assert not read['magnitudes'].duplicated(
            subset=['eid', 'brain_region', 'event', 'trial']).any()
        assert not read['ols'].duplicated(
            subset=['eid', 'brain_region', 'event', 'predictor']).any()

    def test_ols_carries_the_whole_null_vector(self, tmp_path):
        """`null` survives the parquet round trip as an array of its own,
        which is what makes the per-target pooling recomputable without
        refitting — parquet stores it as a list column. One entry per donor:
        the other session is this one's only admitted donor."""
        _, _, ols, _ = self._run(tmp_path)
        path = tmp_path / 'ols_models.parquet'
        ols.to_parquet(path, index=False)
        read = pd.read_parquet(path)

        row = read.iloc[0]
        assert isinstance(row['null'], np.ndarray)
        assert row['n_donors'] == 1
        assert len(row['null']) == row['n_donors']


class TestProcessPlotWiring:
    """Source-level wiring of ``__main__``'s ``--process`` and ``--plot``
    blocks."""

    def test_process_block_computes_and_writes_every_table(self):
        process, _ = _process_and_plot_blocks()
        for call in ('group.process(prepare_donor)',
                     'group.process(fit_session,', 'collect_donor_frames(',
                     'collect_fits(', 'trace_cells(', 'response_anovaRM_fit(',
                     'target_pvalue_table(', 'write_run_config('):
            assert call in process
        for table in ('magnitudes', 'ols', 'diagnostics', 'cells'):
            assert f'{table}.to_parquet(' in process
        for table in ('anova_df', 'target_pvalues'):
            assert f'{table}.to_csv(' in process

    def test_process_block_draws_nothing(self):
        process, _ = _process_and_plot_blocks()
        assert 'plot_' not in process
        assert 'savefig' not in process

    def test_plot_block_reads_the_saved_tables_and_draws(self):
        _, plot = _process_and_plot_blocks()
        assert 'read_result_frames(' in plot
        assert '--process' in plot
        assert 'raise SystemExit(1)' in plot
        for drawer in ('plot_response_figures(', 'plot_trace_figures(',
                       'plot_masking_figures(', 'plot_model_figures('):
            assert drawer in plot

    def test_plot_block_computes_nothing(self):
        _, plot = _process_and_plot_blocks()
        for call in ('group.process(', 'target_pvalue_table(',
                     'response_anovaRM_fit(', '.to_parquet(', '.to_csv(',
                     'load_h5'):
            assert call not in plot

    def test_neither_pass_is_parallelized(self):
        """Both passes stay sequential: `_process_parallel` pickles kwargs once
        per session, so a parallel pass would serialize the donor pool once for
        every session in it. No CLI flag offers otherwise."""
        src, _ = _responses_source()
        assert 'workers=' not in src.replace('`workers=1`', '')
        assert '--workers' not in src

    def test_fits_and_figures_take_the_windows_table(self):
        """The window picks its label table, which the fitting pass and the
        figures both take."""
        _, main_block = _responses_source()
        process, plot = _process_and_plot_blocks()
        assert ("dropped_terms = RESPONSE_DROPPED_TERMS[args.window]"
                in main_block)
        assert 'dropped_terms=dropped_terms' in process
        assert ("plot_model_figures(frames['ols'], target_pvalues, "
                "fig_dirs['models'],") in plot

    def test_target_table_tagged_with_the_window(self):
        process, _ = _process_and_plot_blocks()
        assert ('target_pvalue_table(ols.assign(window=args.window))'
                in process)

    def test_empty_magnitudes_exits_nonzero(self):
        """The guard the collection pass inherited: nothing extracted means the
        store is not there to read."""
        process, _ = _process_and_plot_blocks()
        assert 'No response magnitudes' in process
        assert 'raise SystemExit(1)' in process


def _responses_source():
    """Return (full source, __main__ block) of scripts/response_encoding.py."""
    from pathlib import Path
    import scripts.response_encoding
    src = Path(scripts.response_encoding.__file__).read_text()
    main_block = src.split("if __name__ == '__main__':", 1)[1]
    return src, main_block


def _process_and_plot_blocks():
    """Split __main__ into the (``--process`` block, ``--plot`` block) text."""
    _, main_block = _responses_source()
    process_onward = main_block.split('\n    if args.process:', 1)[1]
    process, plot = process_onward.split('\n    if args.plot:', 1)
    return process, plot
