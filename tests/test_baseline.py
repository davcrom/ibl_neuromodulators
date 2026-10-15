"""Tests for scripts/baseline.py, the causal-model fitting pass."""
import numpy as np
import pandas as pd
import pytest

from iblnm.config import CAUSAL_OUTCOMES
from tests.test_data import (_add_second_recording,
                             _make_session_for_persession)


def _causal_session(eid='focal-eid', subject='mouse1', seed=0,
                    n_trials=200):
    """A two-recording session the causal pass can measure and fit.

    The response-model fixture's photometry is flat before stimulus onset, so
    every trial would share one baseline; here each trace is noise, giving
    both activity predictors variance. The block alternates through the three
    priors and a quiescence period is drawn per trial, so every control the
    causal formulas name is present. Reaction times span 0.1-0.5 s, so the
    joint model's 0.2 s floor drops a quarter of the trials.
    """
    ps = _add_second_recording(_make_session_for_persession(
        n_trials=n_trials, seed=seed, eid=eid, subject=subject))
    rng = np.random.default_rng(seed)
    for region, responses in ps.photometry_responses.items():
        ps.photometry_responses[region] = responses.copy(
            data=rng.normal(0, 1, responses.shape))
    ps.trials['probabilityLeft'] = np.resize([0.2, 0.5, 0.8], n_trials)
    ps.trials['quiescencePeriod'] = rng.uniform(0.4, 0.7, n_trials)
    return ps


class TestPrepareDonor:

    def test_one_frame_per_recording_and_model_carrying_the_activity(self):
        from scripts.baseline import ACTIVITY_COLUMNS, prepare_donor

        donors = prepare_donor(_causal_session())

        assert set(donors) == {'baseline', 'joint'}
        for frames in donors.values():
            assert [donor.region for donor in frames] == ['VTA-r', 'DR-l']
            assert [donor.target_NM for donor in frames] == [('VTA-DA',),
                                                             ('DR-5HT',)]
            for donor in frames:
                assert donor.frame[ACTIVITY_COLUMNS].notna().all().all()
                assert 'wheel_speed' not in donor.frame.columns

    def test_joint_frames_hold_only_trials_past_the_slope_window(self):
        from iblnm.config import CAUSAL_STIMULUS_WINDOW
        from scripts.baseline import prepare_donor

        donors = prepare_donor(_causal_session())

        for baseline, joint in zip(donors['baseline'], donors['joint']):
            assert (joint.frame['reaction_time']
                    > CAUSAL_STIMULUS_WINDOW[1]).all()
            assert len(joint.frame) < len(baseline.frame)


def _donor_pool(*sessions):
    """Each model's donor pool, built by the script's own first pass and
    keyed per recording, as `collect_donor_frames` keys it."""
    from scripts.baseline import CAUSAL_TRIAL_CRITERIA, prepare_donor
    prepared = [prepare_donor(ps) for ps in sessions]
    return {model: {(donor.eid, donor.region): donor
                    for frames in prepared for donor in frames[model]}
            for model in CAUSAL_TRIAL_CRITERIA}


class TestFitSession:
    """One focal session with two recordings, against a donor mouse
    recording the same two targets. The donor runs longer, so each of its
    frames covers the focal fit's trials under either model."""

    @pytest.fixture(scope='class')
    def fits(self):
        from scripts.baseline import fit_session
        donors = _donor_pool(_causal_session('donor-eid', 'mouse2', seed=1,
                                             n_trials=300))
        return {outcome: fit_session(_causal_session(), outcome, donors)
                for outcome in ('accuracy', 'choice', 'log_reaction_time')}

    @pytest.mark.parametrize('outcome, contrast', [
        ('accuracy', 'C(contrast)'), ('choice', 'C(relative_contrast)')])
    def test_rows_for_both_models_and_their_labels(self, fits, outcome,
                                                   contrast):
        rows = fits[outcome]
        for region in ('VTA-r', 'DR-l'):
            labels = rows[rows['brain_region'] == region].groupby('model')[
                'predictor'].agg(set).to_dict()
            assert labels == {'baseline': {'baseline', f'baseline:{contrast}'},
                              'joint': {'baseline', 'stimulus_slope'}}
        assert set(rows['outcome']) == {outcome}

    def test_joint_model_fits_fewer_trials(self, fits):
        rows = fits['log_reaction_time']
        n_trials = rows.groupby(['brain_region', 'model'])['n_trials'].first()
        for region in ('VTA-r', 'DR-l'):
            assert n_trials[region, 'joint'] < n_trials[region, 'baseline']

    def test_every_label_is_scored_against_the_same_target_donor(self, fits):
        """The donor mouse records both targets; each fiber draws on the
        donor fiber recording its own target alone."""
        rows = fits['accuracy']
        assert (rows['n_donors'] == 1).all()
        assert rows['null'].map(len).eq(1).all()

    def test_joint_fit_holds_no_trial_inside_the_slope_window(self):
        """Every trial the joint fit sees has its first movement after the
        slope window ends: count the session's trials past 0.2 s by hand."""
        from scripts.baseline import fit_session
        ps = _causal_session()
        expected = (ps.trials['firstMovement_times']
                    - ps.trials['stimOnTrigger_times'] > 0.2).sum()

        rows = fit_session(ps, 'accuracy', {})

        joint = rows[rows['model'] == 'joint']
        assert (joint['n_trials'] == expected).all()

    def test_fits_only_the_models_and_labels_a_passed_table_names(self):
        from scripts.baseline import fit_session
        donors = _donor_pool(_causal_session('donor-eid', 'mouse2', seed=1,
                                             n_trials=300))
        dropped_terms = {'baseline': {'baseline': (
            '{response} ~ C(contrast) + side + C(block_side) + quiescence'
            ' + baseline', ['baseline'])}}

        rows = fit_session(_causal_session(), 'choice', donors,
                           dropped_terms=dropped_terms)

        assert set(rows['model']) == {'baseline'}
        assert set(rows['predictor']) == {'baseline'}
        assert set(rows['brain_region']) == {'VTA-r', 'DR-l'}
        assert (rows['n_donors'] == 1).all()


def _causal_fits(seed=0):
    """A per-recording causal table: two targets, two outcomes, the four
    labels, three mice of two recordings each, nulls drawn at random."""
    rng = np.random.default_rng(seed)
    labels = [('baseline', 'baseline'), ('baseline', 'baseline:C(contrast)'),
              ('joint', 'baseline'), ('joint', 'stimulus_slope')]
    return pd.DataFrame([
        {'eid': f'{target}-e{i}', 'subject': f'{target}-m{i % 3}',
         'target_NM': target, 'brain_region': target.split('-')[0],
         'outcome': outcome, 'model': model, 'predictor': predictor,
         'delta_r2': rng.uniform(0, 0.02),
         'delta_r2_above_null': rng.uniform(-0.005, 0.015),
         'likelihood_ratio': rng.chisquare(1),
         'null': rng.chisquare(1, size=10), 'n_donors': 10}
        for target in ('VTA-DA', 'DR-5HT') for i in range(6)
        for outcome in ('accuracy', 'log_reaction_time')
        for model, predictor in labels])


class TestTargetTable:

    def test_one_row_per_cell_corrected_within_target_and_outcome(self):
        from iblnm.analysis import add_fdr_qvalues
        from scripts.baseline import target_table

        table = target_table(_causal_fits())

        cells = ['target_NM', 'outcome', 'model', 'predictor']
        assert len(table) == 2 * 2 * 4
        assert not table.duplicated(cells).any()
        families = table.groupby(['target_NM', 'outcome'])
        assert (families.size() == 4).all()
        for _, family in families:
            alone = add_fdr_qvalues(family.drop(columns='q_value'))
            assert family['q_value'].to_numpy() == pytest.approx(
                alone['q_value'].to_numpy())


class TestBaselineTrials:

    def test_one_table_with_each_recordings_baseline_thirds(self):
        """Every recording's trials in one table, keyed by target and mouse,
        each trial's tercile the third of its own recording's baseline it
        falls in."""
        from scripts.baseline import baseline_trials

        ps = _causal_session()
        trials = baseline_trials(ps, 'log_reaction_time')

        assert list(trials['target_NM'].unique()) == ['VTA-DA', 'DR-5HT']
        assert set(trials['subject']) == {ps.subject}
        for _, recording in trials.groupby('brain_region'):
            low, high = recording['baseline'].quantile([1 / 3, 2 / 3])
            by_tercile = recording.groupby('tercile', observed=True)['baseline']
            assert by_tercile.max()['low'] <= low
            assert by_tercile.min()['high'] >= high
            assert set(recording['side']) == {'contra', 'ipsi'}


class TestPlotTercileFigures:

    def test_one_figure_per_target_and_mode_of_pooled_tercile_means(
            self, tmp_path):
        """One contrast-curve figure per target and aggregation mode, the
        drawer handed the target's mean outcome per side, contrast and
        baseline tercile, every target on one y-range."""
        from unittest.mock import patch
        import matplotlib.pyplot as plt
        from scripts import baseline
        trials = pd.concat([
            baseline.baseline_trials(
                _causal_session(eid=f'e{i}', subject=f'm{i}', seed=i),
                'log_reaction_time')
            for i in range(2)], ignore_index=True)
        drawn = []

        def keep(agg_df, target_nm, *args, **kwargs):
            drawn.append((target_nm, agg_df, kwargs['ylim']))
            return plt.figure()

        with patch.object(baseline, 'plot_relative_contrast', keep):
            baseline.plot_tercile_figures(trials, 'log_reaction_time',
                                          tmp_path, modes=('pool',))

        assert {t for t, *_ in drawn} == {'VTA-DA', 'DR-5HT'}
        assert drawn[0][2] == drawn[1][2]
        keys = ['side', 'contrast', 'tercile']
        for target_nm, agg_df, _ in drawn:
            cell = trials[trials['target_NM'] == target_nm]
            expected = cell.groupby(keys, observed=True)['outcome'].mean()
            pd.testing.assert_series_equal(
                agg_df.set_index(keys)['mean'].sort_index(),
                expected.sort_index(), check_names=False)
        assert {p.name for p in tmp_path.glob('*.svg')} == {
            'VTA-DA_tercile_pool.svg', 'DR-5HT_tercile_pool.svg'}


class TestPlotTargetFigures:

    def test_one_figure_per_target_and_model_with_its_own_terms(self,
                                                                tmp_path):
        """One figure per target and model of the outcome, handed that
        model's raw terms and only that model's fits and table rows."""
        import matplotlib.pyplot as plt
        from unittest.mock import MagicMock, patch
        from scripts import baseline
        fits = _causal_fits()
        drawer = MagicMock(side_effect=lambda *a, **k: plt.figure())

        with patch.object(baseline, 'plot_unique_contribution', drawer):
            baseline.plot_target_figures(fits, baseline.target_table(fits),
                                         'accuracy', tmp_path)

        expected = {'baseline': ['baseline', 'baseline:C(contrast)'],
                    'joint': ['baseline', 'stimulus_slope']}
        calls = {(call.kwargs['target_nm'], call.args[0]['model'].unique()[0]):
                 call for call in drawer.call_args_list}
        assert set(calls) == {(t, m) for t in ('VTA-DA', 'DR-5HT')
                              for m in expected}
        for (target_nm, model), call in calls.items():
            assert call.kwargs['terms'] == expected[model]
            assert set(call.args[0]['model']) == {model}
            assert set(call.kwargs['target_pvalues']['model']) == {model}
        assert {p.name for p in tmp_path.glob('*.svg')} == {
            f'{t}_{m}.svg' for t in ('VTA-DA', 'DR-5HT')
            for m in expected}


class TestTargetPath:

    def test_each_outcome_has_its_own_target_table(self):
        from scripts.baseline import BASELINE_RESULTS_DIR, target_path
        paths = [target_path(outcome) for outcome in CAUSAL_OUTCOMES]
        assert len(set(paths)) == len(CAUSAL_OUTCOMES)
        assert target_path('choice') == (
            BASELINE_RESULTS_DIR / 'causal_target_choice.csv')


class TestParseArgs:

    @pytest.mark.parametrize('outcome', list(CAUSAL_OUTCOMES))
    def test_each_outcome_is_accepted(self, outcome):
        from scripts.baseline import parse_args
        assert parse_args([outcome]).outcome == outcome

    def test_outcome_is_required(self):
        from scripts.baseline import parse_args
        with pytest.raises(SystemExit):
            parse_args([])

    def test_model_is_rejected(self):
        from scripts.baseline import parse_args
        with pytest.raises(SystemExit):
            parse_args(['--model', 'performance'])

    def test_reprocess_is_off_unless_named(self):
        from scripts.baseline import parse_args
        assert not parse_args(['choice']).reprocess
        assert parse_args(['choice', '--reprocess']).reprocess
