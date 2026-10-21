"""Tests for scripts/cosyne2027.py: the abstract's behavior models."""
import numpy as np
import pandas as pd
import pytest

import scripts.cosyne2027 as cosyne
from iblnm.config import STIM_ONSET_EVENT, formula_terms
from tests.test_data import (_add_second_recording, _measured_session,
                             _make_session_for_persession, _session_fit)


def test_response_table_scores_the_three_behavioral_labels():
    assert cosyne.RESPONSE_DROPPED_TERMS == {
        label: (cosyne.RESPONSE_FORMULA, [label])
        for label in ('reward', 'choice_side', 'log_response_time')}
    assert 'log_reaction_time' not in formula_terms(cosyne.RESPONSE_FORMULA)


@pytest.mark.parametrize('formula', ['RESPONSE_FORMULA', 'BASELINE_FORMULA'])
def test_both_models_let_the_side_effect_scale_with_contrast(formula):
    assert 'C(contrast):side' in formula_terms(getattr(cosyne, formula))


def test_response_fit_returns_the_three_labels_per_recording():
    ps = _add_second_recording(_make_session_for_persession())
    rng = np.random.default_rng(1)
    n_trials = len(ps.trials)
    ps.trials['probabilityLeft'] = rng.choice([0.2, 0.5, 0.8], n_trials)
    ps.trials['quiescencePeriod'] = rng.uniform(0.4, 0.7, n_trials)
    ps = _measured_session(ps)
    criteria = {**cosyne.RESPONSE_TRIAL_CRITERIA,
                'complete': [*cosyne.RESPONSE_TRIAL_CRITERIA['complete'],
                             'mean_speed']}

    fits = ps.fit_responses(cosyne.RESPONSE_DROPPED_TERMS, {},
                            events=[STIM_ONSET_EVENT], **criteria)

    assert {(region, frozenset(rows['predictor']))
            for region, rows in fits.groupby('brain_region')} == {
        (region, frozenset(cosyne.RESPONSE_DROPPED_TERMS))
        for region in ('VTA-r', 'DR-l')}


def test_response_target_table_main_terms_fdr_within_target():
    from statsmodels.stats.multitest import multipletests
    rng = np.random.default_rng(0)
    fits = pd.concat([
        _session_fit(f'{target_nm}-{subject}', subject,
                     {label: rng.uniform(0, 0.05)
                      for label in cosyne.RESPONSE_DROPPED_TERMS},
                     null=rng.uniform(0, 3, 20), event=STIM_ONSET_EVENT,
                     target_nm=target_nm)
        for target_nm in ('VTA-DA', 'DR-5HT')
        for subject in ('m1', 'm2', 'm3')], ignore_index=True)

    table = cosyne.response_target_table(fits)

    assert len(table) == 6
    assert (table['term_class'] == 'main').all()
    for _, rows in table.groupby('target_NM'):
        assert rows['q_value'].to_numpy() == pytest.approx(
            multipletests(rows['p_value'], method='fdr_bh')[1])


def test_baseline_formula_holds_the_task_and_baseline_only():
    terms = set(formula_terms(cosyne.BASELINE_FORMULA))
    assert {'side', 'C(contrast)', 'C(block_side)', 'quiescence',
            'baseline'} <= terms
    assert not terms & {'stimulus_slope', 'mean_speed', 'relative_contrast',
                        'C(relative_contrast)'}


@pytest.fixture(scope='module')
def baseline_fits():
    """Each outcome's fit of the focal two-recording session against a donor
    mouse recording the same two targets."""
    from scripts.response_behavior import fit_session
    from tests.test_response_behavior import _causal_session, _donor_pool
    pool = _donor_pool(_causal_session('donor-eid', 'mouse2', seed=1,
                                       n_trials=300))
    return {outcome: fit_session(_causal_session(), outcome,
                                 {'baseline': pool['baseline']},
                                 dropped_terms=cosyne.BASELINE_DROPPED_TERMS)
            for outcome in cosyne.BASELINE_OUTCOMES}


@pytest.mark.parametrize('outcome', cosyne.BASELINE_OUTCOMES)
def test_baseline_fit_scores_the_baseline_per_recording(baseline_fits,
                                                        outcome):
    rows = baseline_fits[outcome]
    assert set(rows['predictor']) == {'baseline'}
    assert sorted(rows['brain_region']) == ['DR-l', 'VTA-r']
    assert (rows['n_donors'] == 1).all()


def test_baseline_target_table_fdr_within_target_across_outcomes():
    from statsmodels.stats.multitest import multipletests
    rng = np.random.default_rng(0)
    fits = pd.DataFrame([
        {'eid': f'{target_nm}-e{i}', 'subject': f'{target_nm}-m{i % 3}',
         'target_NM': target_nm, 'brain_region': target_nm.split('-')[0],
         'outcome': outcome, 'model': 'baseline', 'predictor': 'baseline',
         'delta_r2': rng.uniform(0, 0.02),
         'delta_r2_above_null': rng.uniform(-0.005, 0.015),
         'likelihood_ratio': rng.chisquare(1),
         'null': rng.chisquare(1, size=10), 'n_donors': 10}
        for target_nm in ('VTA-DA', 'DR-5HT') for i in range(6)
        for outcome in cosyne.BASELINE_OUTCOMES])

    table = cosyne.baseline_target_table(fits)

    assert len(table) == 6
    assert not table.duplicated(['target_NM', 'outcome']).any()
    assert (table['term_class'] == 'main').all()
    for _, rows in table.groupby('target_NM'):
        assert len(rows) == 3
        assert rows['q_value'].to_numpy() == pytest.approx(
            multipletests(rows['p_value'], method='fdr_bh')[1])


def test_full_model_r2_one_value_per_recording_summarized_per_target():
    # Two targets x two outcomes; each recording repeats its reference R²
    # once per label, which must not weight it more. VTA-DA's choice
    # recordings hold 0.1, 0.2, 0.3, 0.4; every other cell's hold 0.5.
    rows = []
    for target_nm in ('VTA-DA', 'DR-5HT'):
        for outcome in ('choice', 'accuracy'):
            for i in range(4):
                r2 = (0.1 * (i + 1) if (target_nm, outcome) == ('VTA-DA',
                                                                 'choice')
                      else 0.5)
                rows += [{'eid': f'e{i}', 'brain_region': target_nm,
                          'target_NM': target_nm, 'outcome': outcome,
                          'predictor': label, 'r2_reference': r2}
                         for label in ('a', 'b')]

    table = cosyne.full_model_r2(pd.DataFrame(rows),
                                 ['target_NM', 'outcome']).set_index(
        ['target_NM', 'outcome'])

    assert table.loc[('VTA-DA', 'choice'), 'n_recordings'] == 4
    assert table.loc[('VTA-DA', 'choice'), 'median'] == pytest.approx(0.25)
    assert table.loc[('VTA-DA', 'choice'), ['q25', 'q75']].tolist() == \
        pytest.approx([0.175, 0.325])
    # The `all` rows pool both targets' recordings, per outcome.
    assert table.loc[('all', 'choice'), 'n_recordings'] == 8
    assert table.loc[('all', 'choice'), 'median'] == pytest.approx(0.45)
    assert table.loc[('all', 'accuracy'), 'median'] == pytest.approx(0.5)
    assert len(table) == 6


def test_parse_args_reads_analysis_and_reprocess():
    args = cosyne.parse_args(['response', '--reprocess'])
    assert (args.analysis, args.reprocess) == ('response', True)
