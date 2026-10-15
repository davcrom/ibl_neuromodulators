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


def test_response_fit_returns_the_three_labels_per_recording():
    ps = _add_second_recording(_make_session_for_persession())
    rng = np.random.default_rng(1)
    n_trials = len(ps.trials)
    ps.trials['probabilityLeft'] = rng.choice([0.2, 0.5, 0.8], n_trials)
    ps.trials['quiescencePeriod'] = rng.uniform(0.4, 0.7, n_trials)
    ps = _measured_session(ps)
    criteria = {**cosyne.RESPONSE_TRIAL_CRITERIA,
                'complete': [*cosyne.RESPONSE_TRIAL_CRITERIA['complete'],
                             'wheel_speed']}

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


def test_parse_args_reads_analysis_and_reprocess():
    args = cosyne.parse_args(['response', '--reprocess'])
    assert (args.analysis, args.reprocess) == ('response', True)
