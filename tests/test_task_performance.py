"""Tests for scripts/task_performance.py: CLI, --process writes, --plot reads."""
import json
from unittest.mock import MagicMock

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from iblnm.data import PhotometrySessionGroup
from scripts import task_performance
from scripts.task_performance import (
    RESULT_FPATHS, parse_args, plot, process, read_result_frames,
    result_paths,
)

TARGETS = ['VTA-DA', 'LC-NE']


# =========================================================================
# Fixtures
# =========================================================================

@pytest.fixture
def group():
    """Four sessions, two per target-NM, one mouse each."""
    rows = [{
        'eid': f'eid-{i}',
        'subject': f'subj-{i}',
        'brain_region': [TARGETS[i // 2].split('-')[0]],
        'hemisphere': ['l'],
        'target_NM': [TARGETS[i // 2]],
        'NM': TARGETS[i // 2].split('-')[1],
        'session_type': 'biased',
        'start_time': '2024-01-01T10:00:00',
        'day_n': i,
        'number': 1,
        'task_protocol': 'biased_protocol',
    } for i in range(4)]
    group = PhotometrySessionGroup(pd.DataFrame(rows), one=MagicMock())
    group.filter_sessions(
        session_types=False, qc_blockers=set(), targetnms=False,
        min_performance=False, required_contrasts=False, photometry_qc=False,
    )
    return group


PSYCHOMETRIC = pd.DataFrame({
    'eid': [f'eid-{i}' for i in range(4)],
    'subject': [f'subj-{i}' for i in range(4)],
    **{column: np.linspace(0.1, 0.4, 4) for column in (
        'alpha', 'beta', 'gamma_left', 'gamma_right', 'b', 'mu', 'threshold',
        'lapse_left', 'lapse_right', 'log_likelihood_ratio')},
    'n_trials': [400, 420, 380, 410],
})
CHRONOMETRIC = pd.DataFrame({
    'eid': [f'eid-{i}' for i in range(4)],
    'subject': [f'subj-{i}' for i in range(4)],
    'speed': [-0.5, -0.4, -0.3, -0.2],
    'rt_bias': [0.01, 0.02, 0.03, 0.04],
    'zero_contrast_effect': [0.1, 0.2, 0.3, 0.4],
})
CHRONOMETRIC_CURVES = pd.DataFrame({
    'eid': ['eid-0', 'eid-0', 'eid-1'],
    'subject': ['subj-0', 'subj-0', 'subj-1'],
    'signed_contrast': [-100.0, 0.0, 100.0],
    'median_response_time': [0.3, 0.5, 0.31],
    'n_trials': [40, 80, 41],
})


@pytest.fixture
def fitted(group, monkeypatch):
    """The group with every analysis step replaced by one setting known tables.

    Returns the arguments each step was called with, by step name.
    """
    calls = {}

    def fit_psychometrics(criteria, lapse_prior):
        calls['fit_psychometrics'] = (criteria, lapse_prior)
        group.psychometric = PSYCHOMETRIC

    def compute_chronometrics(criteria):
        calls['compute_chronometrics'] = criteria
        group.chronometric = CHRONOMETRIC
        group.chronometric_curves = CHRONOMETRIC_CURVES

    def compare_cohorts(features, n_sim, rng):
        calls['compare_cohorts'] = features
        group.cohort_tests = pd.DataFrame({
            'feature': features, 'lr': 1.0, 'p_chi2': 0.5,
            'p_bootstrap': 0.5, 'n_sessions': 4, 'n_mice': 4})
        group.cohort_means = pd.DataFrame({
            'feature': 'b', 'target_NM': TARGETS, 'mean': [0.1, 0.2],
            'ci_low': [0.0, 0.1], 'ci_high': [0.2, 0.3]})
        group.cohort_pairs = pd.DataFrame(columns=[
            'feature', 'cohort_a', 'cohort_b', 'difference', 'p_value',
            'q_value'])

    def decode_target(features, columns, penalty, C, permute,
                      n_permutations, seed):
        calls['decode_target'] = (features, columns, penalty, C)
        labels = pd.Series(TARGETS * 2)
        group.decoder = MagicMock(
            balanced_accuracy=0.75, p_value=0.04, best_C_=0.1,
            labels=labels, groups=pd.Series(['m0', 'm1', 'm2', 'm3']),
            null=np.array([0.4, 0.5, 0.6]), n_permutations=3,
            confusion=pd.DataFrame([[2, 0], [1, 1]], index=TARGETS,
                                   columns=TARGETS))

    for name, method in [('fit_psychometrics', fit_psychometrics),
                         ('compute_chronometrics', compute_chronometrics),
                         ('compare_cohorts', compare_cohorts),
                         ('decode_target', decode_target)]:
        monkeypatch.setattr(group, name, method)
    return calls


# =========================================================================
# process
# =========================================================================

class TestProcess:

    def test_writes_every_result_table_with_the_spec_columns(
            self, group, fitted, tmp_path):
        process(group, tmp_path)

        frames = {name: (pd.read_parquet(path) if path.suffix == '.parquet'
                         else pd.read_csv(path))
                  for name, path in result_paths(tmp_path).items()}
        assert set(frames) == set(RESULT_FPATHS)
        assert list(frames['psychometric'].columns) == list(PSYCHOMETRIC)
        assert list(frames['chronometric'].columns) == list(CHRONOMETRIC)
        assert list(frames['cohort_tests'].columns) == [
            'feature', 'lr', 'p_chi2', 'p_bootstrap', 'n_sessions', 'n_mice']
        assert frames['decoding'].to_dict('records') == [{
            'balanced_accuracy': 0.75, 'chance': 0.5, 'p_value': 0.04,
            'n_sessions': 4, 'n_mice': 4, 'n_permutations': 3, 'C': 0.1}]
        assert frames['decoding_null']['balanced_accuracy'].tolist() == [
            0.4, 0.5, 0.6]

    def test_confusion_keeps_true_cohorts_as_rows(self, group, fitted,
                                                  tmp_path):
        process(group, tmp_path)

        confusion = pd.read_csv(tmp_path / RESULT_FPATHS['decoding_confusion'],
                                index_col=0)
        assert confusion.loc['LC-NE', 'VTA-DA'] == 1
        assert confusion.loc['VTA-DA', 'LC-NE'] == 0

    def test_decodes_the_main_features_of_both_tables(self, group, fitted,
                                                      tmp_path):
        process(group, tmp_path)

        features, columns, penalty, C = fitted['decode_target']
        assert columns == task_performance.FEATURES
        assert set(columns) <= set(features.columns)
        assert len(features) == 4
        assert penalty == 'l2'
        assert C == 1.0

    def test_config_holds_the_criteria_and_counts(self, group, fitted,
                                                  tmp_path):
        process(group, tmp_path)

        config = json.loads((tmp_path / 'config.json').read_text())
        assert config['trial_criteria'] == {'choice': ['!=', 0]}
        assert config['n_sessions'] == 4
        assert config['n_mice'] == 4
        assert config['features'] == task_performance.FEATURES


# =========================================================================
# read_result_frames
# =========================================================================

class TestReadResultFrames:

    def test_narrows_session_tables_and_keeps_decoding_tables_whole(
            self, group, fitted, tmp_path):
        process(group, tmp_path)
        paths = result_paths(tmp_path)
        outside = PSYCHOMETRIC.assign(eid='eid-outside')
        pd.concat([PSYCHOMETRIC, outside]).to_parquet(paths['psychometric'],
                                                      index=False)

        frames = read_result_frames(group, paths)

        assert frames['psychometric']['eid'].tolist() == PSYCHOMETRIC['eid'].tolist()
        assert len(frames['decoding_null']) == 3
        assert frames['decoding_confusion'].loc['LC-NE', 'VTA-DA'] == 1


class TestPlot:

    def test_stores_the_saved_tables_on_the_group(self, group, fitted,
                                                  tmp_path):
        process(group, tmp_path)
        for name in RESULT_FPATHS:
            setattr(group, name, None)

        plot(group, tmp_path, tmp_path)

        assert group.chronometric['speed'].tolist() == CHRONOMETRIC['speed'].tolist()
        assert group.decoding['balanced_accuracy'].item() == 0.75

    def test_saves_a_curve_figure_per_cohort_and_an_overlay(self, group,
                                                            fitted, tmp_path):
        process(group, tmp_path)
        figures_dir = tmp_path / 'figures'
        figures_dir.mkdir()

        plot(group, tmp_path, figures_dir)

        # Every session has a psychometric fit; only the two VTA-DA sessions
        # have chronometric curves.
        assert {path.name for path in figures_dir.glob('*.svg')
                if path.name.startswith(('psychometric', 'chronometric'))} == {
            'psychometric_VTA-DA.svg', 'psychometric_LC-NE.svg',
            'psychometric_cohorts.svg', 'chronometric_VTA-DA.svg',
            'chronometric_cohorts.svg'}

    def test_saves_a_panel_per_feature_and_the_two_decoding_panels(
            self, group, fitted, tmp_path):
        process(group, tmp_path)
        figures_dir = tmp_path / 'figures'
        figures_dir.mkdir()

        plot(group, tmp_path, figures_dir)

        names = {path.name for path in figures_dir.glob('*.svg')}
        assert {f'feature_{feature}.svg' for feature in
                task_performance.FEATURES
                + task_performance.SUPPLEMENT_FEATURES} <= names
        assert 'feature_fraction_correct.svg' not in names
        assert {'decoding_null.svg', 'decoding_confusion.svg'} <= names

    def test_feature_panels_draw_sessions_under_their_labels(
            self, group, fitted, tmp_path, monkeypatch):
        process(group, tmp_path)
        drawn = {}

        def record(sessions, means, feature, ylabel, p_value):
            drawn[feature] = (ylabel, sessions[feature].notna().sum(), p_value)
            return plt.figure()

        monkeypatch.setattr(task_performance, 'plot_feature_comparison', record)
        plot(group, tmp_path, tmp_path)

        assert {feature: label for feature, (label, _, _) in drawn.items()} == \
            task_performance.FEATURE_LABELS
        # The fitted fixture's cohort_tests give every feature p_bootstrap 0.5.
        assert {p for _, _, p in drawn.values()} == {0.5}
        # speed comes from the chronometric table, b from the psychometric:
        # both reach the panel as one row per (session, cohort).
        assert drawn['speed'][1] == CHRONOMETRIC['speed'].notna().sum()
        assert drawn['b'][1] == PSYCHOMETRIC['b'].notna().sum()


# =========================================================================
# parse_args
# =========================================================================

class TestParseArgs:

    @pytest.mark.parametrize('flags, process_, plot_', [
        ([], True, True),
        (['--process'], True, False),
        (['--plot'], False, True)])
    def test_flags_name_the_steps_that_run(self, flags, process_, plot_):
        args = parse_args(flags)

        assert (args.process, args.plot) == (process_, plot_)

    def test_process_and_plot_together_are_rejected(self):
        with pytest.raises(SystemExit):
            parse_args(['--process', '--plot'])
