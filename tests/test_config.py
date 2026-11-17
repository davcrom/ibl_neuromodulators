"""Tests for config constants and static config structures."""

import numpy as np
import pandas as pd
import pytest

from iblnm import config


def test_pose_qc_scalar_constants():
    assert config.LIKELIHOOD_THRESHOLD == 0.9
    assert config.MOVEMENT_RESPONSE_WINDOW == (0.1, 0.35)
    assert config.CROSSCORR_LAG_WINDOW == 5.0
    assert config.CROSSCORR_FS == config.WHEEL_FS
    assert config.POSE_FS == 30


def test_response_windows_are_distinct_constants():
    """The peri-event cut and the measurement window are separate constants.

    ``RESPONSE_WINDOW`` bounds the stored cut; ``RESPONSE_MAGNITUDE_WINDOW`` is
    the post-event interval a magnitude is averaged over, and must lie inside it.
    """
    assert config.RESPONSE_WINDOW == (-1, 1)
    assert config.RESPONSE_MAGNITUDE_WINDOW == (0.1, 0.35)


def test_responses_table():
    """The three shipped analysis windows, pinned as literal data."""
    assert list(config.RESPONSES) == ['baseline', 'stimulus', 'feedback']
    assert config.RESPONSES['baseline'] == {
        'event': config.STIM_ONSET_EVENT,
        'window': (-0.35, -0.1),
        'baseline_correct': False,
        'masking_events': [],
        'ANOVA': {'contrast': [0, 6.25, 12.5, 25, 100]},
        'ANOVA_trials': {'feedbackType': [1]},
        'min_trials': 5,
        'min_subjects': 2,
    }
    assert config.RESPONSES['stimulus'] == {
        'event': config.STIM_ONSET_EVENT,
        'window': (0.0, 0.35),
        'baseline_correct': True,
        'masking_events': ['feedback_times'],
        'ANOVA': {'contrast': [0, 6.25, 12.5, 25, 100]},
        'ANOVA_trials': {'feedbackType': [1]},
        'min_trials': 5,
        'min_subjects': 2,
    }
    assert config.RESPONSES['feedback'] == {
        'event': 'feedback_times',
        'window': (0.1, 0.35),
        'baseline_correct': True,
        'masking_events': [],
        'ANOVA': {'contrast': [0, 6.25, 12.5, 25, 100]},
        'ANOVA_trials': {'feedbackType': [1]},
        'min_trials': 5,
        'min_subjects': 2,
    }
    # the measurement window is the constant itself, not a copy of its values
    assert config.RESPONSES['stimulus']['window'] is config.STIMULUS_RESPONSE_WINDOW
    assert config.RESPONSES['feedback']['window'] is config.RESPONSE_MAGNITUDE_WINDOW


def test_min_response_time_leaves_three_stimulus_samples():
    """At TARGET_FS a kept trial has samples at 0, 1/fs and 2/fs before feedback."""
    assert config.MIN_RESPONSE_TIME == 0.067
    assert config.MIN_RESPONSE_TIME >= 2 / config.TARGET_FS


def _responses_entry(**overrides):
    """One-entry RESPONSES table: the shipped `stimulus` entry, fields replaced."""
    return {'stimulus': {**config.RESPONSES['stimulus'], **overrides}}


def test_validate_responses_accepts_shipped_table():
    config.validate_responses(config.RESPONSES)


def test_validate_responses_rejects_uncut_event():
    with pytest.raises(ValueError, match='stimulus.*event'):
        config.validate_responses(_responses_entry(event='goCue_times'))


@pytest.mark.parametrize('window', [(-2, -1), (0.5, 1.5), (0.35, 0.1)])
def test_validate_responses_rejects_window_outside_cut(window):
    """A window must open and close inside RESPONSE_WINDOW, in that order."""
    with pytest.raises(ValueError, match='stimulus.*window'):
        config.validate_responses(_responses_entry(window=window))


@pytest.mark.parametrize('masking_events', [['goCue_times'], [config.STIM_ONSET_EVENT]])
def test_validate_responses_rejects_backward_masking(masking_events):
    """Masking is forward-only, so a masking event must follow the entry's own."""
    entry = _responses_entry(event='feedback_times', masking_events=masking_events)
    with pytest.raises(ValueError, match='stimulus.*mask'):
        config.validate_responses(entry)


def test_validate_responses_rejects_signed_contrast_factor():
    """`signed_contrast` collapses its two zero levels, so it cannot be a factor."""
    entry = _responses_entry(ANOVA={'signed_contrast': [], 'feedbackType': []})
    with pytest.raises(ValueError, match='stimulus.*signed_contrast'):
        config.validate_responses(entry)


def test_pose_qc_path_constants():
    assert config.POSE_FPATH.name == 'pose.pqt'
    assert config.POSE_LOG_FPATH.name == 'pose_log.pqt'


def test_lp_qc_labels():
    assert config.LP_QC_LABELS == ('qc_lp', 'qc_movement', 'qc_timing')


def test_video_qc_cols():
    assert config.VIDEO_QC_COLS == [
        'qc_videoLeft_focus',
        'qc_videoLeft_position',
        'qc_videoLeft_brightness',
        'qc_videoLeft_resolution',
        'qc_videoLeft_wheel_alignment',
        'qc_videoLeft_timestamps',
        'qc_videoLeft_dropped_frames',
        'qc_videoLeft_pin_state',
    ]


def test_qc_value_order():
    assert config.QC_VALUE_ORDER == ['NOT_SET', 'CRITICAL', 'FAIL', 'WARNING', 'PASS']


def test_pose_measures_structure():
    assert config.POSE_MEASURES['paw'] == (
        'firstMovement_times', ['paw_l', 'paw_r'], 'sum_speed')
    assert config.POSE_MEASURES['nose'] == (
        'stimOnTrigger_times', ['nose_tip'], 'speed')
    assert config.POSE_MEASURES['tongue_speed'] == (
        'feedback_times', ['tongue_end_l', 'tongue_end_r'], 'sum_speed')
    assert config.POSE_MEASURES['tongue_likelihood'] == (
        'feedback_times', ['tongue_end_l', 'tongue_end_r'], 'max_likelihood')


def _format(family):
    """Format every formula in a family with the literal response column name."""
    return {name: tpl.format(response='response') for name, tpl in family.items()}


def _dropped_terms(**overrides):
    """The shipped feedback drop-one table with labels replaced or added."""
    return {**config.RESPONSE_DROPPED_TERMS['feedback'], **overrides}


# Input trials column -> the column the model reads it under. response_time
# enters log-transformed (heavy right skew), mean_speed raw, feedbackType
# under the name the formulas use.
_EXPECTED_PREDICTOR_COLUMNS = {
    'contrast': 'contrast',
    'side': 'side',
    'feedbackType': 'reward',
    'choice_side': 'choice_side',
    'mean_speed': 'mean_speed',
    'quiescencePeriod': 'quiescence',
    'response_time': 'log_response_time',
    'iti': 'log_iti',
    'trial': 'trial_number',
    'previous_outcome': 'previous_outcome',
}


def test_zscore_ignores_and_keeps_nans():
    values = pd.Series([1., 2., np.nan, 3.], index=[10, 11, 12, 13])
    scored = config.zscore(values)
    assert list(scored.index) == [10, 11, 12, 13]
    assert np.isnan(scored[12])
    assert scored.mean() == pytest.approx(0)
    assert np.nanstd(scored) == pytest.approx(1)


def test_predictor_transforms_output_columns():
    assert {col: out for col, (_, out)
            in config.PREDICTOR_TRANSFORMS.items()} == _EXPECTED_PREDICTOR_COLUMNS


def test_predictor_coding_produces_every_model_column():
    """Every column a shipped encoding formula reads comes out of
    `code_predictors` on a trials frame carrying the transforms' inputs."""
    from iblnm.data import PhotometrySession
    trials = pd.DataFrame({
        'contrast': [6.25, 25.], 'side': ['contra', 'ipsi'],
        'feedbackType': [1, -1], 'choice_side': ['ipsi', 'contra'],
        'mean_speed': [1., 2.], 'quiescencePeriod': [0.3, 0.5],
        'response_time': [0.3, 0.6], 'iti': [1., 2.], 'trial': [0, 1],
        'previous_outcome': [1., -1.]})
    produced = set(PhotometrySession.code_predictors(trials).columns)
    for table in config.RESPONSE_DROPPED_TERMS.values():
        for reference, _ in table.values():
            assert set(config.formula_terms(reference)) - {'contrast:side'} \
                <= produced
    assert set(config.PERSESSION_REGRESSORS) <= produced


# The controls each window's models hold in every reference and every reduced
# model: main effects that are never a label.
_CONTROLS = {
    'baseline': ['trial_number'],
    'stimulus': ['mean_speed', 'choice_side', 'log_response_time',
                 'trial_number'],
    'feedback': ['mean_speed', 'choice_side', 'log_response_time',
                 'trial_number'],
}


def test_encoding_formulas():
    """The window formulas, pinned as literal data: what is defined by then,
    the controls, and `contrast:side` in the full models only."""
    controls = ' + mean_speed + choice_side + log_response_time + trial_number'
    assert config.BASELINE_ENCODING_FORMULA == (
        '{response} ~ log_iti + trial_number')
    assert config.STIMULUS_MAIN_EFFECTS_ENCODING_FORMULA == (
        '{response} ~ log_iti + contrast + side' + controls)
    assert config.STIMULUS_ENCODING_FORMULA == (
        '{response} ~ log_iti + contrast + side' + controls
        + ' + contrast:side')
    assert config.FEEDBACK_MAIN_EFFECTS_ENCODING_FORMULA == (
        '{response} ~ log_iti + contrast_correct + contrast_error + side'
        ' + reward' + controls)
    assert config.FEEDBACK_ENCODING_FORMULA == (
        '{response} ~ log_iti + contrast_correct + contrast_error + side'
        ' + reward' + controls + ' + contrast:side')


def test_one_label_table_per_response_window():
    assert set(config.RESPONSE_DROPPED_TERMS) == set(config.RESPONSES)


@pytest.mark.parametrize('window, labels', [
    ('baseline', ['log_iti']),
    ('stimulus', ['log_iti', 'contrast', 'side', 'contrast:side']),
    ('feedback', ['log_iti', 'contrast_correct', 'contrast_error', 'side',
                  'reward', 'contrast:side'])])
def test_tested_terms_per_window(window, labels):
    assert list(config.RESPONSE_DROPPED_TERMS[window]) == labels


def test_persession_regressors_are_the_tested_main_effects():
    assert config.PERSESSION_REGRESSORS == [
        'log_iti', 'contrast', 'side', 'contrast_correct', 'contrast_error',
        'reward']
    mains = {label for table in config.RESPONSE_DROPPED_TERMS.values()
             for label in table if ':' not in label}
    assert mains == set(config.PERSESSION_REGRESSORS)


def test_persession_fdr_families_are_keyed_by_window():
    assert config.PERSESSION_FDR_GROUP_COLS == ('target_NM', 'window',
                                                'term_class')


def test_no_model_holds_an_excluded_term():
    """Behavior, trial history, block side and reaction time enter no model,
    and no control enters an interaction."""
    from iblnm.analysis import dropone_formulas
    excluded = {'log_reaction_time', 'block_side', 'quiescence',
                'previous_outcome'}
    for table in config.RESPONSE_DROPPED_TERMS.values():
        for pair in dropone_formulas(table).values():
            for formula in pair:
                for term in config.formula_terms(formula):
                    assert not any(name in term for name in excluded), term
                    if ':' in term:
                        assert not {'choice_side', 'log_response_time'} \
                            & set(term.split(':')), term


@pytest.mark.parametrize('window', ['baseline', 'stimulus', 'feedback'])
def test_controls_stand_in_every_model_and_are_never_scored(window):
    from iblnm.analysis import dropone_formulas
    table = config.RESPONSE_DROPPED_TERMS[window]
    assert not set(_CONTROLS[window]) & set(table)
    for reference, reduced in dropone_formulas(table).values():
        assert set(_CONTROLS[window]) <= set(config.formula_terms(reference))
        assert set(_CONTROLS[window]) <= set(config.formula_terms(reduced))


@pytest.mark.parametrize('window, mains, full', [
    ('baseline', 'BASELINE_ENCODING_FORMULA', None),
    ('stimulus', 'STIMULUS_MAIN_EFFECTS_ENCODING_FORMULA',
     'STIMULUS_ENCODING_FORMULA'),
    ('feedback', 'FEEDBACK_MAIN_EFFECTS_ENCODING_FORMULA',
     'FEEDBACK_ENCODING_FORMULA')])
def test_dropped_terms_per_label(window, mains, full):
    """Every label drops itself alone: a main effect from its window's
    main-effects model, an interaction from its window's full model."""
    for label, (reference, terms) in config.RESPONSE_DROPPED_TERMS[
            window].items():
        assert terms == [label]
        assert reference == getattr(
            config, mains if ':' not in label else full), label


def test_a_main_effect_label_is_scored_between_interaction_free_models():
    """`side` at feedback is the main effects against the same without it:
    neither model of the pair carries an interaction."""
    from iblnm.analysis import dropone_formulas
    reference, reduced = dropone_formulas(
        config.RESPONSE_DROPPED_TERMS['feedback'])['side']
    assert reference == config.FEEDBACK_MAIN_EFFECTS_ENCODING_FORMULA
    assert reduced == ('{response} ~ log_iti + contrast_correct'
                       ' + contrast_error + reward + mean_speed + choice_side'
                       ' + log_response_time + trial_number')


def test_an_interaction_label_leaves_its_constituent_mains_standing():
    """`contrast:side` at stimulus onset drops one term, keeping both mains,
    so the ΔR² is the interaction's own contribution over the additive
    effects."""
    from iblnm.analysis import dropone_formulas
    reference, reduced = dropone_formulas(
        config.RESPONSE_DROPPED_TERMS['stimulus'])['contrast:side']
    assert reference == config.STIMULUS_ENCODING_FORMULA
    assert reduced == config.STIMULUS_MAIN_EFFECTS_ENCODING_FORMULA


def test_validate_dropped_terms_accepts_the_shipped_tables():
    for table in config.RESPONSE_DROPPED_TERMS.values():
        config.validate_dropped_terms(table)


def test_validate_dropped_terms_rejects_a_term_outside_its_reference():
    """`contrast:side` is a term of the full model but not of the reference
    this label names."""
    with pytest.raises(ValueError, match="'side'.*'contrast:side'"):
        config.validate_dropped_terms(_dropped_terms(
            side=(config.FEEDBACK_MAIN_EFFECTS_ENCODING_FORMULA,
                  ['side', 'contrast:side'])))


_CAUSAL_CONTROLS = {'trial_number', 'log_iti', 'previous_outcome'}


@pytest.mark.parametrize('family', ['unsigned', 'signed'])
def test_causal_models_test_one_activity_term_over_the_controls(family):
    """Each model's one label drops its activity term and keeps the controls
    and, in the slope models, the baseline."""
    from iblnm.analysis import dropone_formulas
    tables = config.CAUSAL_DROPPED_TERMS[family]
    assert set(tables) == {'baseline', 'adaptive', 'fixed'}
    tested = {'baseline': 'baseline', 'adaptive': 'adaptive_slope',
              'fixed': 'fixed_slope'}
    for model, term in tested.items():
        reference, reduced = dropone_formulas(tables[model])[term]
        assert set(config.formula_terms(reference)) - set(
            config.formula_terms(reduced)) == {term}
        assert _CAUSAL_CONTROLS | {'baseline'} - {term} <= set(
            config.formula_terms(reduced))
        for formula in (reference, reduced):
            for excluded in ('block_side', 'quiescence', 'log_reaction_time',
                             'mean_speed'):
                assert excluded not in formula, (model, formula)


def test_causal_dropped_terms_validate():
    for tables in config.CAUSAL_DROPPED_TERMS.values():
        for table in tables.values():
            config.validate_dropped_terms(table)


def test_causal_signed_family_reads_relative_contrast():
    """The choice models control for signed contrast in place of unsigned."""
    for model, table in config.CAUSAL_DROPPED_TERMS['signed'].items():
        for label, (reference, _) in table.items():
            terms = config.formula_terms(reference)
            assert 'C(relative_contrast)' in terms, (model, label)
            assert 'C(contrast)' not in terms, (model, label)


def test_causal_outcomes():
    assert config.CAUSAL_OUTCOMES == {
        'log_response_time': ('log_response_time', 'ols', 'unsigned'),
        'accuracy': ('accuracy', 'logit', 'unsigned'),
        'choice': ('choice', 'logit', 'signed'),
        'mean_speed': ('mean_speed', 'ols', 'unsigned'),
    }
    assert config.EARLY_WINDOW == (0.05, 0.2)
    assert config.ADAPTIVE_SLOPE_WINDOW == (0.05, 0.15)


def test_qc_blocker_steps_in_flow_order():
    assert list(config.QC_BLOCKER_STEPS) == [
        'missing raw data', 'not extracted', 'insufficient trials',
        'bad trial data', 'band inversion']
    assert config.QC_BLOCKER_STEPS['bad trial data'] == {
        'IncompleteEventTimes', 'MissingBlockInfo', 'TrialsNotInPhotometryTime'}


def test_analysis_qc_blockers_are_the_union_of_the_steps():
    assert config.ANALYSIS_QC_BLOCKERS == set().union(
        *config.QC_BLOCKER_STEPS.values())
    assert config.ANALYSIS_QC_BLOCKERS == {
        'MissingExtractedData', 'MissingRawData', 'InsufficientTrials',
        'IncompleteEventTimes', 'TrialsNotInPhotometryTime',
        'QCValidationError', 'MissingBlockInfo'}


def test_pose_qc_thresholds():
    assert config.POSE_QC_THRESHOLDS == {'min_peak_val': ('>', 0.5)}


def test_persession_thresholds():
    assert config.MIN_TRIALS_PERSESSION == 50
