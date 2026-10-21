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
        'ANOVA': {'contrast': [0, 6.25, 12.5, 25], 'side': [],
                  'feedbackType': []},
        'min_trials': 5,
        'min_subjects': 2,
    }
    assert config.RESPONSES['stimulus'] == {
        'event': config.STIM_ONSET_EVENT,
        'window': config.RESPONSE_MAGNITUDE_WINDOW,
        'baseline_correct': True,
        'masking_events': ['feedback_times'],
        'ANOVA': {'contrast': [0, 6.25, 12.5, 25], 'side': [],
                  'feedbackType': []},
        'min_trials': 5,
        'min_subjects': 2,
    }
    assert config.RESPONSES['feedback'] == {
        'event': 'feedback_times',
        'window': config.RESPONSE_MAGNITUDE_WINDOW,
        'baseline_correct': True,
        'masking_events': [],
        'ANOVA': {'contrast': [0, 6.25, 12.5, 25], 'side': [],
                  'feedbackType': []},
        'min_trials': 5,
        'min_subjects': 2,
    }
    # the measurement window is the constant itself, not a copy of its values
    assert config.RESPONSES['stimulus']['window'] is config.RESPONSE_MAGNITUDE_WINDOW
    assert config.RESPONSES['feedback']['window'] is config.RESPONSE_MAGNITUDE_WINDOW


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
    return {**config.RESPONSE_DROPPED_TERMS['feedback_times'], **overrides}


# Input trials column -> the column the model reads it under. reaction_time
# enters log-transformed (heavy right skew), mean_speed raw, feedbackType
# under the name the formulas use.
_EXPECTED_PREDICTOR_COLUMNS = {
    'contrast': 'contrast',
    'side': 'side',
    'feedbackType': 'reward',
    'choice_side': 'choice_side',
    'reaction_time': 'log_reaction_time',
    'mean_speed': 'mean_speed',
    'wheel_speed': 'wheel_speed',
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


def test_predictor_transforms_every_regressor_is_produced():
    """Every main effect the persession models fit has a transform behind it."""
    produced = {out for _, out in config.PREDICTOR_TRANSFORMS.values()}
    assert set(config.PERSESSION_REGRESSORS) <= produced


def _termsets(formula):
    """Right-hand-side terms of a formula as a list of variable frozensets."""
    rhs = formula.split('~')[1]
    return [frozenset(t.strip().split(':')) for t in rhs.split('+')]


# The feedback response model, pinned as literal data: the five mains, the
# wheel-speed control, and every two-way except side:reward, choice_side:side
# and choice_side:reward.
_EXPECTED_FEEDBACK_MODEL = (
    '{response} ~ contrast + side + reward + choice_side + log_reaction_time'
    ' + wheel_speed + contrast:side + contrast:reward + contrast:choice_side'
    ' + contrast:log_reaction_time + side:log_reaction_time'
    ' + reward:log_reaction_time + choice_side:log_reaction_time')

# The stimulus-onset model: no reward, which is decided after the window, and
# choice_side as a control beside wheel_speed, with no interaction.
_EXPECTED_STIMULUS_MODEL = (
    '{response} ~ contrast + side + choice_side + log_reaction_time'
    ' + wheel_speed + contrast:side + contrast:log_reaction_time'
    ' + side:log_reaction_time')


def test_feedback_model_formula():
    assert config.FEEDBACK_MODEL_FORMULA == _EXPECTED_FEEDBACK_MODEL


def test_stimulus_model_formula():
    assert config.STIMULUS_MODEL_FORMULA == _EXPECTED_STIMULUS_MODEL


def test_one_label_table_per_response_event():
    assert list(config.RESPONSE_DROPPED_TERMS) == config.RESPONSE_EVENTS


def test_stimulus_labels_test_no_reward_and_no_choice_side():
    """Stimulus onset scores three mains and their three two-ways; choice_side
    stands in every model of the table, as a control, and reward in none."""
    from iblnm.analysis import dropone_formulas
    table = config.RESPONSE_DROPPED_TERMS[config.STIM_ONSET_EVENT]
    assert set(table) == {
        'contrast', 'side', 'log_reaction_time', 'contrast:side',
        'contrast:log_reaction_time', 'side:log_reaction_time'}
    for pair in dropone_formulas(table).values():
        for formula in pair:
            terms = config.formula_terms(formula)
            assert 'choice_side' in terms
            assert not any('reward' in term for term in terms)


def test_main_effects_formula_holds_the_five_regressors_and_no_interaction():
    assert config.PERSESSION_REGRESSORS == [
        'contrast', 'side', 'reward', 'choice_side', 'log_reaction_time']
    assert (config.formula_terms(config.FEEDBACK_MAIN_EFFECTS_FORMULA)
            == [*config.PERSESSION_REGRESSORS, 'wheel_speed'])


def test_wheel_speed_is_a_control_in_every_model_and_never_scored():
    """Every reference and every reduced model holds `wheel_speed`, and no
    drop-one label names it."""
    from iblnm.analysis import dropone_formulas
    assert 'wheel_speed' not in config.PERSESSION_REGRESSORS
    assert 'wheel_speed' in config.RESPONSE_MAGNITUDE_COLUMNS
    for table in config.RESPONSE_DROPPED_TERMS.values():
        assert 'wheel_speed' not in table
        for reference, reduced in dropone_formulas(table).values():
            assert 'wheel_speed' in config.formula_terms(reference)
            assert 'wheel_speed' in config.formula_terms(reduced)


def test_response_model_structure():
    full = _termsets(config.FEEDBACK_MODEL_FORMULA.format(response='response'))
    assert len(full) == 13
    for regressor in config.PERSESSION_REGRESSORS:   # all five mains present
        assert frozenset({regressor}) in full
    for pair in ({'side', 'reward'}, {'choice_side', 'side'},
                 {'choice_side', 'reward'}):   # collinear/choice two-ways out
        assert frozenset(pair) not in full
    for pair in ({'contrast', 'choice_side'},  # choice keeps non-task interactions
                 {'choice_side', 'log_reaction_time'}):
        assert frozenset(pair) in full


def test_dropped_terms_label_set():
    """Twelve feedback labels: the five mains, plus one per two-way term."""
    terms = config.formula_terms(config.FEEDBACK_MODEL_FORMULA)
    interactions = [term for term in terms if ':' in term]
    assert len(interactions) == 7
    assert set(config.RESPONSE_DROPPED_TERMS['feedback_times']) == {
        *config.PERSESSION_REGRESSORS, *interactions}


@pytest.mark.parametrize('event, mains, full', [
    ('stimOnTrigger_times', 'STIMULUS_MAIN_EFFECTS_FORMULA',
     'STIMULUS_MODEL_FORMULA'),
    ('feedback_times', 'FEEDBACK_MAIN_EFFECTS_FORMULA',
     'FEEDBACK_MODEL_FORMULA')])
def test_dropped_terms_per_label(event, mains, full):
    """Every label drops itself alone: a main effect from its event's
    main-effects model, an interaction from its event's full model."""
    for label, (reference, terms) in config.RESPONSE_DROPPED_TERMS[
            event].items():
        assert terms == [label]
        assert reference == getattr(
            config, mains if label in config.PERSESSION_REGRESSORS
            else full), label


def test_a_main_effect_label_is_scored_between_interaction_free_models():
    """`contrast` is the five main effects against the other four: neither
    model of the pair carries an interaction."""
    from iblnm.analysis import dropone_formulas
    reference, reduced = dropone_formulas(
        config.RESPONSE_DROPPED_TERMS['feedback_times'])['contrast']
    assert reference == config.FEEDBACK_MAIN_EFFECTS_FORMULA
    assert reduced == ('{response} ~ side + reward + choice_side'
                       ' + log_reaction_time + wheel_speed')


def test_an_interaction_label_leaves_its_constituent_mains_standing():
    """`contrast:side` drops one term. Its reduced model keeps both mains and
    every other two-way, so the ΔR² is the interaction's own contribution over
    a model that already has the additive effects."""
    from iblnm.analysis import dropone_formulas
    reference, reduced = dropone_formulas(
        config.RESPONSE_DROPPED_TERMS['feedback_times'])['contrast:side']
    terms = config.formula_terms(reduced)
    assert reference == config.FEEDBACK_MODEL_FORMULA
    assert 'contrast:side' not in terms
    assert {'contrast', 'side', 'contrast:reward'} <= set(terms)


def test_validate_dropped_terms_accepts_the_shipped_tables():
    for table in config.RESPONSE_DROPPED_TERMS.values():
        config.validate_dropped_terms(table)


def test_validate_dropped_terms_rejects_a_term_outside_its_reference():
    """`contrast:side` is a term of the full model but not of the reference
    this label names."""
    with pytest.raises(ValueError, match="'side'.*'contrast:side'"):
        config.validate_dropped_terms(_dropped_terms(
            side=(config.FEEDBACK_MAIN_EFFECTS_FORMULA,
                  ['side', 'contrast:side'])))


_CAUSAL_CONTROLS = {'C(block_side)', 'quiescence'}


def test_causal_baseline_interaction_label_adds_it_to_the_reference_only():
    from iblnm.analysis import dropone_formulas
    reference, reduced = dropone_formulas(
        config.CAUSAL_DROPPED_TERMS['unsigned']['baseline'])[
            'baseline:C(contrast)']
    shared = {'baseline', 'C(contrast)', *_CAUSAL_CONTROLS}
    assert 'baseline:C(contrast)' in config.formula_terms(reference)
    assert 'baseline:C(contrast)' not in config.formula_terms(reduced)
    assert shared <= set(config.formula_terms(reference))
    assert shared <= set(config.formula_terms(reduced))


def test_causal_joint_labels_drop_one_activity_term_each():
    """Both joint labels share one reference holding both activity terms; each
    reduced model keeps the other."""
    from iblnm.analysis import dropone_formulas
    pairs = dropone_formulas(config.CAUSAL_DROPPED_TERMS['unsigned']['joint'])
    assert set(pairs) == {'baseline', 'stimulus_slope'}
    assert pairs['baseline'][0] == pairs['stimulus_slope'][0]
    assert config.formula_terms(pairs['baseline'][1])[-1] == 'stimulus_slope'
    assert config.formula_terms(pairs['stimulus_slope'][1])[-1] == 'baseline'


def test_causal_signed_family_reads_relative_contrast():
    """The choice models control for signed contrast in place of unsigned."""
    for model, table in config.CAUSAL_DROPPED_TERMS['signed'].items():
        for label, (reference, _) in table.items():
            terms = config.formula_terms(reference)
            assert 'C(relative_contrast)' in terms, (model, label)
            assert 'C(contrast)' not in terms, (model, label)
    assert 'baseline:C(relative_contrast)' in (
        config.CAUSAL_DROPPED_TERMS['signed']['baseline'])


def test_causal_outcomes():
    assert config.CAUSAL_OUTCOMES == {
        'log_reaction_time': ('log_reaction_time', 'ols', 'unsigned'),
        'log_response_time': ('log_response_time', 'ols', 'unsigned'),
        'accuracy': ('accuracy', 'logit', 'unsigned'),
        'choice': ('choice', 'logit', 'signed'),
    }
    assert config.CAUSAL_STIMULUS_WINDOW == (0.01, 0.2)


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
