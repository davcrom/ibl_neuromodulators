"""Causal models of behavior on pre- and early post-stimulus activity.

Asks whether a recording's activity predicts behavior on the same trial beyond
what the task sets: each --outcome is regressed, per recording, on the
pre-stimulus ``baseline`` and the early ``stimulus_slope`` with the contrast,
the block side and the quiescence period held as controls. Two models per
outcome, ``config.CAUSAL_DROPPED_TERMS``: ``baseline`` on every selected trial,
and ``joint`` on the trials with no movement inside the slope's window. Each
label is scored against a cross-session swap null drawn from other mice
recording the same target.

Each --outcome is one independent analysis, written to its own file,
``results/baseline/causal_persession_{outcome}.parquet``, so outcomes run as
separate processes in parallel without contending for one file. Its rows carry
an ``outcome`` column, so the four files concatenate into one table.

Usage:
    python scripts/baseline.py --outcome choice              # read saved fits
    python scripts/baseline.py --outcome choice --reprocess  # refit, then save
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from iblnm import analysis, task
from iblnm.analysis import add_fdr_qvalues, aggregate_conditions, band_ylim
from iblnm.config import (AGGREGATION_MODES, AGGREGATION_UNITS,
                          CAUSAL_DROPPED_TERMS, CAUSAL_OUTCOMES,
                          CAUSAL_STIMULUS_WINDOW, FIGURE_DPI,
                          MIN_TRIALS_PERSESSION,
                          OLS_PERSESSION_COLUMNS, PERSESSION_N_RESAMPLES,
                          PERSESSION_PVAL_SEED, PROJECT_ROOT, RESPONSES,
                          RESULTS_DIR,
                          SESSIONS_FPATH, SESSIONS_H5_DIR, STIM_ONSET_EVENT,
                          zscore)
from iblnm.data import (DonorFrame, PhotometrySession, PhotometrySessionGroup,
                        assemble_pvalue_table, response_column)
from iblnm.io import _get_default_connection
from iblnm.vis import (CAUSAL_OUTCOME_DISPLAY, plot_baseline_schematic,
                       plot_block_switch, plot_relative_contrast,
                       plot_unique_contribution)

from iblphotometry import processing

# VTA-DA recording used for the schematic intro figure. Dominant-direction and
# significant in both models (performance slope < 0, RT slope > 0; both p < 0.05)
# with a flat, non-drifting z-scored baseline across trials. Hardcoded; not
# derived in code.
EXAMPLE_EID = '26d93d1d-97f1-40f0-b84c-28229135f6fa'

# Unused: kept as a reminder to consider a gentler low-pass bleach correction
# than the stored preprocessing applies.
PIPELINE = [
        dict(
            function=processing.lowpass_bleachcorrect,
            parameters=dict(
                correction_method='subtract-divide',
                N=3,
                Wn=0.001,
            ),
            inputs=('signal',),
            output='signal_bleach_corrected',
        ),
        dict(
            function=processing.lowpass_bleachcorrect,
            parameters=dict(
                correction_method='subtract-divide',
                N=3,
                Wn=0.001,
            ),
            inputs=('reference',),
            output='reference_bleach_corrected',
        ),
        dict(
            function=processing.isosbestic_correct,
            parameters=dict(
                regression_method='mse',
                correction_method='subtract',
            ),
            inputs=('signal_bleach_corrected', 'reference_bleach_corrected'),
            output='result',
        ),
        dict(
            function=processing.zscore,
            parameters=dict(mode='classic'),
            inputs=('result',),
            output='result',
        ),
    ]


# The activity predictors, measured per recording off the stored stimulus-onset
# cut; the columns a donor swaps in for the focal recording's own.
ACTIVITY_COLUMNS = ['baseline', 'stimulus_slope']

# config.CAUSAL_OUTCOMES engine name -> the substitutable model family fitted.
ENGINES = {'ols': analysis.SubstitutableOLS,
           'logit': analysis.SubstitutableLogit}

# The per-recording table: the response models' columns, with the outcome and
# the model naming the cell within the recording where they name the event.
_EVENT_POSITION = OLS_PERSESSION_COLUMNS.index('event')
CAUSAL_PERSESSION_COLUMNS = (OLS_PERSESSION_COLUMNS[:_EVENT_POSITION]
                             + ['outcome', 'model']
                             + OLS_PERSESSION_COLUMNS[_EVENT_POSITION + 1:])


def _model_criteria(min_reaction_time: float,
                    activity: list[str]) -> dict:
    """One model's `filter_trials` criteria, its outcome not yet named.

    Go trials whose reaction and response times are positive, so both have a
    log, and that carry every control and the model's activity predictors.
    """
    return {
        'exclude_nogo': True,
        'complete': ['contrast', 'signed_contrast', 'stim_side',
                     'probabilityLeft', 'quiescencePeriod', *activity],
        'bounds': {'reaction_time': ('>', min_reaction_time),
                   'response_time': ('>', 0)},
    }


# Model -> its trial criteria. The joint model reads the slope over
# CAUSAL_STIMULUS_WINDOW, so it keeps only the trials with no movement before
# that window ends; the baseline model is not charged those trials.
CAUSAL_TRIAL_CRITERIA = {
    'baseline': _model_criteria(0, ['baseline']),
    'joint': _model_criteria(CAUSAL_STIMULUS_WINDOW[1], ACTIVITY_COLUMNS),
}


def measure_activity(ps) -> pd.DataFrame:
    """Every recording's activity predictors, one row per region x trial.

    ``baseline`` is the mean over the ``baseline`` response window, not
    baseline-corrected, z-scored within the recording; ``stimulus_slope`` the
    least-squares slope over ``CAUSAL_STIMULUS_WINDOW``, not baseline-corrected
    either. Both read the stored cut at ``STIM_ONSET_EVENT``, unmasked.
    Loads the trials, their timings and the responses on the way.

    Returns
    -------
    pandas.DataFrame
        Indexed by (``brain_region``, ``trial``), columns
        ``ACTIVITY_COLUMNS``.
    """
    ps.load_trials()
    ps.extract_trial_timings()
    ps.load_responses('photometry')
    measures = {}
    for name, window, reduction in (
            ('baseline', RESPONSES['baseline']['window'],
             analysis.compute_response_magnitude),
            ('stimulus_slope', CAUSAL_STIMULUS_WINDOW,
             analysis.compute_response_slope)):
        magnitudes = ps.extract_response_magnitudes(
            window, [], False, events=[STIM_ONSET_EVENT], reduction=reduction)
        measures[name] = magnitudes.set_index(['brain_region',
                                               'trial'])['response']
    activity = pd.DataFrame(measures)
    activity['baseline'] = activity.groupby(level='brain_region')[
        'baseline'].transform(zscore)
    return activity


def select_recording(ps, activity: pd.DataFrame, region: str) -> None:
    """Put one recording's activity predictors on the trials table.

    The formulas name ``baseline`` and ``stimulus_slope`` whichever fiber is
    fitted, so each recording's values are written under those names in turn,
    replacing the last one's. The mask is cleared first, so they land on the
    whole table.
    """
    ps.filter_trials()
    ps.trials = ps.trials.drop(columns=ACTIVITY_COLUMNS, errors='ignore')
    ps.add_trial_columns(activity.loc[region])


def _relative_trials(ps, region: str) -> pd.DataFrame:
    """The masked trials with sides and contrast relative to ``region``'s
    hemisphere (:func:`iblnm.task.add_relative_contrast`)."""
    hemisphere = dict(zip(ps.brain_region, ps.hemisphere))[region]
    return task.add_relative_contrast(ps.trials.assign(hemisphere=hemisphere))


# Outcome dependent column (config.CAUSAL_OUTCOMES) -> its per-trial values,
# from the hemisphere-relative trials. Reaction and response time end at the
# first movement and at the choice, never at feedback. A trial with no
# outcome scores NaN, so the completeness criterion drops it.
OUTCOME_VALUES = {
    'log_reaction_time': lambda trials: np.log(
        trials['reaction_time'].where(trials['reaction_time'] > 0)),
    'log_response_time': lambda trials: np.log(
        trials['response_time'].where(trials['response_time'] > 0)),
    'accuracy': lambda trials: (trials['feedbackType'] == 1).astype(float)
    .where(trials['feedbackType'].notna()),
    'choice': lambda trials: (trials['choice_side'] == 'contra').astype(float)
    .where(trials['choice'].isin([-1, 1])),
}


def outcome_values(ps, region: str, dependent: str) -> pd.Series:
    """One recording's outcome per trial, indexed by ``trial``.

    Per recording because ``choice`` is the contralateral choice, and which
    side is contralateral depends on the fiber's hemisphere.
    """
    trials = _relative_trials(ps, region)
    return OUTCOME_VALUES[dependent](trials).set_axis(trials['trial'])


def _coded_frame(ps, region: str) -> pd.DataFrame:
    """The masked trials coded relative to ``region``'s hemisphere."""
    return PhotometrySession.code_predictors(_relative_trials(ps, region))


def prepare_donor(ps) -> dict[str, list[DonorFrame]]:
    """First pass: one session's contribution to each model's swap null.

    :func:`fit_session`'s measurement, then per recording and per model the
    coded frame under that model's trial criteria. No outcome is required:
    a donor contributes its activity columns and their trial order, never its
    behavior. Each frame names its fiber and that fiber's target, so the pool
    is keyed per recording and ``same_target`` admits a donor by the
    population it recorded.

    Returns
    -------
    dict[str, list[DonorFrame]]
        ``CAUSAL_TRIAL_CRITERIA`` model -> one frame per recording, in
        ``ps.brain_region`` order, for
        :meth:`PhotometrySessionGroup.collect_donor_frames`.
    """
    activity = measure_activity(ps)
    targets = dict(zip(ps.brain_region, ps.target_NM))
    donors = {model: [] for model in CAUSAL_TRIAL_CRITERIA}
    for region in activity.index.unique('brain_region'):
        select_recording(ps, activity, region)
        for model, criteria in CAUSAL_TRIAL_CRITERIA.items():
            ps.filter_trials(**criteria)
            donors[model].append(DonorFrame(
                ps.eid, ps.subject, (targets[region],),
                _coded_frame(ps, region), region))
    return donors


def fit_session(ps, outcome: str, donors: dict) -> pd.DataFrame:
    """Second pass: fit one session's causal models of one outcome.

    Per recording, the activity predictors and the outcome go onto the trials
    table, then per model the trials are masked to that model's criteria with
    the outcome required present, and the model's drop-one table is fitted
    through :meth:`PhotometrySession.fit_region_responses` with the outcome's
    engine. Only the activity columns are swapped, so ``baseline:C(contrast)``
    is nulled by the donor's baseline against the focal contrast, the focal
    ``baseline`` main effect kept. A recording-model the mask leaves under
    ``MIN_TRIALS_PERSESSION`` trials contributes nothing.

    Parameters
    ----------
    ps : PhotometrySession
        The session to fit.
    outcome : str
        A ``config.CAUSAL_OUTCOMES`` key.
    donors : dict
        Model -> that model's donor pool, keyed by (eid, region)
        (:func:`prepare_donor`). A model absent from it is fitted unscored.

    Returns
    -------
    pandas.DataFrame
        ``CAUSAL_PERSESSION_COLUMNS``, one row per recording x model x label.
    """
    dependent, engine, family = CAUSAL_OUTCOMES[outcome]
    activity = measure_activity(ps)
    targets = dict(zip(ps.brain_region, ps.target_NM))
    rng = np.random.default_rng(PERSESSION_PVAL_SEED)
    fits = []
    for region in activity.index.unique('brain_region'):
        # `same_target` compares a donor with the whole session's targets, so
        # a session recording two populations would admit the other fiber's
        # donors too; the pool is narrowed to this fiber's target first.
        pools = {model: {key: donor for key, donor in pool.items()
                         if targets[region] in donor.target_NM}
                 for model, pool in donors.items()}
        select_recording(ps, activity, region)
        column = response_column(region, dependent)
        ps.add_trial_columns(outcome_values(ps, region, dependent)
                             .rename(column))
        for model, dropped_terms in CAUSAL_DROPPED_TERMS[family].items():
            criteria = CAUSAL_TRIAL_CRITERIA[model]
            ps.filter_trials(**{**criteria,
                                'complete': [*criteria['complete'], column]})
            if len(ps.trials) < MIN_TRIALS_PERSESSION:
                continue
            fits.append(ps.fit_region_responses(
                region, column, {'outcome': outcome, 'model': model},
                dropped_terms, pools.get(model, {}), engine=ENGINES[engine],
                swapped=ACTIVITY_COLUMNS, columns=CAUSAL_PERSESSION_COLUMNS,
                donor_scope='same_target', rng=rng))
    return pd.concat(fits, ignore_index=True) if fits else pd.DataFrame(
        columns=CAUSAL_PERSESSION_COLUMNS)


# One per-target cell: a target's recordings of one outcome under one model's
# label. Corrected within target x outcome, the four labels one figure shows.
CAUSAL_CELL_KEYS = ['target_NM', 'outcome', 'model', 'predictor']
CAUSAL_FDR_GROUP_COLS = ('target_NM', 'outcome')


def target_table(fits: pd.DataFrame) -> pd.DataFrame:
    """Pool the per-recording fits into one swap test per target cell.

    The response models' assembler (:func:`iblnm.data.assemble_pvalue_table`)
    over ``CAUSAL_CELL_KEYS``, its ``delta_r2`` the deviance explained for the
    logistic outcomes, then Benjamini-Hochberg q-values within each
    ``CAUSAL_FDR_GROUP_COLS`` family. ``term_class`` is 'interaction' for the
    ``baseline:contrast`` label and 'main' otherwise.

    Parameters
    ----------
    fits : pandas.DataFrame
        ``CAUSAL_PERSESSION_COLUMNS`` rows, any number of outcomes.

    Returns
    -------
    pandas.DataFrame
        One row per target x outcome x model x label.
    """
    return add_fdr_qvalues(
        assemble_pvalue_table(
            fits, cell_keys=CAUSAL_CELL_KEYS,
            term_class=lambda label: 'interaction' if ':' in label else 'main',
            n_bootstrap=PERSESSION_N_RESAMPLES,
            random_state=PERSESSION_PVAL_SEED),
        group_cols=CAUSAL_FDR_GROUP_COLS)


# Thirds of a recording's baseline, low to high.
TERCILES = ['low', 'mid', 'high']


def baseline_trials(ps, outcome: str) -> pd.DataFrame:
    """Every recording's baseline-model trials, as the figures read them.

    Sides are relative to the recording's hemisphere, so ``choice`` is the
    contralateral choice whichever hemisphere the fiber is in. Every recording
    contributes, whatever its fit's significance.

    Returns
    -------
    pandas.DataFrame
        One row per recording x trial under the ``baseline`` model's
        criteria, in ``ps.brain_region`` order: ``eid``, ``subject``,
        ``brain_region``, ``target_NM``, the stimulus ``side`` and absolute
        ``contrast``, ``baseline``, its ``tercile`` within the recording
        (``TERCILES``) and the ``outcome`` (NaN where the trial has none).
    """
    dependent = CAUSAL_OUTCOMES[outcome][0]
    targets = dict(zip(ps.brain_region, ps.target_NM))
    activity = measure_activity(ps)
    frames = []
    for region in activity.index.unique('brain_region'):
        select_recording(ps, activity, region)
        ps.filter_trials(**CAUSAL_TRIAL_CRITERIA['baseline'])
        trials = _relative_trials(ps, region)
        values = OUTCOME_VALUES[dependent](trials)
        # Trials with no outcome draw nothing, so they set no tercile edge.
        frames.append(trials[['side', 'contrast', 'baseline']].assign(
            eid=ps.eid, subject=ps.subject, brain_region=region,
            target_NM=targets[region],
            tercile=pd.qcut(trials['baseline'].where(values.notna()), 3,
                            labels=TERCILES),
            outcome=values))
    return pd.concat(frames, ignore_index=True)


# The values traced around a block switch: the recording's baseline and the
# two choice indicators, whose means are the fractions of contra and ipsi
# choices.
BLOCK_SWITCH_COLUMNS = ['baseline', 'contra', 'ipsi']
BLOCK_SWITCH_WINDOW = 10  # trials either side of a switch


def block_switch_frame(ps) -> pd.DataFrame:
    """Every recording's trials as the block-switch traces read them.

    All trials, unmasked, so the trial sequence the switches are found in has
    no gaps. ``contra`` and ``ipsi`` indicate the chosen side relative to the
    fiber's hemisphere, NaN on a trial with no choice; ``block_side`` is the
    side the block makes likely, relative to the same hemisphere.

    Returns
    -------
    pandas.DataFrame
        One row per recording x trial, in trial order within each recording:
        ``subject``, ``target_NM``, ``brain_region``, ``recording`` (unique
        per session and fiber), ``trial``, ``block_side`` and
        ``BLOCK_SWITCH_COLUMNS``.
    """
    activity = measure_activity(ps)
    targets = dict(zip(ps.brain_region, ps.target_NM))
    frames = []
    for region in activity.index.unique('brain_region'):
        select_recording(ps, activity, region)
        trials = _relative_trials(ps, region)
        chose = trials['choice'].isin([-1, 1])
        frames.append(trials[['trial', 'block_side', 'baseline']].assign(
            subject=ps.subject, target_NM=targets[region],
            brain_region=region, recording=f'{ps.eid}/{region}',
            contra=(trials['choice_side'] == 'contra').astype(float)
            .where(chose),
            ipsi=(trials['choice_side'] == 'ipsi').astype(float).where(chose)))
    return pd.concat(frames, ignore_index=True)


def block_switch_traces(frame: pd.DataFrame,
                        window: int = BLOCK_SWITCH_WINDOW) -> dict:
    """``BLOCK_SWITCH_COLUMNS`` around switches into each biased block.

    Per mouse, the windows around every switch into a contra-likely and into an
    ipsi-likely block are averaged over the mouse's recordings
    (:func:`iblnm.analysis.transition_traces`, raw values, switches found
    within each recording); the per-mouse means are then averaged across the
    target's mice, so a mouse counts once however many recordings it has. A
    switch out of the unbiased first block counts as a switch into the block
    it enters.

    Parameters
    ----------
    frame : pandas.DataFrame
        :func:`block_switch_frame` rows, any number of sessions.
    window : int
        Half-window in trials around each switch.

    Returns
    -------
    dict
        ``{target_NM: {block_side: {'mean': arr, 'sem': arr}}}``, each ``arr``
        of shape ``(2*window+1, len(BLOCK_SWITCH_COLUMNS))``, the SEM across
        mice. A block side no mouse of the target switched into is absent.
    """
    indexers = analysis.switch_indexers('block_side', ['contra', 'ipsi'])
    traces = {}
    for target_nm, target in frame.groupby('target_NM', sort=False):
        mouse_means = {}
        for _, mouse in target.groupby('subject', sort=False):
            for side, stats in analysis.transition_traces(
                    mouse, BLOCK_SWITCH_COLUMNS, indexers, window,
                    unit_col='recording').items():
                mouse_means.setdefault(side, []).append(stats['mean'])
        traces[target_nm] = {
            side: analysis.transition_delta_stats(np.stack(means), None)
            for side, means in mouse_means.items()}
    return traces


# config.CAUSAL_OUTCOMES engine name -> what a fit's `delta_r2` holds.
EFFECT_MEASURES = {'ols': 'ΔR²', 'logit': 'deviance explained'}


def plot_target_figures(fits: pd.DataFrame, table: pd.DataFrame,
                        outcome: str, figures_dir: Path) -> None:
    """Save one drop-one figure per target and model of ``outcome``.

    ``{target_NM}_{outcome}_{model}.svg``: the model's labels along x in
    ``config.CAUSAL_DROPPED_TERMS`` order, each a violin of the target's
    per-recording effect size with its pooled value and interval from
    ``table``, colored where its ``q_value`` is significant. One figure per
    model, because the two models share the ``baseline`` label.

    Parameters
    ----------
    fits : pandas.DataFrame
        ``CAUSAL_PERSESSION_COLUMNS`` rows; other outcomes' rows are ignored.
    table : pandas.DataFrame
        The per-target table (:func:`target_table`).
    outcome : str
        A ``config.CAUSAL_OUTCOMES`` key.
    figures_dir : Path
        Output directory for the SVG figures.
    """
    _, engine, family = CAUSAL_OUTCOMES[outcome]
    targets = fits.loc[fits['outcome'] == outcome, 'target_NM'].unique()
    for model, labels in CAUSAL_DROPPED_TERMS[family].items():
        model_fits = fits[fits['model'] == model]
        model_table = table[table['model'] == model]
        for target_nm in targets:
            fig = plot_unique_contribution(
                model_fits, target_nm=target_nm, terms=list(labels),
                target_pvalues=model_table,
                select={'target_NM': target_nm, 'outcome': outcome},
                column_col='outcome', column_order=list,
                measure=EFFECT_MEASURES[engine])
            fig.savefig(figures_dir / f'{target_nm}_{outcome}_{model}.svg',
                        dpi=FIGURE_DPI, bbox_inches='tight')
            plt.close(fig)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--outcome', choices=list(CAUSAL_OUTCOMES),
                        required=True,
                        help='the behavioral outcome to model, a '
                             'config.CAUSAL_OUTCOMES key')
    parser.add_argument('--reprocess', action='store_true',
                        help='refit every recording and overwrite the saved '
                             'parquet; default reads the saved parquet')
    return parser.parse_args(argv)


BASELINE_RESULTS_DIR = RESULTS_DIR / 'baseline'
BASELINE_FIGURES_DIR = PROJECT_ROOT / 'figures/baseline'


def fits_path(outcome: str) -> Path:
    """One outcome's per-recording table, written by its own --reprocess."""
    return BASELINE_RESULTS_DIR / f'causal_persession_{outcome}.parquet'


# Lines of the tercile contrast curves: the bottom and top thirds of each
# recording's baseline, the low third faded. The middle third is not drawn.
TERCILE_LINE_STYLES = {'high': {'label': 'high baseline'},
                       'low': {'alpha': 0.4, 'label': 'low baseline'}}
TERCILE_GROUP_COLS = ['target_NM', 'side', 'contrast', 'tercile']


def plot_tercile_figures(trials: pd.DataFrame, outcome: str,
                         figures_dir: Path,
                         modes=('pool', 'subject')) -> None:
    """Save the outcome's contrast curves by baseline tercile, per target.

    The response contrast curves' layout and aggregation
    (``responses.py → plot_response_figures``), with baseline terciles in
    place of feedback: one figure per target and aggregation mode,
    ``{target_NM}_{outcome}_tercile_{mode}.svg``. A target with fewer than two
    mice is skipped.

    Parameters
    ----------
    trials : pandas.DataFrame
        :func:`baseline_trials` over every session.
    outcome : str
        A ``config.CAUSAL_OUTCOMES`` key.
    figures_dir : Path
        Output directory for the SVG figures.
    modes : sequence of str
        Keys of ``config.AGGREGATION_MODES``.
    """
    for mode in modes:
        cells = aggregate_conditions(trials, 'outcome', TERCILE_GROUP_COLS,
                                     **AGGREGATION_MODES[mode])
        # One y-range over the drawn terciles, shared by every target.
        ylim = band_ylim(cells[cells['tercile'].isin(TERCILE_LINE_STYLES)])
        for target_nm, target_trials in trials.groupby('target_NM'):
            if target_trials['subject'].nunique() < 2:
                continue
            fig = plot_relative_contrast(
                cells[cells['target_NM'] == target_nm], target_nm,
                f'{target_nm}: {outcome} by baseline tercile\n'
                f"{target_trials['eid'].nunique()} sessions, "
                f"{target_trials['subject'].nunique()} mice; "
                f'mean ± SEM over {AGGREGATION_UNITS[mode]}',
                ylabel=CAUSAL_OUTCOME_DISPLAY[outcome]['curve_label'],
                line_col='tercile', line_styles=TERCILE_LINE_STYLES,
                ylim=ylim)
            fig.savefig(
                figures_dir / f'{target_nm}_{outcome}_tercile_{mode}.svg',
                dpi=FIGURE_DPI, bbox_inches='tight')
            plt.close(fig)


def plot_block_switch_figures(frame: pd.DataFrame, figures_dir: Path) -> None:
    """Save ``{target_NM}_block_switch.svg`` per target from
    :func:`block_switch_traces` over ``frame``."""
    for target_nm, traces in block_switch_traces(frame).items():
        fig = plot_block_switch(traces, target_nm)
        fig.savefig(figures_dir / f'{target_nm}_block_switch.svg',
                    dpi=FIGURE_DPI, bbox_inches='tight')
        plt.close(fig)


if __name__ == '__main__':
    args = parse_args()

    one = _get_default_connection()
    group = PhotometrySessionGroup.from_catalog(
        pd.read_parquet(SESSIONS_FPATH), one=one, h5_dir=SESSIONS_H5_DIR)
    group.filter_sessions(session_types=('biased', 'ephys'))
    group.deduplicate()
    print(f"Recordings: {len(group.recordings)}, "
          f"mice: {group.recordings['subject'].nunique()}")

    if args.reprocess:
        # Pass 1: each model's donor pool, one frame per recording, held in
        # memory. Both passes run at `workers=1`: `process` pickles its kwargs
        # once per session, so a parallel pass would serialize the whole pool
        # once for every session in it.
        print("Preparing donor frames...")
        prepared = group.process(prepare_donor)
        donors = {model: group.collect_donor_frames(
                      [None if frames is None else frames[model]
                       for frames in prepared])
                  for model in CAUSAL_TRIAL_CRITERIA}
        print(f"Fitting {args.outcome} models...")
        fits = group.collect_fits(
            group.process(fit_session, outcome=args.outcome, donors=donors),
            columns=CAUSAL_PERSESSION_COLUMNS)
        BASELINE_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        fits.to_parquet(fits_path(args.outcome), index=False)
        print(f"Saved per-recording fits to {fits_path(args.outcome)}")
    elif not fits_path(args.outcome).exists():
        print(f"Error: {fits_path(args.outcome)} not found. Run `python "
              f"scripts/baseline.py --outcome {args.outcome} --reprocess` "
              "first.")
        raise SystemExit(1)

    # The target table covers every outcome fitted so far; its correction
    # families are per outcome, so one outcome's q-values do not depend on
    # which others have been fitted.
    fits = group.filter_to_recordings(pd.concat(
        [pd.read_parquet(fits_path(outcome)) for outcome in CAUSAL_OUTCOMES
         if fits_path(outcome).exists()], ignore_index=True))
    table = target_table(fits)
    table.to_csv(BASELINE_RESULTS_DIR / 'causal_target.csv', index=False)
    print(table[table['outcome'] == args.outcome].to_string(index=False))

    BASELINE_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot_target_figures(fits, table, args.outcome, BASELINE_FIGURES_DIR)
    print("Measuring tercile curves...")
    trials = pd.concat([frame for frame in group.process(
        baseline_trials, outcome=args.outcome) if frame is not None],
        ignore_index=True)
    plot_tercile_figures(trials, args.outcome, BASELINE_FIGURES_DIR)
    print("Tracing block switches...")
    plot_block_switch_figures(
        pd.concat([frame for frame in group.process(block_switch_frame)
                   if frame is not None], ignore_index=True),
        BASELINE_FIGURES_DIR)

    example = trials[trials['eid'] == EXAMPLE_EID]
    if len(example):
        # The example session's first recording.
        example = example[example['brain_region']
                          == example['brain_region'].iloc[0]]
        fig = plot_baseline_schematic(example['baseline'].to_numpy(),
                                      example['outcome'].to_numpy(),
                                      args.outcome)
        fig.savefig(BASELINE_FIGURES_DIR / f'{args.outcome}_schematic.svg',
                    dpi=FIGURE_DPI, bbox_inches='tight')
        plt.close(fig)
    print(f"Figures saved to {BASELINE_FIGURES_DIR}")
