"""
Response Encoding Models

Activity in one `config.RESPONSES` window explained by the task variables
defined by that point in the trial. The window is named on the command line:
its entry supplies the event, the measured window, the baseline correction,
the masking chronology and the ANOVA design, its `config.RESPONSE_DROPPED_TERMS`
entry the drop-one labels, and its outputs go under a directory of its own
name. Nothing here compares windows, so a run touches one window's outputs and
no other's. The stimulus models hold `mean_speed` as their movement control:
the mean absolute wheel velocity over the window the run measures, masked as
the photometry measure is, computed at fit time from the stored wheel cut.

Three passes over the biased and ephys sessions. The first prepares each
session's donor frame, the pool the cross-session swap null draws from; the
second fits each session's drop-one OLS models against that pool and returns
its trial-level magnitudes with them, twice over — once as the models saw
them and once with no trial filter applied, which is what the masking
diagnostic counts. The group collects both passes' returns into the population
tables — adding the FDR q-values and the per-mouse pooling — and the third
pass condition-averages the store's peri-event cuts per recording. The
repeated-measures ANOVA and the per-target swap test are computed from those
tables, and every table is written. The plotting step reads the written
tables back and draws the figures; it opens no session file.

Output:
    results/response_encoding/{window}/  — one parquet per result frame, the
                                           per-target swap test and the
                                           repeated-measures ANOVA as CSV, and
                                           config.json, the entry the run used
    figures/response_encoding/{window}/  — contrast_curves/,
                                           event_triggered_averages/,
                                           diagnostics/, models/

Usage:
    python -m scripts.response_encoding stimulus --process  # fit and write every table, draw nothing
    python -m scripts.response_encoding stimulus --plot     # draw from the written tables
    python -m scripts.response_encoding stimulus            # process, then plot
    python -m scripts.response_encoding baseline            # the pre-stimulus window
    python -m scripts.response_encoding stimulus --plot --normalize-eta  # traces scaled per cohort
"""
import argparse
import json
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use('Agg')  # batch figure generation; never open interactive windows
from matplotlib import pyplot as plt

from iblnm.config import (
    CONTRAST_CURVE_UNITS, SESSIONS_FPATH, SESSIONS_H5_DIR,
    RESPONSES_DIR, RESPONSE_FIGURES_DIR, RESPONSE_MAGNITUDE_COLUMNS,
    MASKING_DIAGNOSTIC_GROUP_COLS,
    MASKING_DIAGNOSTIC_STATISTICS,
    RESPONSE_EVENTS, RESPONSES, FIGURE_DPI, RESPONSE_DROPPED_TERMS, TRACE_INSET_TARGETNMS,
    MIN_RESPONSE_TIME, PERSESSION_FDR_GROUP_COLS, PERSESSION_N_RESAMPLES,
    PERSESSION_PVAL_SEED, formula_terms,
)
from iblnm import task
from iblnm.data import (assemble_pvalue_table, DonorFrame, PhotometrySession,
                        PhotometrySessionGroup)
from iblnm.io import _get_default_connection
from iblnm.vis import (
    dropone_term_classes,
    plot_masking_diagnostics,
    plot_mean_response_traces,
    plot_ols_total_r2_violin,
    plot_relative_contrast,
    plot_unique_contribution,
)
from iblnm.analysis import (add_fdr_qvalues, aggregate_conditions,
                            aggregation_keys, band_ylim)


# =========================================================================
# Condition aggregation
# =========================================================================

# Condition keys of the event-triggered averages. No stimulus-side split: the
# traces are grouped by contrast and outcome alone.
TRACE_GROUP_COLS = ['target_NM', 'event', 'contrast', 'feedbackType', 'time']

# Condition keys of the contrast curves, which do split by stimulus side: the
# two panels are the contra and ipsi halves of the curve.
CONTRAST_GROUP_COLS = ['target_NM', 'event', 'side', 'contrast', 'feedbackType']

# The trace keys compared within fiber, for the fiber-centered lines and SEM;
# the rest (target, event, time) are strata.
TRACE_CONDITIONS = ['contrast', 'feedbackType']

# Columns identifying the recording a trace sample came from, carried through
# the long frame so the aggregation can average over fibers.
_TRACE_KEYS = ['eid', 'subject', 'target_NM', 'brain_region', 'hemisphere']

# The unit the event-triggered averages and the contrast ANOVA are taken over:
# one fiber, followed across every session it was recorded in.
FIBER_COLS = ['subject', 'target_NM', 'hemisphere']

# The trial conditions each recording's traces are averaged within, on top of
# whichever keys the figure itself groups on. Finer than any figure's own
# grouping, so a single pass over the store answers all of them: the averages
# stored are the same whichever way they are later combined. Every one is a
# `config.RESPONSE_MAGNITUDE_COLUMNS` column, because the magnitude frame these
# average is narrowed to that schema before it gets here.
TRACE_CELL_FACTORS = ['side', 'feedbackType', 'contrast', 'probabilityLeft',
                      'eid', 'brain_region', 'subject']

# The trace panels' y-axis label once each cohort is divided by its own peak.
NORMALIZED_TRACE_YLABEL = r'Normalized $\Delta F/F$'


def _recording_cells(rec: pd.Series, ps, trials: pd.DataFrame,
                     masking_events: list[str], cell_keys: list[str],
                     correct: bool = True) -> pd.DataFrame:
    """One recording's per-trial traces, reduced to per-condition cells.

    The per-trial samples exist only inside this call: a recording is read,
    corrected, restricted to ``trials`` and reduced before the next one is
    touched, so the pass never holds a cohort's worth of them.

    Parameters
    ----------
    rec : pandas.Series
        Recording row, supplying the ``_TRACE_KEYS`` identity and the region
        whose cut is read.
    ps : PhotometrySession
        Session with ``photometry_responses`` and ``trials`` loaded.
    trials : pandas.DataFrame
        The already-selected trials, one row per recording x event x trial,
        carrying the condition columns the cells are keyed on.
    masking_events : list of str
        The run's ``config.RESPONSES`` entry's masking chronology: the events
        past which a trial's samples are blanked. Empty masks nothing.
    cell_keys : list of str
        Columns the samples are averaged within — the figure's own keys plus
        ``TRACE_CELL_FACTORS``.
    correct : bool
        Apply the response definition's two corrections — mask the samples
        past ``masking_events``, then subtract the ``config.BASELINE_WINDOW``
        baseline — before reducing. False leaves the stored cut as it is.

    Returns
    -------
    pandas.DataFrame
        ``cell_keys`` plus ``value``, the cell's mean, and ``n_trials``, the
        trials behind it. ``time`` is one of ``cell_keys``, so masking shows up as a count that falls across the
        window rather than as a null cell: a trial blanked partway through
        contributes to the samples before its mask and not to those after.
        The join onto ``trials`` is inner, so a trial the selection dropped
        contributes nothing.
    """
    responses = ps.photometry_responses[rec['brain_region']]
    if correct:
        responses = ps.subtract_baseline(
            ps.mask_subsequent_events(responses, masking_events))
    samples = (responses.to_dataframe(name='value').reset_index()
               .astype({'value': 'float32'}))
    keys = trials[trials['eid'] == rec['eid']]
    keys = keys[keys['brain_region'] == rec['brain_region']]
    selected = samples.merge(keys.drop(columns=_TRACE_KEYS),
                             on=['event', 'trial'], how='inner').assign(
        **{key: rec[key] for key in _TRACE_KEYS})
    return (selected.groupby(cell_keys, dropna=False, observed=True)
            .agg(value=('value', 'mean'), n_trials=('value', 'count'))
            .reset_index())


def trace_cells(recordings, trials: pd.DataFrame, masking_events: list[str],
                correct: bool = True,
                group_cols=TRACE_GROUP_COLS) -> pd.DataFrame:
    """Correct, select and condition-average each recording's per-trial traces.

    Each recording is averaged within trial conditions as it is read
    (:func:`_recording_cells`) and only those averages are kept, so what the
    pass holds scales with conditions x recordings rather than with the
    cohort's trials.

    Parameters
    ----------
    recordings : iterable of (pandas.Series, PhotometrySession)
        The recordings to average over, as ``PhotometrySessionGroup`` yields
        them, each session carrying its loaded trials and photometry.
    trials : pandas.DataFrame
        The stored magnitude frame (``config.RESPONSE_MAGNITUDE_COLUMNS``),
        one row per recording x event x trial. It carries the fitted
        selection already, so the traces average the trials the models fit
        without re-deriving one here.
    masking_events : list of str
        The run's ``config.RESPONSES`` entry's masking chronology, so the
        traces are corrected the way the magnitudes were measured.
    correct : bool
        Apply the masking and baseline subtraction (see
        :func:`_recording_cells`). False plots the uncorrected trace.
    group_cols : sequence of str
        Condition keys the means are taken within; ``time`` is one of them, so
        each condition comes back as a trace.

    Returns
    -------
    pandas.DataFrame
        One row per recording x cell: the
        ``aggregation_keys([*group_cols, *TRACE_CELL_FACTORS], FIBER_COLS)``
        keys plus ``value`` (the float32 trial mean) and ``n_trials``.
    """
    cell_keys = aggregation_keys([*group_cols, *TRACE_CELL_FACTORS],
                                 FIBER_COLS)
    return pd.concat([_recording_cells(rec, ps, trials, masking_events,
                                       cell_keys, correct)
                      for rec, ps in recordings], ignore_index=True)


def condition_traces(recordings, trials: pd.DataFrame,
                     masking_events: list[str],
                     correct: bool = True,
                     group_cols=TRACE_GROUP_COLS,
                     center_across=TRACE_CONDITIONS) -> pd.DataFrame:
    """Condition-average the :func:`trace_cells` of a cohort over fibers.

    The cells are weighted by their
    trial counts into one mean per fiber (``FIBER_COLS``: a fiber's sessions
    are pooled over their trials), and the fibers are averaged with equal
    weight. Each fiber's mean over the ``center_across`` conditions is removed
    and the grand mean added back, for both the lines and the SEM
    (Cousineau-Morey), so a fiber with many sessions weighs no more than one
    with few and its offset does not widen the band.

    Parameters
    ----------
    recordings, trials, masking_events, correct, group_cols
        As :func:`trace_cells`.
    center_across : sequence of str
        The ``group_cols`` compared within fiber, which each fiber's mean is
        taken over.

    Returns
    -------
    pandas.DataFrame
        ``group_cols`` plus ``mean``, ``sem`` and ``n`` (fibers), the
        :func:`iblnm.analysis.aggregate_conditions` output shape.
    """
    return aggregate_conditions(
        trace_cells(recordings, trials, masking_events, correct, group_cols),
        'value', group_cols, unit_cols=FIBER_COLS, count_col='n_trials',
        center_across=center_across)


def _cohort_recordings(group, cohort: pd.DataFrame):
    """Yield ``(recording row, session)`` for one cohort, reading each file once.

    A session's stored trials and photometry are loaded when its first
    recording comes up and dropped from the group's session cache once its last
    one has been yielded, so the pass holds one session's signals at a time
    rather than the whole cohort's. A session with no file in the store, and a
    region carrying no stored cut, contribute nothing — the same tolerance the
    modelling pass has, so one unbuilt recording costs its own traces and not
    the cohort's figure.
    """
    for eid, rows in cohort.groupby('eid'):
        session = group._get_session(rows.iloc[0])
        if not session.filepath.exists():
            continue
        session.load_h5(session.filepath, groups=['trials', 'photometry'])
        cuts = getattr(session, 'photometry_responses', {})
        yield from ((rec, session) for _, rec in rows.iterrows()
                    if rec['brain_region'] in cuts)
        group._sessions.pop(eid, None)


def plot_trace_figures(cells: pd.DataFrame, recordings: pd.DataFrame,
                       figures_dir: Path, normalize: bool = False) -> None:
    """Save one event-triggered average figure per cohort, from saved cells.

    Each ``target_NM`` cohort's rows of the trace-cell table are averaged over
    fibers as :func:`condition_traces` does and handed to the drawer. No
    session file is opened: the per-recording cells were computed and saved
    by the processing pass (:func:`trace_cells`).

    Parameters
    ----------
    cells : pandas.DataFrame
        The saved trace-cell table, narrowed to the group's recordings.
    recordings : pandas.DataFrame
        ``group.recordings``; it names the cohorts and their session and
        mouse counts.
    figures_dir : Path
        Output directory for the SVG figures.
    normalize : bool
        Divide each cohort's means and SEMs by that cohort's peak absolute
        mean, taken across all its panels, so every cohort's figure spans the
        same y-range and their time courses can be read side by side. One
        factor per cohort: the traces keep their shape and their error bars
        their relative size, and amplitude is no longer comparable between
        cohorts. The y-limits are then one range for every cohort
        (:func:`band_ylim`), which is why the cohorts' averages are all
        computed before the first figure is drawn. The files are named
        ``{target_NM}_traces_normalized.svg``, beside the unscaled ones, and
        carry no inset, since no cohort is small on this scale.
    """
    cohorts = []
    for target_nm, cohort in recordings.groupby('target_NM'):
        traces = aggregate_conditions(
            cells[cells['target_NM'] == target_nm], 'value', TRACE_GROUP_COLS,
            unit_cols=FIBER_COLS, count_col='n_trials',
            center_across=TRACE_CONDITIONS)
        if normalize:
            peak = traces['mean'].abs().max()
            traces = traces.assign(mean=traces['mean'] / peak,
                                   sem=traces['sem'] / peak)
        cohorts.append((target_nm, cohort, traces))

    suffix, scale_kwargs = '', {}
    if normalize:
        suffix = '_normalized'
        scale_kwargs = {
            'ylim': band_ylim(pd.concat([traces for *_, traces in cohorts])),
            'ylabel': NORMALIZED_TRACE_YLABEL}
    for target_nm, cohort, traces in cohorts:
        fig = plot_mean_response_traces(
            traces, target_nm,
            inset=target_nm in TRACE_INSET_TARGETNMS and not normalize,
            count_label=f"{cohort['eid'].nunique()} sessions, "
                        f"{cohort['subject'].nunique()} mice",
            **scale_kwargs)
        fig.savefig(figures_dir / f'{target_nm}_traces{suffix}.svg',
                    dpi=FIGURE_DPI, bbox_inches='tight')
        plt.close(fig)


# =========================================================================
# Response magnitude plotting
# =========================================================================

def print_response_summary(df_responses):
    """Print a summary of the response magnitudes DataFrame."""
    n_sessions = df_responses['eid'].nunique()
    n_subjects = df_responses['subject'].nunique()

    print(f"\n{len(df_responses)} rows, {n_sessions} sessions, {n_subjects} subjects")
    print("\nTrials per target-NM:")
    summary = (
        df_responses[df_responses['event'] == RESPONSE_EVENTS[0]]
        .groupby('target_NM')
        .agg(
            n_subjects=('subject', 'nunique'),
            n_sessions=('eid', 'nunique'),
            n_trials=('trial', 'count'),
        )
    )
    print(summary.to_string())


def plot_response_figures(magnitudes, figures_dir, response_col='response',
                          units=CONTRAST_CURVE_UNITS):
    """Plot response magnitude by contrast x feedback x stimulus side.

    Produces one figure per (target_NM, event) and averaging unit, named
    ``{target_NM}_{event}_{response_col}_{unit}.svg``. The aggregation happens
    here — ``vis`` receives means and SEMs and draws them as given.

    Parameters
    ----------
    magnitudes : pandas.DataFrame
        The stored magnitude frame
        (``config.RESPONSE_MAGNITUDE_COLUMNS``); its rows are the trials
        drawn.
    figures_dir : Path
        Output directory for SVG files.
    response_col : str
        Column name for the response magnitude, also the window label.
    units : dict
        Unit name -> ``aggregate_conditions`` ``unit_cols``, one figure each
        (``config.CONTRAST_CURVE_UNITS``).
    """
    for unit, unit_cols in units.items():
        cells = aggregate_conditions(magnitudes, response_col,
                                     CONTRAST_GROUP_COLS, unit_cols=unit_cols)
        # One y-range per event, shared by every target's figure.
        ylims = {event: band_ylim(event_cells)
                 for event, event_cells in cells.groupby('event')}
        for (target_nm, event), df_group in magnitudes.groupby(['target_NM',
                                                                'event']):
            if df_group['subject'].nunique() < 2:
                continue
            agg_df = cells[(cells['target_NM'] == target_nm)
                           & (cells['event'] == event)]
            event_label = event.replace('_times', '')
            fig = plot_relative_contrast(
                agg_df, target_nm,
                f'{target_nm} response at {event_label}\n'
                f"{df_group['eid'].nunique()} sessions, "
                f"{df_group['subject'].nunique()} mice; "
                f'mean ± SEM over {unit}',
                ylim=ylims[event])
            fname = f'{target_nm}_{event_label}_{response_col}_{unit}.svg'
            fig.savefig(figures_dir / fname, dpi=FIGURE_DPI,
                        bbox_inches='tight')
            plt.close(fig)


# =========================================================================
# Per-recording OLS drop-one
# =========================================================================

# The trial exclusions this analysis applies, held in one dict so the rows the
# models are fitted on and the rows the stored magnitude table carries cannot
# drift apart: the fitting loop takes it per fiber x event and the link function
# re-applies it without one to read the session-wide view back.
# Every predictor the models read must be usable on every trial that survives,
# donor and focal alike: a trial carrying a blank or an unloggable value is one
# patsy would drop from the design behind the fit's back, leaving the row count
# the adjusted R-squared is charged against wrong and, once a donor column is
# swapped into it, a NaN in the least-squares design. `code_predictors` codes
# `side`, `choice_side` and `reward` through `np.where`, so a blank
# `stim_side` or `feedbackType` would come out as the opposite level rather
# than as a blank — the completeness entry is the only place that can catch
# those. `iti` is blank on a session's first trial, which has no previous
# feedback. The response-time bound is what a completeness entry cannot say in
# turn: a response time at or below zero is present but has no log.
MODEL_TRIAL_CRITERIA = {
    'exclude_nogo': True,
    'min_response_time': MIN_RESPONSE_TIME,
    'complete': ['contrast', 'stim_side', 'feedbackType', 'choice', 'iti'],
    'bounds': {'response_time': ('>', 0)},
}


def prepare_donor(ps, criteria: dict = MODEL_TRIAL_CRITERIA) -> DonorFrame:
    """First pass: prepare one session's contribution to the swap null.

    :func:`fit_session`'s measurement sequence with the photometry left out
    and the response-completeness criterion switched off — a donor contributes
    a regressor column and a trial order, never a response. So the surviving
    trials are one frame per session rather than one per fiber x event, and it
    is typically longer than the focal frames it donates to;
    :func:`iblnm.analysis.permutation_null_likelihood_ratio` reads its first trials of
    the focal frame's count and skips a donor holding fewer.

    The frame is coded relative to the session's first fiber's hemisphere,
    because ``side`` and ``choice_side`` are defined only once a hemisphere is
    named. Which one it is does not matter downstream: the other negates both
    columns and every interaction they enter, which spans the same design
    space and so leaves R² unchanged.

    Trial order is preserved, which is the whole point of the swap — the
    donor's regressor keeps its own serial structure while losing any
    relationship to the focal session's responses.

    Parameters
    ----------
    ps : PhotometrySession
        The session to prepare.
    criteria : dict
        `PhotometrySession.filter_trials` keyword arguments selecting the
        donor's trials; the focal fits' criteria without the wheel-speed
        control. Defaults to ``MODEL_TRIAL_CRITERIA``.

    Returns
    -------
    DonorFrame
        This session's identity and its coded trial frame, carrying every
        `config.PERSESSION_REGRESSORS` column. Plain data holding no reference
        to a group, for :meth:`PhotometrySessionGroup.collect_donor_frames` to
        key by eid.
    """
    ps.load_trials()
    ps.extract_trial_timings()
    ps.filter_trials(**criteria)
    hemisphere = next(iter(ps.hemisphere), None)
    frame = PhotometrySession.code_predictors(
        task.add_relative_contrast(ps.trials.assign(hemisphere=hemisphere)))
    return DonorFrame(ps.eid, ps.subject, tuple(ps.target_NM), frame)


def _join_trials(magnitudes: pd.DataFrame,
                 trials: pd.DataFrame) -> pd.DataFrame:
    """Put one session's trial-level columns beside its response magnitudes.

    The measurement frame is one row per fiber x event x trial and the trials
    table one row per trial, so this is an inner join on ``trial``: whichever
    trials the table carries are the rows that come back, which is how the
    trial mask reaches the magnitudes. ``hemisphere`` rides in on the
    magnitudes, one entry per fiber, so ``side`` and ``choice_side`` come out
    relative to the fiber that measured the row.

    Parameters
    ----------
    magnitudes : pandas.DataFrame
        `iblnm.data._RECORDING_MAGNITUDE_COLUMNS`, masked or not.
    trials : pandas.DataFrame
        The trials table, masked or not.

    Returns
    -------
    pandas.DataFrame
        The join plus the three columns
        :func:`iblnm.task.add_relative_contrast` derives.
    """
    return task.add_relative_contrast(magnitudes.merge(trials, on='trial'))


def fit_session(ps, entry: dict, dropped_terms: dict, donors: dict,
                criteria: dict = MODEL_TRIAL_CRITERIA,
                ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Second pass: fit one session's drop-one models against the donor pool.

    Sequences the loading and the measurement the fit reads — the trials with
    their timings, the ``mean_speed`` control onto the trials table when a
    formula holds it (the mean absolute wheel velocity over the entry's
    ``window``, masked at its ``masking_events``), and every
    fiber's magnitude at the entry's one event — then fits, then re-applies
    ``criteria``, plus the control required present if held, with no
    fiber or event named so the
    magnitudes read back span every recording the session holds rather than the
    last combination the loop happened to mask.

    Parameters
    ----------
    ps : PhotometrySession
        The session to fit.
    entry : dict
        The run's ``config.RESPONSES`` entry: the event measured, the window
        averaged into a magnitude, whether the pre-event baseline is
        subtracted, and the events past which a trial's samples are blanked.
    dropped_terms : dict
        Drop-one label -> (reference formula, terms reduced out of it), the
        window's ``config.RESPONSE_DROPPED_TERMS`` entry.
    donors : dict
        The whole pass's donor pool, keyed by eid; the session narrows it to
        the sessions its ``donor_scope`` admits.
    criteria : dict
        `PhotometrySession.filter_trials` keyword arguments selecting the
        trials fitted, ``complete`` extended here with ``mean_speed`` when a
        formula holds it.
        Defaults to ``MODEL_TRIAL_CRITERIA``.

    Returns
    -------
    magnitudes : pandas.DataFrame
        The filtered magnitude view with its trials joined on and coded
        relative to each recording's hemisphere — one row per recording x event
        x trial, carrying the rows the models were fitted on.
    fits : pandas.DataFrame
        This session's rows of the population OLS table.
    unfiltered : pandas.DataFrame
        The same frame with no mask applied, for
        :func:`compute_masking_diagnostics`. Read before any mask exists,
        because the trials whose response window was masked end to end carry
        no magnitude, are dropped by the completeness criterion every fit
        applies, and are the ones the diagnostic exists to count.
    """
    ps.load_trials()
    ps.extract_trial_timings()
    holds_speed = any('mean_speed' in formula_terms(formula)
                      for formula, _ in dropped_terms.values())
    if holds_speed:
        # The movement control: mean |wheel velocity| over the window the
        # photometry is measured in, masked as that measure is. Joined before
        # any trial filter, since the masking aligns to the trials by position.
        ps.load_responses('wheel')
        ps.add_trial_columns(
            ps.window_mean_speed(entry['window'], entry['masking_events']),
            name='mean_speed')
    ps.load_responses('photometry')
    # The entry's window, masking chronology and baseline rule are defined for
    # its own event, so only that event is measured: applying them to the other
    # cut event produces values no table or figure of the run should carry.
    ps.extract_response_magnitudes(
        entry['window'], entry['masking_events'], entry['baseline_correct'],
        events=[entry['event']])
    unfiltered = _join_trials(ps.masking_diagnostics(), ps.trials)
    # Required here rather than in the shared criteria, which the donors read:
    # a donor frame never carries the control.
    if holds_speed:
        criteria = {**criteria,
                    'complete': [*criteria['complete'], 'mean_speed']}
    fits = ps.fit_responses(dropped_terms, donors, **criteria)
    ps.filter_trials(**criteria)
    magnitudes = _join_trials(ps.response_magnitudes, ps.trials)
    return magnitudes, fits, unfiltered


def compute_masking_diagnostics(
    magnitudes: pd.DataFrame,
    window: tuple[float, float],
    group_cols: list[str] = MASKING_DIAGNOSTIC_GROUP_COLS,
) -> pd.DataFrame:
    """How much of the response window the event masking removed, per cell.

    Masking removes the samples following the next event, so it takes away
    more of the window on fast trials — and fast trials are more frequent at
    high contrast. That makes every contrast-dependent result partly a
    statement about which trials still had a window to average, which is what
    this frame reports.

    The trials are counted as they are handed in, with no selection of their
    own: the frame to pass is the unfiltered one
    (:meth:`PhotometrySession.masking_diagnostics`), because the trials whose
    window was masked end to end carry no magnitude, are dropped by every fit,
    and are the ones this frame exists to count.

    Parameters
    ----------
    magnitudes : pandas.DataFrame
        The uncoded merged magnitude frame
        (``config.RESPONSE_MAGNITUDE_COLUMNS``) with no trial mask applied,
        carrying ``masked_fraction`` beside the ``contrast``/``feedbackType``/
        ``reaction_time`` the cells are keyed and counted on.
    window : tuple of float
        The run's ``config.RESPONSES`` window, in seconds relative to the
        event, that ``masked_fraction`` was measured over. Only
        ``pct_move_in_window`` reads it; the fractions were computed upstream.
    group_cols : sequence of str
        Cell keys. One output row per observed combination.

    Returns
    -------
    pandas.DataFrame
        The cell keys in ``group_cols``, then
        ``config.MASKING_DIAGNOSTIC_STATISTICS``: the trial count,
        the mean masked fraction, and the percentage of trials with any
        masking, with the window masked end to end, and with first movement
        inside the window. A trial with no ``reaction_time`` counts as one
        whose movement was not in the window.
    """
    trials = magnitudes.assign(
        any_masked=magnitudes['masked_fraction'] > 0,
        fully_masked=magnitudes['masked_fraction'] == 1,
        move_in_window=magnitudes['reaction_time'].between(*window),
    )
    cells = aggregate_conditions(trials, 'masked_fraction', group_cols)
    diagnostics = cells[group_cols].assign(
        n_trials=cells['n'], masked_fraction_mean=cells['mean'])
    for source, column in (('any_masked', 'pct_any_masked'),
                           ('fully_masked', 'pct_fully_masked'),
                           ('move_in_window', 'pct_move_in_window')):
        proportions = aggregate_conditions(trials, source, group_cols)
        diagnostics = diagnostics.merge(
            proportions[group_cols + ['mean']].rename(
                columns={'mean': column}), on=group_cols)
        diagnostics[column] *= 100
    return diagnostics[list(group_cols) + MASKING_DIAGNOSTIC_STATISTICS]


def plot_masking_figures(diagnostics: pd.DataFrame, figures_dir) -> None:
    """Save one masking diagnostics figure per (target_NM, event).

    Parameters
    ----------
    diagnostics : pandas.DataFrame
        The cell frame from :func:`compute_masking_diagnostics`.
    figures_dir : Path
        Output directory for SVG files.
    """
    for (target_nm, event), cells in diagnostics.groupby(['target_NM',
                                                          'event']):
        fig = plot_masking_diagnostics(cells, target_nm, event)
        fname = f"{target_nm}_{event.replace('_times', '')}_masking.svg"
        fig.savefig(figures_dir / fname, dpi=FIGURE_DPI, bbox_inches='tight')
        plt.close(fig)


# One per-target test per target × window × label. `baseline` and `stimulus`
# share an event, so the window is what keeps their tests apart; the event
# rides along because the figures lay their panels out by it.
PVALUE_CELL_KEYS = ['target_NM', 'window', 'event', 'predictor']


def target_pvalue_table(ols: pd.DataFrame) -> pd.DataFrame:
    """Pool the per-recording fits into the per-target permutation test.

    Derived from the per-recording null vectors, so it costs a bootstrap
    rather than a refit. Each mouse enters the pooled value with a random-effects
    weight, so the test asks whether the target's mice encode the term.

    Parameters
    ----------
    ols : pandas.DataFrame
        The merged per-recording OLS frame (``config.OLS_PERSESSION_COLUMNS``)
        plus ``window``, the ``config.RESPONSES`` entry it was fitted on,
        carrying each ``likelihood_ratio`` beside its ``null`` vector.

    Returns
    -------
    pandas.DataFrame
        One row per ``PVALUE_CELL_KEYS`` cell, then the statistics,
        ``q_value`` corrected within each ``config.PERSESSION_FDR_GROUP_COLS``
        family: one target × window × term class, the terms one figure shows.
    """
    return add_fdr_qvalues(
        assemble_pvalue_table(ols, cell_keys=PVALUE_CELL_KEYS,
                              n_bootstrap=PERSESSION_N_RESAMPLES,
                              random_state=PERSESSION_PVAL_SEED),
        group_cols=PERSESSION_FDR_GROUP_COLS)


def dropone_ylim(results: pd.DataFrame, terms: list[str],
                 margin: float = 0.05) -> tuple[float, float] | None:
    """Y-limits spanning one term class's per-session ΔR² above null, padded
    by ``margin``.

    Every figure of a class carries this range, so a term contributing nothing
    reads as nothing instead of being autoscaled to fill its own panel. The
    padding, a fraction of the values' span, keeps the extreme marks off the
    spines. A class with no values, or one value repeated, has no range to
    share and returns None, leaving the panels to autoscale.

    Parameters
    ----------
    results : pandas.DataFrame
        The merged per-recording OLS frame; ``predictor`` and
        ``delta_r2_above_null`` are the columns read. The pooled marker and
        its interval lie within the range of the recordings they pool, so
        this range covers them too.
    terms : list of str
        The class's drop-one labels — a ``vis.dropone_term_classes`` entry.
    margin : float
        Padding at each end, as a fraction of the span.

    Returns
    -------
    tuple[float, float] or None
    """
    values = results.loc[results['predictor'].isin(terms),
                         'delta_r2_above_null']
    low, high = (values.min(), values.max()) if len(values) else (0.0, 0.0)
    if low == high:
        return None
    pad = margin * (high - low)
    return low - pad, high + pad


def plot_model_figures(results: pd.DataFrame,
                       target_pvalues: pd.DataFrame,
                       figures_dir,
                       dropped_terms: dict[str, tuple[str, list[str]]]
                       ) -> None:
    """Save two drop-one ΔR²-above-null figures per target-NM, plus the
    full-model R².

    Each target-NM in ``results`` gets one figure per
    ``vis.dropone_term_classes`` entry, ``{target_NM}_main.svg`` and
    ``{target_NM}_interaction.svg``, the class's labels along the x-axis so
    that target's terms read against each other. Each figure's y-limits come
    from that target's rows of that class alone: main-effect ΔR² runs an order
    of magnitude above interaction ΔR², and a scale set by whichever target has
    the largest ΔR² would flatten the rest. The full-model R² figure has no
    predictor axis and is written once.

    Parameters
    ----------
    results : pandas.DataFrame
        The merged per-recording OLS frame
        (``config.OLS_PERSESSION_COLUMNS``), one row per recording x event x
        dropped predictor.
    target_pvalues : pandas.DataFrame
        The per-target table (``target_pvalue_table``), whose pooled ΔR²,
        interval and ``q_value`` each label's marker draws.
    figures_dir : Path
        Output directory for the SVG figures.
    dropped_terms : dict[str, tuple[str, list[str]]]
        The label table ``results`` was fitted with, a
        ``config.RESPONSE_DROPPED_TERMS`` entry.
    """
    # A window testing no interaction (the baseline) draws no empty figure.
    term_classes = {term_class: terms for term_class, terms
                    in dropone_term_classes(dropped_terms).items() if terms}
    by_target = results.groupby('target_NM')
    for target_nm, target_rows in by_target:
        for term_class, terms in term_classes.items():
            fig = plot_unique_contribution(
                results, target_nm=target_nm, terms=terms,
                target_pvalues=target_pvalues,
                ylim=dropone_ylim(target_rows, terms))
            fig.savefig(figures_dir / f'{target_nm}_{term_class}.svg',
                        dpi=FIGURE_DPI, bbox_inches='tight')
            plt.close(fig)

    # The last label's reference is the window's full model: interactions are
    # listed last, and a window without one has a single model.
    fig = plot_ols_total_r2_violin(results, 'Per-session full-model R²',
                                   list(dropped_terms)[-1])
    fig.savefig(figures_dir / 'response_ols_models_total_r2.svg',
                dpi=FIGURE_DPI, bbox_inches='tight')
    plt.close(fig)
    print(f"  {len(term_classes) * len(by_target)} per-target "
          "drop-one figures and the full-model R² figure saved")


# The frames --process writes and --plot reads back, each under the name the
# plotting steps take it by. The names are relative: a run writes them inside
# its own window's directory, which is chosen from the CLI at run time.
RESULT_FPATHS = {
    'magnitudes': 'response_magnitudes.parquet',
    'ols': 'ols_models.parquet',
    # Cached like the rest, because the frame it is reduced from is the
    # unfiltered one only the fitting pass holds.
    'masking_diagnostics': 'masking_diagnostics.parquet',
    # The per-recording condition means behind the event-triggered averages,
    # so drawing them opens no session file.
    'trace_cells': 'trace_cells.parquet',
}

# The per-target swap test, written by --process and read by --plot.
TARGET_PVALUES_FNAME = 'ols_models_target.csv'


def output_dirs(window: str) -> tuple[Path, dict[str, Path]]:
    """Create this window's results and figure directories, and return them.

    A run touches one window's outputs and nothing else, so every path it
    writes hangs off ``{window}``: the tables under ``RESPONSES_DIR`` and the
    four figure sets under ``RESPONSE_FIGURES_DIR``.

    Parameters
    ----------
    window : str
        A ``config.RESPONSES`` key.

    Returns
    -------
    data_dir : Path
        Where this window's tables and its run config are written.
    fig_dirs : dict[str, Path]
        Figure set name to directory.
    """
    data_dir = RESPONSES_DIR / window
    fig_dirs = {name: RESPONSE_FIGURES_DIR / window / name
                for name in ('contrast_curves', 'diagnostics',
                             'event_triggered_averages', 'models')}
    for directory in (data_dir, *fig_dirs.values()):
        directory.mkdir(parents=True, exist_ok=True)
    return data_dir, fig_dirs


def result_paths(data_dir: Path) -> dict[str, Path]:
    """``RESULT_FPATHS`` resolved inside one window's results directory."""
    return {name: data_dir / fname for name, fname in RESULT_FPATHS.items()}


def write_run_config(entry: dict, data_dir: Path) -> Path:
    """Write the ``config.RESPONSES`` entry this run used beside its tables.

    The entry is the whole analysis definition — event, window, baseline
    correction, masking chronology, ANOVA design and cell floors — so the
    tables in the directory are readable without knowing which revision of
    ``config.py`` produced them. The window tuple serializes as a list.

    Returns
    -------
    Path
        The written ``config.json``.
    """
    path = data_dir / 'config.json'
    path.write_text(json.dumps(entry, indent=2))
    return path


def read_result_frames(group, paths: dict) -> dict[str, pd.DataFrame]:
    """Read the cached result frames, each narrowed to the group's recordings.

    The ``--plot`` step's whole data step: an earlier ``--process`` run wrote
    these files over whatever sessions it analysed, and this run's own filters
    decide which of those rows are in scope.
    :meth:`PhotometrySessionGroup.filter_to_recordings` does the narrowing at
    whichever grain each frame is keyed on.

    Parameters
    ----------
    group : PhotometrySessionGroup
        Already filtered and deduplicated; only its recordings are read.
    paths : dict[str, pathlib.Path]
        Frame name to parquet path. Defaults to ``RESULT_FPATHS``, every file
        ``--process`` writes.

    Returns
    -------
    dict[str, pandas.DataFrame]
        One narrowed frame per entry in ``paths``, under the same names.
    """
    return {name: group.filter_to_recordings(pd.read_parquet(path))
            for name, path in paths.items()}


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument('window', choices=list(RESPONSES),
                        help='the config.RESPONSES entry to analyse: its '
                             'event, window, baseline correction, masking and '
                             'ANOVA design. Its outputs go under a directory '
                             'of the same name')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--process', action='store_true',
                      help='fit the per-session models and write every '
                           'result table; draw nothing')
    mode.add_argument('--plot', action='store_true',
                      help='read the saved result tables and draw every '
                           'figure; fit and compute nothing. With neither '
                           'flag, process and then plot')
    parser.add_argument('--normalize-eta', action='store_true',
                        help='divide each target-NM cohort\'s event-triggered '
                             'averages by that cohort\'s peak absolute mean, '
                             'so the cohorts share a y-range; figures only, '
                             'written beside the unscaled ones as '
                             '{target_NM}_traces_normalized.svg')
    args = parser.parse_args(argv)
    if not (args.process or args.plot):
        args.process = args.plot = True
    return args


if __name__ == '__main__':
    args = parse_args()

    # The run's whole analysis definition, and the directories it writes to.
    # Nothing compares windows, so this run touches one window's outputs and
    # no other's.
    entry = RESPONSES[args.window]
    dropped_terms = RESPONSE_DROPPED_TERMS[args.window]
    data_dir, fig_dirs = output_dirs(args.window)
    paths = result_paths(data_dir)
    target_pvalues_path = data_dir / TARGET_PVALUES_FNAME
    print(f"Response window {args.window!r}: {entry}")

    # =====================================================================
    # Load sessions and create group
    # =====================================================================
    print(f"Loading sessions from {SESSIONS_FPATH}")
    df = pd.read_parquet(SESSIONS_FPATH)

    one = _get_default_connection()
    group = PhotometrySessionGroup.from_catalog(df, one=one, h5_dir=SESSIONS_H5_DIR)
    group.filter_sessions(
        session_types=('biased', 'ephys')
    )
    print(f"  Deduplicated ({len(group.duplicate_log)} true-duplicate groups resolved)")
    recordings = group.recordings
    print(f"  Recordings (session x region): {len(recordings)}")
    print(f"  Sessions: {recordings['eid'].nunique()}, "
          f"mice: {recordings['subject'].nunique()}")
    print("  Recordings per target-NM:")
    print(recordings['target_NM'].value_counts().to_string())

    if args.process:
        # =================================================================
        # --process: fit, measure and write every result table
        # =================================================================
        # The entry describes the tables, so only the run writing them
        # writes it beside them.
        print(f"  Run config saved to {write_run_config(entry, data_dir)}")

        # --- Pass 1: the donor pool the swap null draws from ---
        # One prepared frame per session, held in memory and never written.
        # Both passes run at the default `workers=1`: `process` pickles its
        # kwargs once per session, so a parallel pass would serialize the whole
        # pool once for every session in it.
        print("\nPreparing donor frames...")
        donors = group.collect_donor_frames(group.process(prepare_donor))
        print(f"  Donor frames: {len(donors)}")

        # --- Pass 2: each session's drop-one fits, scored against that pool ---
        print("Fitting per-session drop-one OLS models...")
        returns = [frames for frames in
                   group.process(fit_session, entry=entry,
                                 dropped_terms=dropped_terms,
                                 donors=donors)
                   if frames is not None]

        magnitudes = (pd.concat([frames[0] for frames in returns],
                                ignore_index=True) if returns
                      else pd.DataFrame(columns=RESPONSE_MAGNITUDE_COLUMNS))
        if len(magnitudes) == 0:
            print(f"No response magnitudes: all {len(group.sessions)} "
                  "sessions returned nothing. Check the logged errors.")
            raise SystemExit(1)
        magnitudes = magnitudes[RESPONSE_MAGNITUDE_COLUMNS]

        ols = group.collect_fits([frames[1] for frames in returns])

        magnitudes.to_parquet(paths['magnitudes'], index=False)
        ols.to_parquet(paths['ols'], index=False)
        print(f"Saved response magnitudes to {paths['magnitudes']}")
        print(f"Saved per-recording OLS results to {paths['ols']}")

        # --- Masking diagnostics: how much window each trial type kept ---
        # From the third frame, the one no mask was applied to: the trials the
        # models never saw are the ones this counts, so it is computed here
        # rather than from the stored table, and cached for --plot.
        print("\nComputing masking diagnostics...")
        unfiltered = pd.concat([frames[2] for frames in returns],
                               ignore_index=True)
        diagnostics = compute_masking_diagnostics(unfiltered, entry['window'])
        diagnostics.to_parquet(paths['masking_diagnostics'], index=False)
        # The same statistics at cohort grain, small enough to read in the log.
        print(compute_masking_diagnostics(
            unfiltered, entry['window'],
            group_cols=['target_NM', 'event']).to_string(index=False))
        print("Saved masking diagnostics to "
              f"{paths['masking_diagnostics']}")

        # --- Trace cells: the event-triggered averages' per-recording means ---
        # One read of the store's cuts, corrected as the magnitudes were
        # measured and restricted to the fitted trials.
        print("\nCondition-averaging the stored traces...")
        cells = trace_cells(_cohort_recordings(group, group.recordings),
                            magnitudes, entry['masking_events'])
        cells.to_parquet(paths['trace_cells'], index=False)
        print(f"Saved trace cells to {paths['trace_cells']}")

        # --- Repeated-measures ANOVA on fiber means ---
        print("\nRunning repeated-measures ANOVA on fiber means...")
        print(f"  Factors (level filter, [] keeps all): {entry['ANOVA']}")
        print(f"  Trials kept: {entry['ANOVA_trials']}")
        anova_results = group.response_anovaRM_fit(
            magnitudes, entry['ANOVA'], min_trials=entry['min_trials'],
            min_subjects=entry['min_subjects'],
            trial_filter=entry['ANOVA_trials'], unit_cols=FIBER_COLS)
        if anova_results:
            all_tables = []
            for (tnm, ev), table in anova_results.items():
                print(f"\n  {tnm} x {ev} "
                      f"({table['n_subjects'].iloc[0]} fibers, "
                      f"{table['n_subjects_dropped'].iloc[0]} incomplete "
                      f"and dropped):")
                for _, row in table.iterrows():
                    sig = '*' if row['Pr(>F)'] < 0.05 else ''
                    print(f"    {row['Source']:40s} F={row['F']:.3f}  "
                          f"p={row['Pr(>F)']:.4f} {sig}")
                tagged = table.copy()
                tagged.insert(0, 'target_NM', tnm)
                tagged.insert(1, 'event', ev)
                all_tables.append(tagged)
            anova_df = pd.concat(all_tables, ignore_index=True)
            anova_path = data_dir / 'anova_subject_means.csv'
            anova_df.to_csv(anova_path, index=False)
            print(f"\n  ANOVA results saved to {anova_path}")
        else:
            print("  No groups with sufficient data for ANOVA.")

        # --- Per-target drop-one swap test, a bootstrap over the nulls ---
        print("\nRunning the per-target drop-one swap test...")
        target_pvalues = target_pvalue_table(ols.assign(window=args.window))
        target_pvalues.to_csv(target_pvalues_path, index=False)
        print(f"  Per-target p-values saved to {target_pvalues_path}")

    if args.plot:
        # =================================================================
        # --plot: read the saved tables and draw every figure
        # =================================================================
        for fpath in [*paths.values(), target_pvalues_path]:
            if not fpath.exists():
                print(f"Error: {fpath} not found. Run "
                      f"`python -m scripts.response_encoding {args.window} "
                      "--process` first.")
                raise SystemExit(1)
        frames = read_result_frames(group, paths)
        target_pvalues = pd.read_csv(target_pvalues_path)

        print_response_summary(frames['magnitudes'])
        print("\nGenerating response magnitude plots...")
        plot_response_figures(frames['magnitudes'],
                              fig_dirs['contrast_curves'])
        print("Response magnitude figures saved to "
              f"{fig_dirs['contrast_curves']}")

        print("\nGenerating event-triggered averages...")
        plot_trace_figures(frames['trace_cells'], group.recordings,
                           fig_dirs['event_triggered_averages'],
                           normalize=args.normalize_eta)
        print("Event-triggered averages saved to "
              f"{fig_dirs['event_triggered_averages']}")

        print("\nGenerating masking diagnostic figures...")
        plot_masking_figures(frames['masking_diagnostics'],
                             fig_dirs['diagnostics'])
        print(f"Masking diagnostic figures saved to {fig_dirs['diagnostics']}")

        print("\nGenerating per-session OLS drop-one figure...")
        plot_model_figures(frames['ols'], target_pvalues, fig_dirs['models'],
                           dropped_terms)
        print(f"Per-session OLS figures saved to {fig_dirs['models']}")
