"""
Response Analysis Pipeline

One `config.RESPONSES` window per invocation, named on the command line: the
entry supplies the event, the measured window, the baseline correction, the
masking chronology and the ANOVA design, and its outputs go under a directory
of its own name. Nothing here compares windows, so a run touches one window's
outputs and no other's.

Three passes over the biased and ephys sessions. The first prepares each
session's donor frame, the pool the cross-session swap null draws from; the
second fits each session's drop-one OLS models against that pool and returns
its trial-level magnitudes with them, twice over — once as the models saw
them and once with no trial filter applied, which is what the masking
diagnostic counts. The group collects both passes' returns into the population
tables — adding the FDR q-values and the per-mouse pooling — and caches every
frame. The plotting pass reads those frames, condition-averages the store's
peri-event cuts, and draws the figures.

Output:
    results/responses/{window}/    — one parquet per result frame, the
                                     repeated-measures ANOVA table as CSV, and
                                     config.json, the entry the run used
    figures/responses/{window}/    — contrast_curves/, event_triggered_averages/,
                                     diagnostics/, persession/

Usage:
    python scripts/responses.py stimulus              # plot from existing parquet files
    python scripts/responses.py stimulus --reprocess  # re-extract + re-fit, then plot
    python scripts/responses.py baseline --reprocess  # the pre-stimulus window
    python scripts/responses.py stimulus --normalize-eta  # traces scaled per cohort
"""
import argparse
import json
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use('Agg')  # batch figure generation; never open interactive windows
from matplotlib import pyplot as plt

from iblnm.config import (
    SESSIONS_FPATH, SESSIONS_H5_DIR,
    RESPONSES_DIR, RESPONSE_FIGURES_DIR, RESPONSE_MAGNITUDE_COLUMNS,
    MASKING_DIAGNOSTIC_GROUP_COLS,
    MASKING_DIAGNOSTIC_STATISTICS,
    RESPONSE_EVENTS, RESPONSES, FIGURE_DPI, RESPONSE_MODEL_FORMULA,
    RESPONSE_DROPPED_TERMS, TRACE_INSET_TARGETNMS,
    MIN_RESPONSE_TIME, PERSESSION_FDR_GROUP_COLS, PERSESSION_PVAL_SEED,
)
from iblnm import task
from iblnm.data import (assemble_pvalue_table, DonorFrame, PhotometrySession,
                        PhotometrySessionGroup)
from iblnm.io import _get_default_connection
from iblnm.vis import (
    DROPONE_TERM_CLASSES,
    plot_masking_diagnostics,
    plot_mean_response_traces,
    plot_relative_contrast,
    plot_ols_dropone,
    plot_ols_dropone_pooled,
    plot_ols_dropone_subject,
    plot_ols_dropone_target,
    plot_ols_dropone_target_pooled,
    plot_ols_dropone_target_subject,
    plot_ols_dropone_target_violin,
    plot_ols_dropone_violin,
    plot_ols_total_r2,
    plot_ols_total_r2_pooled,
    plot_ols_total_r2_subject,
    plot_ols_total_r2_violin,
)
from iblnm.analysis import add_fdr_qvalues, aggregate_conditions


# =========================================================================
# Condition aggregation
# =========================================================================

# The spec's three aggregation modes as `analysis.aggregate_conditions`
# arguments: what each mean is taken over, and whether the between-subject
# offset is removed first. `pool` weights trials, `subject` weights mice, and
# `subject_centered` weights recordings with each subject's offset removed.
AGGREGATION_MODES = {
    'pool': {'unit_cols': None, 'center_by': None},
    'subject': {'unit_cols': ['subject'], 'center_by': None},
    'subject_centered': {'unit_cols': ['eid', 'brain_region'],
                         'center_by': 'subject'},
}

# Condition keys of the event-triggered averages. No stimulus-side split: the
# traces are grouped by contrast and outcome alone.
TRACE_GROUP_COLS = ['target_NM', 'event', 'contrast', 'feedbackType', 'time']

# Condition keys of the contrast curves, which do split by stimulus side: the
# two panels are the contra and ipsi halves of the curve.
CONTRAST_GROUP_COLS = ['target_NM', 'event', 'side', 'contrast', 'feedbackType']

# Columns identifying the recording a trace sample came from, carried through
# the long frame so the aggregation can average over recordings or subjects.
_TRACE_KEYS = ['eid', 'subject', 'target_NM', 'brain_region']

# The trial conditions each recording's traces are averaged within, on top of
# whichever keys the figure itself groups on. Finer than any figure's own
# grouping, so a single pass over the store answers all of them: the averages
# stored are the same whichever way they are later combined. Every one is a
# `config.RESPONSE_MAGNITUDE_COLUMNS` column, because the magnitude frame these
# average is narrowed to that schema before it gets here.
TRACE_CELL_FACTORS = ['side', 'feedbackType', 'contrast', 'probabilityLeft',
                      'eid', 'brain_region', 'subject']

# A `<column>_bin` trials column is that column cut into within-session
# terciles, labelled low to high.
TERCILE_LABELS = ('low', 'mid', 'high')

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
        ``cell_keys`` plus ``value``, the cell's mean, ``n_trials``, the trials
        behind it, and ``sumsq``, their sum of squared values. ``time`` is one
        of ``cell_keys``, so masking shows up as a count that falls across the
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
    return (selected.assign(sumsq=selected['value'] ** 2)
            .groupby(cell_keys, dropna=False, observed=True)
            .agg(value=('value', 'mean'), n_trials=('value', 'count'),
                 sumsq=('sumsq', 'sum'))
            .reset_index())


def condition_traces(recordings, trials: pd.DataFrame,
                     masking_events: list[str],
                     mode: str = 'subject_centered', correct: bool = True,
                     group_cols=TRACE_GROUP_COLS) -> pd.DataFrame:
    """Correct, select and condition-average per-trial traces.

    The plotting pass's whole computation. Each recording is averaged within
    trial conditions as it is read (:func:`_recording_cells`) and only those
    averages are kept, so what the pass holds scales with conditions x
    recordings rather than with the cohort's trials.

    What is stored does not depend on ``mode``: the cells are always cut at
    ``TRACE_CELL_FACTORS``, finer than any figure's own grouping, and each
    carries the trials behind it. Only their combination differs — pooling
    weights every recording's cells by those counts, and the two unit modes
    weight them into a unit mean before averaging units equally. Both give
    the answer the per-trial reduction gave.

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
    mode : {'pool', 'subject', 'subject_centered'}
        Averaging unit, via ``AGGREGATION_MODES``.
    correct : bool
        Apply the masking and baseline subtraction (see
        :func:`_recording_cells`). False plots the uncorrected trace.
    group_cols : sequence of str
        Condition keys the means are taken within; ``time`` is one of them, so
        each condition comes back as a trace.

    Returns
    -------
    pandas.DataFrame
        ``group_cols`` plus ``mean``, ``sem`` and ``n``, the
        :func:`iblnm.analysis.aggregate_conditions` output shape.
    """
    cell_keys = list(dict.fromkeys(list(group_cols) + TRACE_CELL_FACTORS))
    cells = pd.concat([_recording_cells(rec, ps, trials, masking_events,
                                        cell_keys, correct)
                       for rec, ps in recordings], ignore_index=True)
    return aggregate_conditions(cells, 'value', group_cols,
                                count_col='n_trials', sumsq_col='sumsq',
                                **AGGREGATION_MODES[mode])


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


def band_ylim(traces: pd.DataFrame,
              margin: float = 0.05) -> tuple[float, float]:
    """Y-limits spanning every trace's SEM band, padded by ``margin``.

    Taken from the bands rather than the means, so the shading is not clipped
    either. A cell averaged over a single unit has no SEM and counts as its
    mean alone.

    Parameters
    ----------
    traces : pandas.DataFrame
        Aggregated traces with ``mean`` and ``sem``, every cohort that is to
        share the limits stacked together.
    margin : float
        Padding at each end, as a fraction of the bands' span.
    """
    sem = traces['sem'].fillna(0)
    low, high = (traces['mean'] - sem).min(), (traces['mean'] + sem).max()
    pad = margin * (high - low)
    return low - pad, high + pad


def plot_trace_figures(group, trials, masking_events, figures_dir,
                       mode='subject_centered', correct=True,
                       normalize=False):
    """Save one event-triggered average figure per cohort, from the store.

    The plotting pass: one cohort at a time, each recording's stored peri-event
    cut is read, corrected, condition-averaged (:func:`condition_traces`) and
    handed to the drawer. Nothing is written but the figures — the per-trial
    traces are discarded with the cohort that produced them.

    Parameters
    ----------
    group : PhotometrySessionGroup
        Filtered to the recordings in scope; it supplies the cohorts and opens
        each session's stored cut.
    trials : pandas.DataFrame
        The stored magnitude frame, whose rows name the trials averaged
        (:func:`condition_traces`).
    masking_events : list of str
        The run's ``config.RESPONSES`` entry's masking chronology.
    figures_dir : Path
        Output directory for the SVG figures.
    mode : {'pool', 'subject', 'subject_centered'}
        Averaging unit, via ``AGGREGATION_MODES``.
    correct : bool
        Mask each trace past ``masking_events`` and subtract its baseline.
        False plots the uncorrected average.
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
    for target_nm, cohort in group.recordings.groupby('target_NM'):
        cells = condition_traces(_cohort_recordings(group, cohort), trials,
                                 masking_events, mode=mode, correct=correct)
        if normalize:
            peak = cells['mean'].abs().max()
            cells = cells.assign(mean=cells['mean'] / peak,
                                 sem=cells['sem'] / peak)
        cohorts.append((target_nm, cohort, cells))

    suffix, scale_kwargs = '', {}
    if normalize:
        suffix = '_normalized'
        scale_kwargs = {
            'ylim': band_ylim(pd.concat([cells for *_, cells in cohorts])),
            'ylabel': NORMALIZED_TRACE_YLABEL}
    for target_nm, cohort, cells in cohorts:
        fig = plot_mean_response_traces(
            cells, target_nm,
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
                          modes=('pool', 'subject')):
    """Plot response magnitude by contrast x feedback x stimulus side.

    Produces one figure per (target_NM, event) and aggregation mode, named
    ``{target_NM}_{event}_{response_col}_{mode}.svg``. The aggregation happens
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
    modes : sequence of str
        Aggregation modes to plot, keys of ``AGGREGATION_MODES``. Every mode
        draws the same means where it weights units equally; they differ in
        what the error bars are taken over.
    """
    for mode in modes:
        cells = aggregate_conditions(magnitudes, response_col,
                                     CONTRAST_GROUP_COLS,
                                     **AGGREGATION_MODES[mode])
        for (target_nm, event), df_group in magnitudes.groupby(['target_NM',
                                                                'event']):
            if df_group['subject'].nunique() < 2:
                continue
            agg_df = cells[(cells['target_NM'] == target_nm)
                           & (cells['event'] == event)]
            fig = plot_relative_contrast(
                agg_df, target_nm, event, window_label=response_col,
                count_label=f"{df_group['eid'].nunique()} sessions, "
                            f"{df_group['subject'].nunique()} subjects")
            event_label = event.replace('_times', '')
            fname = f'{target_nm}_{event_label}_{response_col}_{mode}.svg'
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
# those. The reaction-time bound is what a completeness entry cannot say in
# turn: a reaction time at or below zero is present but has no log.
PERSESSION_TRIAL_CRITERIA = {
    'exclude_nogo': True,
    'min_response_time': MIN_RESPONSE_TIME,
    'complete': ['contrast', 'stim_side', 'feedbackType', 'choice',
                 'peak_velocity'],
    'bounds': {'reaction_time': ('>', 0)},
}


def prepare_donor(ps) -> DonorFrame:
    """First pass: prepare one session's contribution to the swap null.

    :func:`fit_session`'s measurement sequence with the photometry left out
    and the response-completeness criterion switched off — a donor contributes
    a regressor column and a trial order, never a response. So the surviving
    trials are one frame per session rather than one per fiber x event, and it
    is typically longer than the focal frames it donates to;
    :func:`iblnm.analysis.permutation_null_delta_r2` truncates the pair to the
    shorter length at swap time.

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
    ps.load_peak_velocity()
    ps.add_trial_columns(ps.wheel_peak_velocity)
    ps.filter_trials(**PERSESSION_TRIAL_CRITERIA)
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


def fit_session(ps, entry: dict, formula: str, dropped_terms: dict,
                donors: dict) -> tuple[pd.DataFrame, pd.DataFrame,
                                       pd.DataFrame]:
    """Second pass: fit one session's drop-one models against the donor pool.

    Sequences the loading and the measurement the fit reads — the trials with
    their timings, the wheel regressor onto the trials table, and every fiber's
    magnitude at the entry's one event — then fits, then re-applies
    ``PERSESSION_TRIAL_CRITERIA`` with no fiber or event named so the
    magnitudes read back span every recording the session holds rather than the
    last combination the loop happened to mask.

    Parameters
    ----------
    ps : PhotometrySession
        The session to fit.
    entry : dict
        The run's ``config.RESPONSES`` entry: the event measured, the window
        averaged into a magnitude, whether the pre-event baseline is
        subtracted, the events past which a trial's samples are blanked, and
        the ANOVA factors whose binned members are cut against this session's
        own quantiles.
    formula : str
        Full-model Wilkinson formula, ``config.RESPONSE_MODEL_FORMULA``.
    dropped_terms : dict
        Drop-one label -> terms reduced out of ``formula`` under it,
        ``config.RESPONSE_DROPPED_TERMS``.
    donors : dict
        The whole pass's donor pool, keyed by eid; the session narrows it to
        the sessions its ``donor_scope`` admits.

    Returns
    -------
    magnitudes : pandas.DataFrame
        The filtered magnitude view with its trials joined on and coded
        relative to each recording's hemisphere — one row per recording x event
        x trial, carrying the rows the models were fitted on, plus the entry's
        binned ANOVA factors cut against this session's own quantiles.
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
    ps.load_peak_velocity()
    ps.add_trial_columns(ps.wheel_peak_velocity)
    # Terciles of this session's own reaction times, so every session yields
    # all three bins and no subject loses a cell to the binning.
    ps.add_trial_columns(
        pd.qcut(ps.trials['reaction_time'], 3,
                labels=TERCILE_LABELS).astype(str).values,
        name='reaction_time_bin')
    ps.load_responses('photometry')
    # The entry's window, masking chronology and baseline rule are defined for
    # its own event, so only that event is measured: applying them to the other
    # cut event produces values no table or figure of the run should carry.
    ps.extract_response_magnitudes(
        entry['window'], entry['masking_events'], entry['baseline_correct'],
        events=[entry['event']])
    unfiltered = _join_trials(ps.masking_diagnostics(), ps.trials)
    fits = ps.fit_responses(formula, dropped_terms, donors,
                            **PERSESSION_TRIAL_CRITERIA)
    ps.filter_trials(**PERSESSION_TRIAL_CRITERIA)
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


# display mode → (per-term drop-one figure fn, per-target drop-one figure fn,
# full-model R² figure fn).
_PERSESSION_DISPLAY_FNS = {
    'session': (plot_ols_dropone, plot_ols_dropone_target, plot_ols_total_r2),
    'subject': (plot_ols_dropone_subject, plot_ols_dropone_target_subject,
                plot_ols_total_r2_subject),
    'target': (plot_ols_dropone_violin, plot_ols_dropone_target_violin,
               plot_ols_total_r2_violin),
    'pooled': (plot_ols_dropone_pooled, plot_ols_dropone_target_pooled,
               plot_ols_total_r2_pooled),
}


def target_pvalue_table(ols: pd.DataFrame) -> pd.DataFrame:
    """Pool the per-recording fits into the per-target permutation test.

    Derived from the stored per-recording null vectors, so it costs a bootstrap
    rather than a refit and is computed at plot time instead of being cached
    beside the fits. The pooling takes every recording of a cohort, across its
    mice: the question it answers is whether these recordings encode the
    predictor, not whether mice in general do.

    Parameters
    ----------
    ols : pandas.DataFrame
        The merged per-recording OLS frame (``config.OLS_PERSESSION_COLUMNS``),
        carrying the ``null`` vector each ``delta_r2`` was scored against.

    Returns
    -------
    pandas.DataFrame
        ``data.RESPONSE_OLS_TARGET_PVAL_COLUMNS``, one row per (target_NM,
        event, predictor), ``q_value`` corrected within the same
        ``config.PERSESSION_FDR_GROUP_COLS`` families as the finer grains.
    """
    return add_fdr_qvalues(
        assemble_pvalue_table(ols, grain='target',
                              random_state=PERSESSION_PVAL_SEED),
        group_cols=PERSESSION_FDR_GROUP_COLS)


def dropone_ylim(results: pd.DataFrame, terms: list[str],
                 margin: float = 0.05) -> tuple[float, float] | None:
    """Y-limits spanning one term class's per-session ΔR², padded by ``margin``.

    Every figure of a class carries this range, so a term contributing nothing
    reads as nothing instead of being autoscaled to fill its own panel. The
    padding, a fraction of the values' span, keeps the extreme marks off the
    spines. A class with no values, or one value repeated, has no range to
    share and returns None, leaving the panels to autoscale.

    Parameters
    ----------
    results : pandas.DataFrame
        The merged per-recording OLS frame; ``predictor`` and ``delta_r2_adj``
        are the columns read. Every display mode reduces these same values, so
        one range computed here covers all three.
    terms : list of str
        The class's drop-one labels — a ``vis.DROPONE_TERM_CLASSES`` entry.
    margin : float
        Padding at each end, as a fraction of the span.

    Returns
    -------
    tuple[float, float] or None
    """
    values = results.loc[results['predictor'].isin(terms), 'delta_r2_adj']
    low, high = (values.min(), values.max()) if len(values) else (0.0, 0.0)
    if low == high:
        return None
    pad = margin * (high - low)
    return low - pad, high + pad


def plot_persession_figures(results: pd.DataFrame,
                            mouse_pvalues: pd.DataFrame | None, figures_dir,
                            display: str = 'session',
                            target_pvalues: pd.DataFrame | None = None) -> None:
    """Save drop-one ΔR² figures per dropped term and per target-NM, plus R².

    Each ``config.RESPONSE_DROPPED_TERMS`` label gets its own figure — event
    columns, no predictor axis — written as ``{predictor}.svg`` with the
    interaction colon replaced by a hyphen, which a shell and a non-Linux
    filesystem both prefer. Y-limits are shared within a term class and differ
    between the two (``vis.DROPONE_TERM_CLASSES``): main-effect ΔR² runs an
    order of magnitude above interaction ΔR², so one common axis flattens the
    interactions, and autoscaling each figure to itself removes the comparison
    across terms. Each target-NM in ``results`` then gets ``{target_NM}.svg``,
    the main effects along its x-axis so that target's terms read against each
    other; its y-limits come from that target's rows alone, since a scale set
    by whichever target has the largest ΔR² would flatten the rest. The
    full-model R² figure has no predictor axis and stays one per display mode.
    ``display`` selects how each session's values are drawn — per-session dots
    (``session``), per-subject median+IQR (``subject``), a per-target violin
    (``target``), or every recording as a dot under its target's median bar
    (``pooled``, the summary display) — via ``_PERSESSION_DISPLAY_FNS``.

    Parameters
    ----------
    results : pandas.DataFrame
        The merged per-recording OLS frame
        (``config.OLS_PERSESSION_COLUMNS``), one row per recording x event x
        dropped predictor. It carries each recording's own q-value, so the
        ``session`` and ``pooled`` mode figures color their dots from it
        directly.
    mouse_pvalues : pandas.DataFrame or None
        The per-mouse p-value table, the grain that colors the subject mean
        dashes. Read in ``session`` mode alone; the other modes take none, so
        None is fine there.
    figures_dir : Path
        Output directory for the SVG figures.
    display : {'session', 'subject', 'target', 'pooled'}
        Per-session value display mode.
    target_pvalues : pandas.DataFrame or None
        The per-target p-value table (``target_pvalue_table``), the grain that
        colors the pooled median bars. Read in ``pooled`` mode alone.
    """
    dropone_fn, target_fn, total_r2_fn = _PERSESSION_DISPLAY_FNS[display]
    # Each mode's drop-one figures read the one significance grain their
    # summary mark is drawn at, and the modes that summarize without a test
    # read none.
    dropone_kwargs = {
        'session': {'mouse_pvalues': mouse_pvalues},
        'pooled': {'target_pvalues': target_pvalues},
    }.get(display, {})

    for terms in DROPONE_TERM_CLASSES.values():
        ylim = dropone_ylim(results, terms)
        for term in terms:
            fig = dropone_fn(
                results,
                title=f'Per-session OLS drop-one ΔR²: {term}'
                      '\nevery session is a point',
                predictor=term, ylim=ylim, **dropone_kwargs)
            fig.savefig(figures_dir / f"{term.replace(':', '-')}.svg",
                        dpi=FIGURE_DPI, bbox_inches='tight')
            plt.close(fig)

    mains = DROPONE_TERM_CLASSES['main']
    by_target = results.groupby('target_NM')
    for target_nm, target_rows in by_target:
        fig = target_fn(
            results,
            title=f'Per-session OLS drop-one ΔR²: {target_nm}'
                  '\nevery session is a point',
            target_nm=target_nm, terms=mains,
            ylim=dropone_ylim(target_rows, mains), **dropone_kwargs)
        fig.savefig(figures_dir / f'{target_nm}.svg', dpi=FIGURE_DPI,
                    bbox_inches='tight')
        plt.close(fig)

    fig = total_r2_fn(
        results,
        title='Per-session full-model R²\nevery session is a point')
    fig.savefig(figures_dir / 'response_ols_persession_total_r2.svg',
                dpi=FIGURE_DPI, bbox_inches='tight')
    plt.close(fig)
    print(f"  {len(RESPONSE_DROPPED_TERMS)} per-session OLS drop-one figures, "
          f"{len(by_target)} per-target figures and the full-model R² figure "
          "saved")


# The frames --reprocess writes and the no-flag branch reads back, each under
# the name the plotting steps take it by. The names are relative: a run writes
# them inside its own window's directory, which is chosen from the CLI at run
# time.
RESULT_FPATHS = {
    'magnitudes': 'response_magnitudes.parquet',
    'ols': 'ols_persession.parquet',
    'ols_mouse': 'ols_persession_mouse.parquet',
    # Cached like the rest, because the frame it is reduced from is the
    # unfiltered one only the fitting pass holds.
    'masking_diagnostics': 'masking_diagnostics.parquet',
}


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
                             'event_triggered_averages', 'persession')}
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

    The no-flag branch's whole data step: an earlier ``--reprocess`` run wrote
    these files over whatever sessions it analysed, and this run's own filters
    decide which of those rows are in scope.
    :meth:`PhotometrySessionGroup.filter_to_recordings` does the narrowing at
    whichever grain each frame is keyed on, so the per-mouse table — keyed by
    cell, with no ``eid`` — comes back whole.

    Parameters
    ----------
    group : PhotometrySessionGroup
        Already filtered and deduplicated; only its recordings are read.
    paths : dict[str, pathlib.Path]
        Frame name to parquet path. Defaults to ``RESULT_FPATHS``, every file
        ``--reprocess`` writes.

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
    parser.add_argument('--reprocess', action='store_true',
                        help='re-extract responses and re-fit per-session models; '
                             'default plots from existing parquet files')
    parser.add_argument('--persession-display',
                        choices=tuple(_PERSESSION_DISPLAY_FNS),
                        default='session',
                        help='per-session OLS figure display mode: per-session '
                             'dots (session), per-subject median+IQR (subject), '
                             'per-target violin (target), or every recording a '
                             'dot under its target-NM median bar, colored by '
                             'the per-target permutation test (pooled)')
    parser.add_argument('--normalize-eta', action='store_true',
                        help='divide each target-NM cohort\'s event-triggered '
                             'averages by that cohort\'s peak absolute mean, '
                             'so the cohorts share a y-range; figures only, '
                             'written beside the unscaled ones as '
                             '{target_NM}_traces_normalized.svg')
    return parser.parse_args(argv)


if __name__ == '__main__':
    args = parse_args()

    # The run's whole analysis definition, and the directories it writes to.
    # Nothing compares windows, so this run touches one window's outputs and
    # no other's; the entry is written beside them.
    entry = RESPONSES[args.window]
    data_dir, fig_dirs = output_dirs(args.window)
    paths = result_paths(data_dir)
    print(f"Response window {args.window!r}: {entry}")
    print(f"  Run config saved to {write_run_config(entry, data_dir)}")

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
    dup_log = group.deduplicate()
    print(f"  Deduplicated ({len(dup_log)} true-duplicate groups resolved)")
    recordings = group.recordings
    print(f"  Recordings (session x region): {len(recordings)}")
    print(f"  Sessions: {recordings['eid'].nunique()}, "
          f"mice: {recordings['subject'].nunique()}")
    print("  Recordings per target-NM:")
    print(recordings['target_NM'].value_counts().to_string())

    if args.reprocess:
        # =================================================================
        # Full pipeline: two sequential passes over the store's sessions
        # =================================================================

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
                                 formula=RESPONSE_MODEL_FORMULA,
                                 dropped_terms=RESPONSE_DROPPED_TERMS,
                                 donors=donors)
                   if frames is not None]

        magnitudes = (pd.concat([frames[0] for frames in returns],
                                ignore_index=True) if returns
                      else pd.DataFrame(columns=RESPONSE_MAGNITUDE_COLUMNS))
        if len(magnitudes) == 0:
            print(f"No response magnitudes: all {len(group.sessions)} "
                  "sessions returned nothing. Check the logged errors.")
            raise SystemExit(1)
        # Factors the entry names but the stored schema does not carry — the
        # binned ones — ride along, so the ANOVA finds what this pass derived
        # whether it runs now or off the parquet.
        derived_factors = [factor for factor in entry['ANOVA']
                           if factor not in RESPONSE_MAGNITUDE_COLUMNS]
        magnitudes = magnitudes[RESPONSE_MAGNITUDE_COLUMNS + derived_factors]

        # The FDR correction and the per-mouse pooling both span sessions, so
        # they happen here rather than in either pass.
        ols, ols_mouse = group.collect_fits([frames[1] for frames in returns])

        magnitudes.to_parquet(paths['magnitudes'], index=False)
        ols.to_parquet(paths['ols'], index=False)
        ols_mouse.to_parquet(paths['ols_mouse'], index=False)
        print(f"Saved response magnitudes to {paths['magnitudes']}")
        print(f"Saved per-recording OLS results to {paths['ols']} "
              f"and per-mouse p-values to {paths['ols_mouse']}")

        # --- Masking diagnostics: how much window each trial type kept ---
        # From the third frame, the one no mask was applied to: the trials the
        # models never saw are the ones this counts, so it is computed here
        # rather than from the stored table, and cached for the no-flag branch.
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

    else:
        # =================================================================
        # Default: load pre-existing parquet files
        # =================================================================
        for fpath in paths.values():
            if not fpath.exists():
                print(f"Error: {fpath} not found. Run "
                      f"`python scripts/responses.py {args.window} "
                      "--reprocess` first.")
                raise SystemExit(1)

        frames = read_result_frames(group, paths)
        magnitudes = frames['magnitudes']
        ols, ols_mouse = frames['ols'], frames['ols_mouse']
        diagnostics = frames['masking_diagnostics']

    # =====================================================================
    # Response magnitude plots
    # =====================================================================
    print_response_summary(magnitudes)

    print("\nGenerating response magnitude plots...")
    plot_response_figures(magnitudes, fig_dirs['contrast_curves'])
    print(f"Response magnitude figures saved to {fig_dirs['contrast_curves']}")

    # =====================================================================
    # Event-triggered averages — one pass over the store's per-trial traces
    # =====================================================================
    print("\nGenerating event-triggered averages (reading the store)...")
    plot_trace_figures(group, magnitudes, entry['masking_events'],
                       fig_dirs['event_triggered_averages'],
                       normalize=args.normalize_eta)
    print("Event-triggered averages saved to "
          f"{fig_dirs['event_triggered_averages']}")

    # =====================================================================
    # Masking diagnostics — how much window each trial type kept
    # =====================================================================
    print("\nGenerating masking diagnostic figures...")
    plot_masking_figures(diagnostics, fig_dirs['diagnostics'])
    print(f"Masking diagnostic figures saved to {fig_dirs['diagnostics']}")

    # =====================================================================
    # Repeated-measures ANOVA on subject means
    # =====================================================================
    print("\nRunning repeated-measures ANOVA on subject means...")
    print(f"  Factors (level filter, [] keeps all): {entry['ANOVA']}")
    anova_results = group.response_anovaRM_fit(
        magnitudes, entry['ANOVA'], min_trials=entry['min_trials'],
        min_subjects=entry['min_subjects'])
    if anova_results:
        all_tables = []
        for (tnm, ev), table in anova_results.items():
            print(f"\n  {tnm} x {ev} "
                  f"({table['n_subjects'].iloc[0]} subjects, "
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

    # =====================================================================
    # Per-session OLS drop-one
    # =====================================================================
    print("\nGenerating per-session OLS drop-one figure...")
    # The pooled display is the only one colored at target grain, and that test
    # is a bootstrap over the stored nulls rather than a refit, so it is run
    # here for the figures that read it instead of cached with the fits.
    target_pvalues = (target_pvalue_table(ols)
                      if args.persession_display == 'pooled' else None)
    plot_persession_figures(ols, ols_mouse, fig_dirs['persession'],
                            display=args.persession_display,
                            target_pvalues=target_pvalues)
    print(f"Per-session OLS figures saved to {fig_dirs['persession']}")
