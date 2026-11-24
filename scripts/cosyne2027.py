"""
COSYNE 2027 behavior models

The abstract's two converse analyses over choice side, feedback and reaction
time, with the same task covariates. The response model regresses the
stimulus-evoked response on the task and the three behavioral variables and
scores each behavioral term by dropping it. Per-recording drop-one fits run
through `scripts/response_encoding.py`'s machinery against a cross-session swap null,
then pool into one test per target, FDR-corrected over a target's three terms.
The baseline models regress each behavioral variable on pre-stimulus baseline
activity and the same task covariates, through `scripts/response_behavior.py`'s
machinery, and score the baseline; their target table pools every outcome
fitted, FDR-corrected over a target's three outcomes.

Output:
    results/cosyne2027/response_ols.parquet       — per-recording fits
    results/cosyne2027/response_target.csv        — per-target pooled table
    results/cosyne2027/baseline_{outcome}.parquet — per-recording fits
    results/cosyne2027/baseline_target.csv        — per-target, all outcomes

Usage:
    python -m scripts.cosyne2027 response              # read saved fits
    python -m scripts.cosyne2027 response --reprocess  # refit, then save
    python -m scripts.cosyne2027 accuracy --reprocess  # likewise
                                                       # log_response_time,
                                                       # choice
"""
import argparse
from pathlib import Path

import pandas as pd

from iblnm.analysis import add_fdr_qvalues
from iblnm.config import (PERSESSION_N_RESAMPLES, PERSESSION_PVAL_SEED,
                          RESPONSES, RESULTS_DIR, SESSIONS_FPATH,
                          SESSIONS_H5_DIR, validate_dropped_terms)
from iblnm.data import PhotometrySessionGroup, assemble_pvalue_table
from iblnm.io import _get_default_connection
from scripts import response_behavior
from scripts.response_behavior import CAUSAL_CELL_KEYS, CAUSAL_MODEL_COLUMNS
from scripts.response_encoding import MODEL_TRIAL_CRITERIA, fit_session, prepare_donor

COSYNE2027_RESULTS_DIR = RESULTS_DIR / 'cosyne2027'

# The stimulus-evoked response on the task and the three behavioral variables,
# each behavioral term scored by dropping it alone. Reaction time is
# `response_time` (stimulus trigger to choice), the DDM-HMM fits' measure.
# `C(contrast):side` lets the side effect scale with contrast, which would
# otherwise load onto `choice_side`. `mean_speed` is unsigned: it controls
# vigor, leaving the turn's direction to `choice_side`.
RESPONSE_FORMULA = ('{response} ~ C(contrast) + side + C(contrast):side'
                    ' + C(block_side) + quiescence + reward + choice_side'
                    ' + log_response_time + mean_speed')
RESPONSE_DROPPED_TERMS = {
    label: (RESPONSE_FORMULA, [label])
    for label in ('reward', 'choice_side', 'log_response_time')}
validate_dropped_terms(RESPONSE_DROPPED_TERMS)

# The formula's extra trial columns must be present for a trial to be fitted.
# `response_time` is not among them: its floor already fails a blank.
RESPONSE_TRIAL_CRITERIA = {
    **MODEL_TRIAL_CRITERIA,
    **{column: ('notna', None)
       for column in ('quiescencePeriod', 'probabilityLeft')},
}

# Each behavioral outcome on baseline activity and the response model's task
# covariates, the baseline scored by dropping it. No `mean_speed`: before the
# stimulus the quiescence requirement holds it near zero, and after it the
# wheel measures the outcome itself. `C(contrast):side` spans the signed
# contrast, which the choice outcome depends on.
BASELINE_FORMULA = ('{response} ~ C(contrast) + side + C(contrast):side'
                    ' + C(block_side) + quiescence + baseline')
BASELINE_DROPPED_TERMS = {'baseline': {'baseline': (BASELINE_FORMULA,
                                                    ['baseline'])}}
for model_table in BASELINE_DROPPED_TERMS.values():
    validate_dropped_terms(model_table)
# `config.CAUSAL_OUTCOMES` keys.
BASELINE_OUTCOMES = ('log_response_time', 'accuracy', 'choice')

# The response model, then the baseline model's three outcomes.
ANALYSES = ('response', *BASELINE_OUTCOMES)


def response_target_table(fits: pd.DataFrame) -> pd.DataFrame:
    """Pool the per-recording response fits into one swap test per target.

    Every label is a main effect: the assembler's default class would tag
    ``log_response_time``, absent from `config.PERSESSION_REGRESSORS`, as an
    interaction. The FDR family is one target's three labels.

    Parameters
    ----------
    fits : pandas.DataFrame
        Per-recording drop-one fits, ``config.OLS_PERSESSION_COLUMNS``.

    Returns
    -------
    pandas.DataFrame
        ``data.RESPONSE_OLS_PVAL_COLUMNS`` plus ``q_value``, one row per
        (target_NM, event, predictor).
    """
    return _pool_main_terms(fits)


def baseline_target_table(fits: pd.DataFrame) -> pd.DataFrame:
    """Pool the per-recording baseline fits into one swap test per target
    and outcome.

    The FDR family is one target's three outcomes, so ``fits`` should hold
    every outcome fitted.

    Parameters
    ----------
    fits : pandas.DataFrame
        ``response_behavior.CAUSAL_MODEL_COLUMNS`` rows, any of
        ``BASELINE_OUTCOMES``.

    Returns
    -------
    pandas.DataFrame
        One row per ``response_behavior.CAUSAL_CELL_KEYS`` cell, with
        ``q_value``.
    """
    return _pool_main_terms(fits, cell_keys=CAUSAL_CELL_KEYS)


def _pool_main_terms(fits: pd.DataFrame, **cell_keys) -> pd.DataFrame:
    """Every label a main effect, q-values within target."""
    return add_fdr_qvalues(
        assemble_pvalue_table(fits, **cell_keys,
                              term_class=lambda label: 'main',
                              n_bootstrap=PERSESSION_N_RESAMPLES,
                              random_state=PERSESSION_PVAL_SEED),
        group_cols=('target_NM',))


def full_model_r2(fits: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Summarize the full model's fit over recordings, for the text.

    Every label of a recording is scored against the one full formula, so its
    ``r2_reference`` repeats once per label and is read once per recording:
    R² for OLS, McFadden pseudo-R² for the logistic outcomes.

    Parameters
    ----------
    fits : pandas.DataFrame
        Per-recording fits carrying ``eid``, ``brain_region``, ``keys`` and
        ``r2_reference``.
    keys : list of str
        ``target_NM`` first, then any further cell key (``outcome``).

    Returns
    -------
    pandas.DataFrame
        ``keys``, ``median``, ``q25``, ``q75``, ``n_recordings``: one row per
        cell, plus rows with ``target_NM == 'all'`` pooling every target.
    """
    recordings = fits.drop_duplicates(['eid', 'brain_region', *keys])
    cells = pd.concat([recordings, recordings.assign(target_NM='all')])
    return (cells.groupby(keys, sort=False)['r2_reference']
            .agg(median='median', q25=lambda r2: r2.quantile(0.25),
                 q75=lambda r2: r2.quantile(0.75), n_recordings='size')
            .reset_index())


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('analysis', choices=ANALYSES,
                        help='the response model, or one baseline outcome')
    parser.add_argument('--reprocess', action='store_true',
                        help='refit per-recording models and save them; '
                             'default reads the saved fits')
    return parser.parse_args(argv)


def analysis_group(one) -> PhotometrySessionGroup:
    """The biased and ephys sessions, deduplicated, as `response_encoding.py` and
    `baseline.py` scope them."""
    group = PhotometrySessionGroup.from_catalog(
        pd.read_parquet(SESSIONS_FPATH), one=one, h5_dir=SESSIONS_H5_DIR)
    group.filter_sessions(session_types=('biased', 'ephys'))
    return group


def fit_responses(group: PhotometrySessionGroup) -> pd.DataFrame:
    """Fit every recording's response model against the session donor pool.

    Both passes run at the default ``workers=1``: `process` pickles its kwargs
    once per session, so a parallel pass would serialize the whole pool once
    for every session in it.

    Returns
    -------
    pandas.DataFrame
        ``config.OLS_PERSESSION_COLUMNS``, one row per recording x label.
    """
    donors = group.collect_donor_frames(
        group.process(prepare_donor, criteria=RESPONSE_TRIAL_CRITERIA))
    returns = group.process(
        fit_session, entry=RESPONSES['stimulus'],
        dropped_terms=RESPONSE_DROPPED_TERMS, donors=donors,
        criteria=RESPONSE_TRIAL_CRITERIA)
    # Only the fits are kept; the magnitudes and masking frames are not used.
    return group.collect_fits([frames[1] for frames in returns
                               if frames is not None])


def fit_baselines(group: PhotometrySessionGroup,
                  outcome: str) -> pd.DataFrame:
    """Fit every recording's baseline model of one outcome against the
    recording donor pool, both passes at ``workers=1`` as in
    :func:`fit_responses`.

    Returns
    -------
    pandas.DataFrame
        ``response_behavior.CAUSAL_MODEL_COLUMNS``, one row per recording.
    """
    prepared = group.process(response_behavior.prepare_donor)
    pool = group.collect_donor_frames(
        [None if frames is None else frames['baseline']
         for frames in prepared])
    return group.collect_fits(
        group.process(response_behavior.fit_session, outcome=outcome,
                      donors={'baseline': pool},
                      dropped_terms=BASELINE_DROPPED_TERMS),
        columns=CAUSAL_MODEL_COLUMNS)


def fits_path(analysis: str) -> Path:
    """Where one analysis's per-recording fits are saved."""
    name = ('response_ols' if analysis == 'response'
            else f'baseline_{analysis}')
    return COSYNE2027_RESULTS_DIR / f'{name}.parquet'


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    group = analysis_group(_get_default_connection())
    COSYNE2027_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fpath = fits_path(args.analysis)
    if args.reprocess:
        fits = (fit_responses(group) if args.analysis == 'response'
                else fit_baselines(group, args.analysis))
        fits.to_parquet(fpath, index=False)
        print(f"Saved per-recording fits to {fpath}")
    elif not fpath.exists():
        print(f"Error: {fpath} not found. Run `python -m scripts.cosyne2027 "
              f"{args.analysis} --reprocess` first.")
        raise SystemExit(1)

    # The baseline table pools every outcome fitted so far, the FDR family
    # being one target's outcomes.
    if args.analysis == 'response':
        fpaths, target_table, stem = ([fpath], response_target_table,
                                      'response')
        r2_keys = ['target_NM']
    else:
        fpaths = [fits_path(outcome) for outcome in BASELINE_OUTCOMES
                  if fits_path(outcome).exists()]
        target_table, stem = baseline_target_table, 'baseline'
        r2_keys = ['target_NM', 'outcome']
    fits = group.filter_to_recordings(
        pd.concat([pd.read_parquet(path) for path in fpaths],
                  ignore_index=True))
    table = target_table(fits)
    table.to_csv(COSYNE2027_RESULTS_DIR / f'{stem}_target.csv', index=False)
    print(table.to_string(index=False))
    r2 = full_model_r2(fits, r2_keys)
    r2.to_csv(COSYNE2027_RESULTS_DIR / f'{stem}_r2.csv', index=False)
    print(r2.to_string(index=False))


if __name__ == '__main__':
    main()
