"""
COSYNE 2027 behavior models

The abstract's two converse analyses over choice side, feedback and reaction
time, with the same task covariates. The response model regresses the
stimulus-evoked response on the task and the three behavioral variables and
scores each behavioral term by dropping it. Per-recording drop-one fits run
through `scripts/responses.py`'s machinery against a cross-session swap null,
then pool into one test per target, FDR-corrected over a target's three terms.

Output:
    results/cosyne2027/response_ols.parquet  — per-recording fits
    results/cosyne2027/response_target.csv   — per-target pooled table

Usage:
    python -m scripts.cosyne2027 response              # read saved fits
    python -m scripts.cosyne2027 response --reprocess  # refit, then save
"""
import argparse

import pandas as pd

from iblnm.analysis import add_fdr_qvalues
from iblnm.config import (PERSESSION_N_RESAMPLES, PERSESSION_PVAL_SEED,
                          RESPONSES, RESULTS_DIR, SESSIONS_FPATH,
                          SESSIONS_H5_DIR, validate_dropped_terms)
from iblnm.data import PhotometrySessionGroup, assemble_pvalue_table
from iblnm.io import _get_default_connection
from scripts.responses import MODEL_TRIAL_CRITERIA, fit_session, prepare_donor

COSYNE2027_RESULTS_DIR = RESULTS_DIR / 'cosyne2027'

# The response model, then the baseline model's three outcomes.
ANALYSES = ('response', 'log_response_time', 'accuracy', 'choice')

# The stimulus-evoked response on the task and the three behavioral variables,
# each behavioral term scored by dropping it alone. Reaction time is
# `response_time` (stimulus trigger to choice), the DDM-HMM fits' measure.
RESPONSE_FORMULA = ('{response} ~ C(contrast) + side + C(block_side)'
                    ' + quiescence + reward + choice_side'
                    ' + log_response_time + wheel_speed')
RESPONSE_DROPPED_TERMS = {
    label: (RESPONSE_FORMULA, [label])
    for label in ('reward', 'choice_side', 'log_response_time')}
validate_dropped_terms(RESPONSE_DROPPED_TERMS)

# The formula's extra trial columns must be present for a trial to be fitted.
RESPONSE_TRIAL_CRITERIA = {
    **MODEL_TRIAL_CRITERIA,
    'complete': [*MODEL_TRIAL_CRITERIA['complete'], 'quiescencePeriod',
                 'probabilityLeft', 'response_time'],
}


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
    return add_fdr_qvalues(
        assemble_pvalue_table(fits, term_class=lambda label: 'main',
                              n_bootstrap=PERSESSION_N_RESAMPLES,
                              random_state=PERSESSION_PVAL_SEED),
        group_cols=('target_NM',))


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
    """The biased and ephys sessions, deduplicated, as `responses.py` and
    `baseline.py` scope them."""
    group = PhotometrySessionGroup.from_catalog(
        pd.read_parquet(SESSIONS_FPATH), one=one, h5_dir=SESSIONS_H5_DIR)
    group.filter_sessions(session_types=('biased', 'ephys'))
    group.deduplicate()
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


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.analysis != 'response':
        raise SystemExit(f"{args.analysis!r}: baseline models not yet built")
    group = analysis_group(_get_default_connection())
    COSYNE2027_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fpath = COSYNE2027_RESULTS_DIR / 'response_ols.parquet'
    if args.reprocess:
        fits = fit_responses(group)
        fits.to_parquet(fpath, index=False)
        print(f"Saved per-recording fits to {fpath}")
    elif not fpath.exists():
        print(f"Error: {fpath} not found. Run `python -m scripts.cosyne2027 "
              f"{args.analysis} --reprocess` first.")
        raise SystemExit(1)
    else:
        fits = group.filter_to_recordings(pd.read_parquet(fpath))
    table = response_target_table(fits)
    table.to_csv(COSYNE2027_RESULTS_DIR / 'response_target.csv', index=False)
    print(table.to_string(index=False))


if __name__ == '__main__':
    main()
