"""
Task performance: behavioral features per session, cohort tests, decoding.

Each biased and ephys session's non-no-go trials are fitted with a lapse-prior
psychometric curve and summarized by log response-time features. The features
are tested for a difference between cohorts (`target_NM`) with mixed models,
and a cross-validated decoder asks whether a session's cohort can be read from
them.

Usage:
  python -m scripts.task_performance [--process | --plot]

`--process` fits, tests and decodes, writing every result table and the run's
`config.json` to `results/task_performance/`; it draws nothing. `--plot` reads
those tables onto the group and draws into `figures/task_performance/`; it
computes nothing and opens no session file. With neither flag, both run.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

from iblnm.analysis import group_label_permutation
from iblnm.config import (
    COHORT_DECODER_C, FIGURE_DPI, N_BOOTSTRAP, N_DECODING_PERMUTATIONS,
    PSYCHOMETRIC_CURVE_CONTRASTS, PSYCHOMETRIC_LAPSE_PRIOR,
    SESSIONS_FPATH, SESSIONS_H5_DIR, TASK_PERFORMANCE_DIR,
    TASK_PERFORMANCE_FIGURES_DIR, TASK_PERFORMANCE_SEED,
)
from iblnm.data import PhotometrySessionGroup
from iblnm.io import _get_default_connection
from iblnm.vis import (
    cohort_curves, plot_cohort_curve_overlay, plot_cohort_curves,
    plot_confusion_matrix, plot_decoding_null, plot_feature_comparison,
    psychometric_curves,
)

# The trials every session-level feature is computed from: no-go trials
# carry no choice, so neither the psychometric fit nor the response time
# reads them.
TRIAL_CRITERIA = {'choice': ('!=', 0)}

# Features tested between cohorts and decoded.
FEATURES = ['b', 'beta', 'lapse_left', 'lapse_right', 'speed', 'rt_bias',
            'zero_contrast_effect']
# Tested between cohorts, not decoded: reported in the supplement.
SUPPLEMENT_FEATURES = ['mu', 'threshold', 'log_likelihood_ratio']
# The y label of each feature's panel: the quantity plotted, with its unit.
FEATURE_LABELS = {
    'b': 'Bias, Φ(α) − 0.5',
    'beta': 'Slope β (1/% contrast)',
    'lapse_left': 'P(right) at −100%',
    'lapse_right': 'P(left) at +100%',
    'speed': 'Median log RT (log s)',
    'rt_bias': 'Δ median log RT, right − left',
    'zero_contrast_effect': 'Δ median log RT, 0% − nonzero',
    'mu': 'Midpoint −α/β (% contrast)',
    'threshold': 'Threshold √2/β (% contrast)',
    'log_likelihood_ratio': 'Log-likelihood ratio vs. flat curve',
}

# The tables --process writes and --plot reads back, each under the name it
# is stored by on the group.
RESULT_FPATHS = {
    'psychometric': 'psychometric.parquet',
    'chronometric': 'chronometric.parquet',
    'chronometric_curves': 'chronometric_curves.parquet',
    'cohort_tests': 'cohort_tests.csv',
    'cohort_means': 'cohort_means.csv',
    'cohort_pairs': 'cohort_pairs.csv',
    'decoding': 'decoding.csv',
    'decoding_null': 'decoding_null.csv',
    'decoding_confusion': 'decoding_confusion.csv',
}


def output_dirs() -> tuple[Path, Path]:
    """Create the results and figure directories, and return them."""
    for directory in (TASK_PERFORMANCE_DIR, TASK_PERFORMANCE_FIGURES_DIR):
        directory.mkdir(parents=True, exist_ok=True)
    return TASK_PERFORMANCE_DIR, TASK_PERFORMANCE_FIGURES_DIR


def result_paths(data_dir: Path) -> dict[str, Path]:
    """``RESULT_FPATHS`` resolved inside the results directory."""
    return {name: data_dir / fname for name, fname in RESULT_FPATHS.items()}


def write_run_config(entry: dict, data_dir: Path) -> Path:
    """Write the analysis definition this run used beside its tables.

    Tuples serialize as lists.

    Returns
    -------
    Path
        The written ``config.json``.
    """
    path = data_dir / 'config.json'
    path.write_text(json.dumps(entry, indent=2))
    return path


def decoding_tables(decoder) -> dict[str, pd.DataFrame]:
    """The fitted decoder's score, null and confusion matrix as tables.

    Chance is one over the number of cohorts, the balanced accuracy of a
    decoder that ignores the features. A row is one (session, cohort) pair.
    """
    decoding = pd.DataFrame([{
        'balanced_accuracy': decoder.balanced_accuracy,
        'chance': 1 / len(decoder.confusion),
        'p_value': decoder.p_value,
        'n_sessions': len(decoder.labels),
        'n_mice': decoder.groups.nunique(),
        'n_permutations': decoder.n_permutations,
        'C': decoder.best_C_,
    }])
    return {
        'decoding': decoding,
        'decoding_null': pd.DataFrame({'balanced_accuracy': decoder.null}),
        'decoding_confusion': decoder.confusion,
    }


def write_result_frames(frames: dict[str, pd.DataFrame],
                        paths: dict[str, Path]) -> None:
    """Write each frame to its path: parquet without index, CSV likewise,
    except the confusion matrix, whose index names the true cohorts."""
    for name, frame in frames.items():
        path = paths[name]
        if path.suffix == '.parquet':
            frame.to_parquet(path, index=False)
        else:
            frame.to_csv(path, index=name == 'decoding_confusion')
        print(f"  Saved {path}")


def read_result_frames(group, paths: dict) -> dict[str, pd.DataFrame]:
    """Read the saved result tables, each narrowed to the group's sessions.

    :meth:`PhotometrySessionGroup.filter_to_recordings` narrows the
    session-keyed tables on `eid`; the cohort and decoding tables carry no
    `eid` and are returned whole.

    Parameters
    ----------
    group : PhotometrySessionGroup
        Already filtered; only its sessions are read.
    paths : dict[str, pathlib.Path]
        Table name to parquet or CSV path.

    Returns
    -------
    dict[str, pandas.DataFrame]
        One frame per entry in ``paths``, under the same names.
    """
    def read(name: str, path: Path) -> pd.DataFrame:
        if path.suffix == '.parquet':
            return pd.read_parquet(path)
        return pd.read_csv(path,
                           index_col=0 if name == 'decoding_confusion' else None)
    return {name: group.filter_to_recordings(read(name, path))
            for name, path in paths.items()}


def process(group: PhotometrySessionGroup, data_dir: Path) -> None:
    """Fit, test and decode the group's sessions; write every result table.

    Each step is one group method call and stores its result on the group;
    the tables are written to ``data_dir`` with the run's ``config.json``.
    """
    print("Fitting psychometric curves...")
    group.fit_psychometrics(TRIAL_CRITERIA, PSYCHOMETRIC_LAPSE_PRIOR)
    print("Computing response-time features...")
    group.compute_chronometrics(TRIAL_CRITERIA)

    print("Testing cohort differences...")
    group.compare_cohorts(FEATURES + SUPPLEMENT_FEATURES, N_BOOTSTRAP,
                          np.random.default_rng(TASK_PERFORMANCE_SEED))

    print("Decoding cohorts...")
    features = group.psychometric.merge(
        group.chronometric.drop(columns='subject'), on='eid')
    group.decode_target(features, FEATURES, 'l2', C=COHORT_DECODER_C,
                        permute=group_label_permutation,
                        n_permutations=N_DECODING_PERMUTATIONS,
                        seed=TASK_PERFORMANCE_SEED)

    write_result_frames({
        **{name: getattr(group, name) for name in (
            'psychometric', 'chronometric', 'chronometric_curves',
            'cohort_tests', 'cohort_means', 'cohort_pairs')},
        **decoding_tables(group.decoder),
    }, result_paths(data_dir))
    config_path = write_run_config({
        'trial_criteria': TRIAL_CRITERIA,
        'lapse_prior': PSYCHOMETRIC_LAPSE_PRIOR,
        'features': FEATURES,
        'supplement_features': SUPPLEMENT_FEATURES,
        'n_sessions': group.recordings['eid'].nunique(),
        'n_mice': group.recordings['subject'].nunique(),
        'n_bootstrap': N_BOOTSTRAP,
        'n_decoding_permutations': N_DECODING_PERMUTATIONS,
        'seed': TASK_PERFORMANCE_SEED,
    }, data_dir)
    print(f"  Run config saved to {config_path}")


def with_cohorts(group: PhotometrySessionGroup,
                 sessions: pd.DataFrame) -> pd.DataFrame:
    """A session-keyed table with each row repeated for every cohort
    (`target_NM`) the session has a fiber in among `group.recordings`."""
    cohorts = group.recordings[['eid', 'target_NM']].drop_duplicates()
    return sessions.merge(cohorts, on='eid')


def save_figure(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, dpi=FIGURE_DPI, bbox_inches='tight')
    plt.close(fig)
    print(f"  Saved {path}")


def plot_curves(curves: pd.DataFrame, y: str, ylabel: str, stem: str,
                figures_dir: Path) -> None:
    """Average session curves into mouse and cohort curves; save one figure
    per cohort (``{stem}_{target_NM}.svg``) and their overlay
    (``{stem}_cohorts.svg``)."""
    mouse, cohort = cohort_curves(curves, 'signed_contrast', y)
    for target_nm in cohort['target_NM'].unique():
        save_figure(plot_cohort_curves(mouse, cohort, target_nm,
                                       'signed_contrast', y, ylabel),
                    figures_dir / f'{stem}_{target_nm}.svg')
    save_figure(plot_cohort_curve_overlay(cohort, 'signed_contrast', y, ylabel),
                figures_dir / f'{stem}_cohorts.svg')


def plot_features(group: PhotometrySessionGroup, figures_dir: Path) -> None:
    """Save one cohort-comparison panel per tested feature
    (``feature_{feature}.svg``): every session, each mouse's mean, the
    model's cohort mean and the cohort test's bootstrap p.

    The two session tables are joined outer, so a session missing one
    table's features still counts toward the other's.
    """
    sessions = with_cohorts(group, group.psychometric.merge(
        group.chronometric.drop(columns='subject'), on='eid', how='outer'))
    p_values = group.cohort_tests.set_index('feature')['p_bootstrap']
    for feature in FEATURES + SUPPLEMENT_FEATURES:
        means = group.cohort_means[group.cohort_means['feature'] == feature]
        save_figure(plot_feature_comparison(sessions, means, feature,
                                            FEATURE_LABELS[feature],
                                            p_values[feature]),
                    figures_dir / f'feature_{feature}.svg')


def plot_decoding(group: PhotometrySessionGroup, figures_dir: Path) -> None:
    """Save the decoder's null distribution with its score and chance
    (``decoding_null.svg``) and its confusion matrix
    (``decoding_confusion.svg``)."""
    decoding = group.decoding.iloc[0]
    save_figure(plot_decoding_null(group.decoding_null['balanced_accuracy'],
                                   decoding['balanced_accuracy'],
                                   decoding['chance'], decoding['p_value']),
                figures_dir / 'decoding_null.svg')
    save_figure(plot_confusion_matrix(group.decoding_confusion),
                figures_dir / 'decoding_confusion.svg')


def plot(group: PhotometrySessionGroup, data_dir: Path,
         figures_dir: Path) -> None:
    """Read the saved result tables onto the group and draw them.

    Reads tables only: no session file is opened and no result is computed.
    The psychometric panels draw each session's fitted curve on
    `PSYCHOMETRIC_CURVE_CONTRASTS`; the chronometric panels its median
    response time per signed contrast. The feature panels and the decoding
    panels follow.
    """
    for name, frame in read_result_frames(group, result_paths(data_dir)).items():
        setattr(group, name, frame)

    plot_curves(psychometric_curves(with_cohorts(group, group.psychometric),
                                    PSYCHOMETRIC_CURVE_CONTRASTS),
                'p_right', 'P(choose right)', 'psychometric', figures_dir)
    plot_curves(with_cohorts(group, group.chronometric_curves),
                'median_response_time', 'Median response time (s)',
                'chronometric', figures_dir)
    plot_features(group, figures_dir)
    plot_decoding(group, figures_dir)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--process', action='store_true',
                      help='fit, test and decode, and write every result '
                           'table; draw nothing')
    mode.add_argument('--plot', action='store_true',
                      help='read the saved result tables and draw every '
                           'figure; compute nothing. With neither flag, '
                           'process and then plot')
    args = parser.parse_args(argv)
    if not (args.process or args.plot):
        args.process = args.plot = True
    return args


def main(argv=None) -> None:
    args = parse_args(argv)
    data_dir, figures_dir = output_dirs()

    print(f"Loading sessions from {SESSIONS_FPATH}")
    group = PhotometrySessionGroup.from_catalog(
        pd.read_parquet(SESSIONS_FPATH), one=_get_default_connection(),
        h5_dir=SESSIONS_H5_DIR)
    group.filter_sessions(session_types=('biased', 'ephys'))
    recordings = group.recordings
    print(f"  Sessions: {recordings['eid'].nunique()}, "
          f"mice: {recordings['subject'].nunique()}")

    if args.process:
        process(group, data_dir)
    if args.plot:
        plot(group, data_dir, figures_dir)


if __name__ == '__main__':
    main()
