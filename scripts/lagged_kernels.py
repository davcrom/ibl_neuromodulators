"""COSYNE bottom row from lagged-regression response kernels (exploratory).

Reruns panels F and H of the COSYNE 2027 figure on response kernels a
collaborator fitted per session, fiber and DDM state, in place of
``ddm_hmm_cca.py``'s per-(fiber, state) OLS coefficients.

Inputs: ``results/lagged-regression/{window}.csv`` (one table per kernel
window), ``config.DDM_HMM_RESULTS_DIR / 'encoding_values.parquet'`` (each DDM
state's ``k`` and ``PC1``) and the session catalog and store, read through
``PhotometrySessionGroup`` for scope and ``hemisphere`` only.

Outputs: ``results/lagged-kernels/states.parquet`` (features per window,
fiber and state), ``results/lagged-kernels/pc1_rho.csv`` (within-fiber ρ of
each feature against PC1) and ``figures/lagged-kernels/pc1_panel.svg``,
``pc1_contrast.svg`` (panels F and H).

Run as ``python -m scripts.lagged_kernels [--plot-only]``.

The collaborator names states by ranking ``k`` within mouse; those names are
mapped back to the DDM state index, so states match the abstract's.

Spec: ``specs/lagged-kernel-states.md``.
"""
import argparse
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from matplotlib import pyplot as plt

from iblnm.analysis import add_fdr_qvalues, paule_mandel_tau2
from iblnm.config import (
    DDM_HMM_RESULTS_DIR, PREDICTOR_TRANSFORMS, PROJECT_ROOT, RESULTS_DIR,
    SESSIONS_FPATH, SESSIONS_H5_DIR, STATE_RANK_COLORS, TARGETNM_COLORS,
)
from iblnm.data import PhotometrySessionGroup
from iblnm.vis import draw_state_encoding_panel, plot_pc1_panel
from scripts.ddm_hmm_cca import (
    CONTRAST_PANEL_TARGETS, FIBER_KEYS, N_PERMUTATIONS, SEED, _fiber_ids,
    _permuted_rho,
)
from scripts.ddm_hmm_overview import engagement_ranks

KERNEL_DIR = RESULTS_DIR / 'lagged-regression'
RESULTS_DIR_OUT = RESULTS_DIR / 'lagged-kernels'
FIGURES_DIR_OUT = PROJECT_ROOT / 'figures/lagged-kernels'
KERNEL_WINDOWS = ('baseline', 'stimulus', 'movement', 'rewarded', 'unrewarded')
# Panel F: window -> (feature -> column label).
PANEL_FEATURES = {'baseline': {'level': 'level'},
                  'stimulus': {'level': 'level', 'contrast': 'contrast'},
                  'movement': {'level': 'level'},
                  'feedback': {'level': 'level', 'outcome': 'outcome'}}
# The features of each window in the fiber-state table, each tested against PC1.
WINDOW_FEATURES = {window: list(features)
                   for window, features in PANEL_FEATURES.items()}
# The collaborator's state names, in order of within-mouse rank of the DDM
# drift gain k, descending.
STATE_NAMES = ('engaged', 'intermediate', 'disengaged')
# The columns identifying one session's recording in one DDM state.
SESSION_STATE_KEYS = ['eid', 'brain_region', 'subject', 'target_NM',
                      'hemisphere', 'state', 'PC1']
# The columns identifying one fiber in one DDM state, sessions pooled.
FIBER_STATE_KEYS = [*FIBER_KEYS, 'state', 'PC1']
# The stimulus fit has three coefficients; fewer cells leave it unidentified.
MIN_CONTRAST_CELLS = 3


def read_kernels(kernel_dir: Path = KERNEL_DIR) -> dict[str, pd.DataFrame]:
    """Each window's kernel table, ``split`` as str (keeps ``-0.0`` apart).

    Rows with zero uncertainty are dropped: ridge returns exactly 0 ± 0 only
    for a regressor with no trials, so they are missing cells, not zero
    responses, and would take infinite weight in the pooling.
    """
    tables = {window: pd.read_csv(kernel_dir / f'{window}.csv', dtype={'split': str})
              for window in KERNEL_WINDOWS}
    return {window: table[table['uncertainty'] > 0]
            for window, table in tables.items()}


def scope_kernels(kernels: pd.DataFrame, recordings: pd.DataFrame) -> pd.DataFrame:
    """Keep kernel rows of in-scope recordings, adding each fiber's ``hemisphere``.

    ``recordings`` is ``group.recordings`` after the filters; a blank
    ``hemisphere`` (midline fiber) is kept as ``''``.
    """
    return kernels.merge(recordings[['eid', 'brain_region', 'hemisphere']],
                         on=['eid', 'brain_region'])


def state_index(values: pd.DataFrame) -> pd.DataFrame:
    """Map each mouse's kernel state names onto its DDM state indices.

    Parameters
    ----------
    values : pandas.DataFrame
        ``encoding_values.parquet`` rows: ``mouse``, ``state``, ``k``,
        ``PC1``; a (mouse, state) may repeat.

    Returns
    -------
    pandas.DataFrame
        One row per (mouse, state): ``subject``, ``name``, ``state``, ``PC1``.
        ``name`` is ``STATE_NAMES`` at the state's within-mouse rank of ``k``,
        descending; a mouse with fewer states takes the leading names.
    """
    states = values[['mouse', 'state', 'k', 'PC1']].drop_duplicates(['mouse', 'state'])
    rank = states.groupby('mouse')['k'].rank(method='first', ascending=False)
    return pd.DataFrame({
        'subject': states['mouse'],
        'name': rank.astype(int).map(dict(enumerate(STATE_NAMES, start=1))),
        'state': states['state'],
        'PC1': states['PC1'],
    }).reset_index(drop=True)


def assign_states(kernels: pd.DataFrame, index: pd.DataFrame) -> pd.DataFrame:
    """Replace kernel state names by the DDM ``state`` index and add ``PC1``.

    Rows whose name the mouse's ``state_index`` lacks are dropped.
    """
    return (kernels.rename(columns={'state': 'name'})
            .merge(index, on=['subject', 'name'])
            .drop(columns='name'))


def precision_mean(values, variances, tau2: float = 0.0) -> tuple[float, float]:
    """Precision-weighted mean of estimates and its standard error.

    Weights are 1 / (variance + tau2): ``tau2 = 0`` is the fixed-effect
    (inverse-variance) mean, a Paule-Mandel τ² the random-effects one. The
    standard error is (Σ weights)^(−1/2).
    """
    weights = 1 / (np.asarray(variances, dtype=float) + tau2)
    return float(np.average(values, weights=weights)), float(weights.sum() ** -0.5)


def _combine(kernels: pd.DataFrame, keys: list[str],
             tau2: Callable[[np.ndarray, np.ndarray], float]) -> pd.DataFrame:
    """One ``precision_mean`` row per ``keys`` group, τ² from ``tau2(values, variances)``."""
    def combine(rows: pd.DataFrame) -> pd.Series:
        variances = rows['uncertainty'].to_numpy() ** 2
        values = rows['value'].to_numpy()
        return pd.Series(precision_mean(values, variances, tau2(values, variances)),
                         index=['value', 'uncertainty'])
    return (kernels.groupby(keys, dropna=False)[['value', 'uncertainty']]
            .apply(combine).reset_index())


def combine_contrasts(kernels: pd.DataFrame) -> pd.DataFrame:
    """Collapse each session-state's signed-contrast rows by fixed-effect weighting.

    One row per (``eid``, ``brain_region``, ``subject``, ``target_NM``,
    ``hemisphere``, ``state``, ``PC1``) with its ``value`` and
    ``uncertainty``; ``split`` is dropped.
    """
    return _combine(kernels, SESSION_STATE_KEYS, lambda values, variances: 0.0)


def combine_sessions(kernels: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Collapse sessions per ``keys`` group by random-effects weighting.

    τ² is ``paule_mandel_tau2`` of the group's values and squared
    uncertainties, so a one-session group returns its own value and
    uncertainty. ``keys`` is ``FIBER_STATE_KEYS``, plus
    ``'contrast_label'`` for the stimulus window.
    """
    return _combine(kernels, keys, paule_mandel_tau2)


def signed_contrast(split: pd.Series) -> pd.Series:
    """The signed contrast in each ``split``, as str so ``-0.0`` ≠ ``0.0``."""
    return split.str.split('signed_contrast=').str[1]


def stimulus_design(cells: pd.DataFrame) -> pd.DataFrame:
    """Intercept, contrast and side columns for one fiber-state's contrast cells.

    Coded as the abstract's OLS: ``contrast`` is
    ``PREDICTOR_TRANSFORMS['contrast']`` of |signed contrast|, centered over
    these cells; ``side`` is ``PREDICTOR_TRANSFORMS['side']``, +0.5 contra /
    −0.5 ipsi to the fiber's ``hemisphere``. A ``contrast_label`` starting
    with ``-`` is a left stimulus (so ``'-0.0'`` is left); contra is right
    for hemisphere ``'l'`` or blank, left for ``'r'``, as
    ``task.add_relative_contrast``.
    """
    labels = cells['contrast_label']
    contra = labels.str.startswith('-') == (cells['hemisphere'] == 'r')
    return pd.DataFrame({
        'Intercept': 1.0,
        'contrast': PREDICTOR_TRANSFORMS['contrast'][0](labels.astype(float).abs()),
        'side': PREDICTOR_TRANSFORMS['side'][0](contra.map({True: 'contra', False: 'ipsi'})),
    }, index=cells.index)


def stimulus_features(cells: pd.DataFrame) -> pd.Series | None:
    """Level and contrast slope of one fiber-state's stimulus kernels.

    Weighted least squares of ``value`` on ``stimulus_design``, weights
    1/``uncertainty``². ``cells`` holds one row per contrast cell:
    ``contrast_label`` (str), ``value``, ``uncertainty``, ``hemisphere``.
    Returns ``level`` (intercept), ``level_se``, ``contrast``,
    ``contrast_se``; None with fewer than ``MIN_CONTRAST_CELLS`` cells.
    """
    if len(cells) < MIN_CONTRAST_CELLS:
        return None
    fit = sm.WLS(cells['value'], stimulus_design(cells),
                 weights=cells['uncertainty'] ** -2).fit()
    return pd.Series({'level': fit.params['Intercept'], 'level_se': fit.bse['Intercept'],
                      'contrast': fit.params['contrast'], 'contrast_se': fit.bse['contrast']})


def feedback_features(rewarded: pd.DataFrame, unrewarded: pd.DataFrame) -> pd.DataFrame:
    """Feedback ``level`` and ``outcome`` per fiber-state from its two outcomes.

    ``rewarded`` (r) and ``unrewarded`` (u) are ``combine_sessions`` output
    keyed by ``FIBER_STATE_KEYS``. ``level`` = (r + u)/2 and ``outcome`` =
    r − u, standard errors propagated as independent. A fiber-state missing
    either outcome has no row.
    """
    both = rewarded.merge(unrewarded, on=FIBER_STATE_KEYS, suffixes=('_r', '_u'))
    combined_se = np.hypot(both['uncertainty_r'], both['uncertainty_u'])
    return both[FIBER_STATE_KEYS].assign(
        level=(both['value_r'] + both['value_u']) / 2, level_se=combined_se / 2,
        outcome=both['value_r'] - both['value_u'], outcome_se=combined_se)


def _stimulus_rows(stimulus: pd.DataFrame) -> pd.DataFrame:
    """``stimulus_features`` per fiber-state over its session-pooled contrast cells."""
    cells = combine_sessions(
        stimulus.assign(contrast_label=signed_contrast(stimulus['split'])),
        [*FIBER_STATE_KEYS, 'contrast_label'])
    features = {key: stimulus_features(group)
                for key, group in cells.groupby(FIBER_STATE_KEYS, dropna=False)}
    return pd.DataFrame(
        [(*key, *row) for key, row in features.items() if row is not None],
        columns=[*FIBER_STATE_KEYS, 'level', 'level_se', 'contrast', 'contrast_se'])


def _level_rows(combined: pd.DataFrame) -> pd.DataFrame:
    """A combined ``value``/``uncertainty`` frame as ``level``/``level_se``."""
    return combined.rename(columns={'value': 'level', 'uncertainty': 'level_se'})


def fiber_state_rows(kernels: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Every window's features per (fiber, state), stacked into one table.

    ``kernels`` maps each of ``KERNEL_WINDOWS`` to its kernel rows, scoped and
    with DDM states assigned. Baseline is collapsed over contrasts and then
    over sessions; stimulus is pooled over sessions per contrast and fitted by
    ``stimulus_features``; movement and the two outcomes are pooled over
    sessions, the outcomes then joined by ``feedback_features``.

    Returns one row per (``window``, fiber, state): ``window`` ∈ {baseline,
    stimulus, movement, feedback}, ``FIBER_STATE_KEYS``, each feature and its
    ``{feature}_se``, NaN where the window lacks the feature.
    """
    def pool(window: str) -> pd.DataFrame:
        return combine_sessions(kernels[window], FIBER_STATE_KEYS)

    windows = {
        'baseline': _level_rows(combine_sessions(combine_contrasts(kernels['baseline']),
                                                 FIBER_STATE_KEYS)),
        'stimulus': _stimulus_rows(kernels['stimulus']),
        'movement': _level_rows(pool('movement')),
        'feedback': feedback_features(pool('rewarded'), pool('unrewarded')),
    }
    return (pd.concat(windows, names=['window'])
            .reset_index('window').reset_index(drop=True))


def pc1_correlations(rows: pd.DataFrame, n_permutations: int = N_PERMUTATIONS,
                     seed: int = SEED) -> pd.DataFrame:
    """Within-fiber Spearman ρ of every window's features against PC1.

    Mirrors ``ddm_hmm_cca.pair_correlations`` over ``WINDOW_FEATURES``: per
    (window, cohort) and feature, ``_permuted_rho`` against ``PC1`` over the
    rows that carry the feature, the null reassigning PC1 among each mouse's
    states. q is Benjamini–Hochberg within each cohort across every window.
    Every cohort is tested whatever its size; an undefined ρ stays NaN.

    Parameters
    ----------
    rows : pandas.DataFrame
        ``fiber_state_rows`` output: ``window``, ``FIBER_STATE_KEYS`` and the
        ``WINDOW_FEATURES`` columns.
    n_permutations : int
        Draws in each pair's null.
    seed : int
        Seed of each pair's draws.

    Returns
    -------
    pandas.DataFrame
        One row per (window, target_NM, feature): ``window``, ``target_NM``,
        ``feature``, ``param`` (``'PC1'``), ``rho``, ``p_value``, ``q_value``.
    """
    pairs = pd.DataFrame([
        dict(zip(['window', 'target_NM', 'feature', 'param', 'rho', 'p_value'],
                 [window, target_nm, feature, 'PC1', *_permuted_rho(
                     cohort.dropna(subset=feature).reset_index(drop=True),
                     feature, 'PC1', n_permutations, seed)]))
        for (window, target_nm), cohort in rows.groupby(['window', 'target_NM'])
        for feature in WINDOW_FEATURES[window]])
    return add_fdr_qvalues(pairs, group_cols=['target_NM'])


def write_tables(rows: pd.DataFrame, pairs: pd.DataFrame,
                 results_dir: Path = RESULTS_DIR_OUT) -> None:
    """Write the fiber-state rows to ``states.parquet`` and the ρ table to
    ``pc1_rho.csv`` in ``results_dir``, creating it."""
    results_dir.mkdir(parents=True, exist_ok=True)
    rows.to_parquet(results_dir / 'states.parquet', index=False)
    pairs.to_csv(results_dir / 'pc1_rho.csv', index=False)


def plot_pc1_contrast(rows: pd.DataFrame) -> plt.Figure:
    """Panel H: stimulus contrast coefficient against PC1, one axes per
    ``CONTRAST_PANEL_TARGETS`` cohort, each with its own y-range.

    One line per fiber over its states, points colored by the state's
    within-mouse PC1 rank (``ddm_hmm_overview.engagement_ranks``). ``rows`` is
    ``fiber_state_rows`` output; only its stimulus rows are drawn.
    """
    stimulus = rows[rows['window'] == 'stimulus']
    ranks = engagement_ranks(stimulus.rename(columns={'subject': 'mouse'}))
    cells = stimulus.assign(
        recording=_fiber_ids(stimulus), value=stimulus['contrast'],
        point_color=stimulus.merge(
            ranks.rename(columns={'mouse': 'subject'}),
            on=['subject', 'state'], how='left')['rank'].set_axis(
                stimulus.index).map(lambda r: STATE_RANK_COLORS[r - 1]))
    fig, axes = plt.subplots(1, len(CONTRAST_PANEL_TARGETS), squeeze=False,
                             figsize=(3.2 * len(CONTRAST_PANEL_TARGETS), 3.2),
                             layout='constrained')
    for ax, target_nm in zip(axes[0], CONTRAST_PANEL_TARGETS):
        cell = cells[cells['target_NM'] == target_nm]
        draw_state_encoding_panel(ax, cell, 'PC1', 'black',
                                  dict.fromkeys(cell['recording'], 'o'),
                                  cell['point_color'])
        ax.axhline(0, color='gray', linestyle='--', linewidth=0.5)
        ax.set_title(target_nm, color=TARGETNM_COLORS[target_nm])
    axes[0, 0].set_ylabel('Contrast coefficient')
    fig.supxlabel('PC1: disengagement')
    return fig


def plot_figures(results_dir: Path = RESULTS_DIR_OUT,
                 figures_dir: Path = FIGURES_DIR_OUT) -> None:
    """Draw panel F (``pc1_panel.svg``) and panel H (``pc1_contrast.svg``)
    into ``figures_dir`` from the tables ``write_tables`` left in
    ``results_dir``."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    panel = plot_pc1_panel(pd.read_csv(results_dir / 'pc1_rho.csv'),
                           PANEL_FEATURES)
    # Tilt the window titles: the one-column blocks are too narrow for them.
    for ax in panel.axes[:len(PANEL_FEATURES)]:
        ax.title.set(rotation=30, ha='left', x=0.0)
    figures = {
        'pc1_panel': panel,
        'pc1_contrast': plot_pc1_contrast(
            pd.read_parquet(results_dir / 'states.parquet')),
    }
    for name, fig in figures.items():
        fig.savefig(figures_dir / f'{name}.svg', bbox_inches='tight')
        plt.close(fig)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--plot-only', action='store_true',
        help="redraw the figures from the saved tables without recomputing")
    return parser.parse_args(argv)


def main(one=None, plot_only: bool = False) -> None:
    """Write both tables over the neural pass's recordings, then draw panels
    F and H; ``plot_only`` skips straight to the figures.

    The group is scoped as ``ddm_hmm_cca.main``'s neural pass and used for its
    recordings only, so ``one`` is passed through and never called.
    """
    if not plot_only:
        group = PhotometrySessionGroup.from_catalog(
            pd.read_parquet(SESSIONS_FPATH), one=one, h5_dir=SESSIONS_H5_DIR)
        group.filter_sessions(session_types=('biased', 'ephys'))
        group.deduplicate()
        index = state_index(pd.read_parquet(
            DDM_HMM_RESULTS_DIR / 'encoding_values.parquet'))
        kernels = {window: assign_states(scope_kernels(table, group.recordings), index)
                   for window, table in read_kernels().items()}
        rows = fiber_state_rows(kernels)
        pairs = pc1_correlations(rows)
        write_tables(rows, pairs)
        print(f"Wrote {len(rows)} (window, fiber, state) rows and {len(pairs)} "
              f"ρ tests to {RESULTS_DIR_OUT}")
        print(rows.drop_duplicates(FIBER_KEYS).groupby('target_NM').size()
              .rename('fibers').to_string())
    plot_figures()
    print(f"Wrote figures to {FIGURES_DIR_OUT}")


if __name__ == '__main__':
    main(plot_only=parse_args().plot_only)
