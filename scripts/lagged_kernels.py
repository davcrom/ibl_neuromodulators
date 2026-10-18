"""COSYNE bottom row from lagged-regression response kernels (exploratory).

Reruns panels F and H of the COSYNE 2027 figure on response kernels a
collaborator fitted per session, fiber and DDM state, in place of
``ddm_hmm_cca.py``'s per-(fiber, state) OLS coefficients.

Inputs: ``results/lagged-regression/{window}.csv`` (one table per kernel
window), ``config.DDM_HMM_RESULTS_DIR / 'encoding_values.parquet'`` (each DDM
state's ``k`` and ``PC1``) and the session catalog and store, read through
``PhotometrySessionGroup`` for scope and ``hemisphere`` only.

The collaborator names states by ranking ``k`` within mouse; those names are
mapped back to the DDM state index, so states match the abstract's.

Spec: ``specs/lagged-kernel-states.md``.
"""
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from iblnm.analysis import paule_mandel_tau2
from iblnm.config import RESULTS_DIR

KERNEL_DIR = RESULTS_DIR / 'lagged-regression'
KERNEL_WINDOWS = ('baseline', 'stimulus', 'movement', 'rewarded', 'unrewarded')
# The collaborator's state names, in order of within-mouse rank of the DDM
# drift gain k, descending.
STATE_NAMES = ('engaged', 'intermediate', 'disengaged')
# The columns identifying one session's recording in one DDM state.
SESSION_STATE_KEYS = ['eid', 'brain_region', 'subject', 'target_NM',
                      'hemisphere', 'state', 'PC1']


def read_kernels(kernel_dir: Path = KERNEL_DIR) -> dict[str, pd.DataFrame]:
    """Each window's kernel table, ``split`` as str (keeps ``-0.0`` apart)."""
    return {window: pd.read_csv(kernel_dir / f'{window}.csv', dtype={'split': str})
            for window in KERNEL_WINDOWS}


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
    uncertainty. ``keys`` is ``[*FIBER_KEYS, 'state', 'PC1']``, plus
    ``'contrast_label'`` for the stimulus window.
    """
    return _combine(kernels, keys, paule_mandel_tau2)


def signed_contrast(split: pd.Series) -> pd.Series:
    """The signed contrast in each ``split``, as str so ``-0.0`` ≠ ``0.0``."""
    return split.str.split('signed_contrast=').str[1]
