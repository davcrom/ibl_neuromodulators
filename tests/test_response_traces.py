"""Tests for scripts/response_traces.py, the cross-population trace grid."""
import pandas as pd

from scripts.response_traces import cohort_labels, column_cell


def test_column_cell_takes_each_column_from_its_window_and_outcome():
    def window(name):
        return pd.DataFrame({
            'target_NM': ['VTA-DA', 'VTA-DA', 'DR-5HT'],
            'feedbackType': [1, -1, 1],
            'mean': [f'{name} VTA-DA reward', f'{name} VTA-DA omission',
                     f'{name} DR-5HT reward'],
        })
    traces = {'stimulus': window('stimulus'), 'feedback': window('feedback')}
    picked = {column: column_cell(traces, 'VTA-DA', column)['mean'].tolist()
              for column in ('stimulus onset', 'reward', 'omission')}
    assert picked == {'stimulus onset': ['stimulus VTA-DA reward'],
                      'reward': ['feedback VTA-DA reward'],
                      'omission': ['feedback VTA-DA omission']}


def test_cohort_labels_name_target_genotypes_and_counts():
    cohort = pd.DataFrame({
        'target_NM': ['LC-NE'] * 3,
        'eid': ['a', 'a', 'b'],
        'subject': ['m1', 'm1', 'm2'],
        'line': ['Ai148xTh', 'Ai148xTh', 'Ai148xDbh'],
    })
    assert cohort_labels(cohort) == {
        'target': 'LC-NE',
        'genotype': 'DbH-Cre × Ai148\nTH-Cre × Ai148',
        'counts': '2 sessions, 2 mice'}
