"""Tests for dataset overview helper functions."""
from unittest.mock import MagicMock

import numpy as np
import pandas as pd

from iblnm.config import SESSION_GROUPS, SUBJECTS_TO_EXCLUDE, VALID_TARGETNMS
from iblnm.data import PhotometrySessionGroup
from iblnm.util import concat_logs, label_session_groups, LOG_COLUMNS
from iblnm.validation import make_log_entry
from scripts.dataset_overview import flow_counts, pack_sessions


def _flow_catalog():
    """One fiber per session, each session leaving the flow at a known step."""
    def row(eid, day_n, session_type='biased', subject='A', target='VTA-DA',
            errors=(), hour=9, min_peak_val=np.nan):
        return {'eid': eid, 'subject': subject, 'day_n': day_n,
                'start_time': f'2026-01-{day_n + 1:02d}T{hour:02d}:00:00',
                'session_type': session_type, 'brain_region': ['VTA'],
                'hemisphere': ['l'], 'target_NM': [target],
                'logged_errors': list(errors), 'min_peak_val': min_peak_val}

    return pd.DataFrame([
        row('excluded', 0, subject=SUBJECTS_TO_EXCLUDE[0]),
        row('bad_target', 1, target='XX-DA'),
        row('histology', 2, session_type='histology'),
        row('blank', 3, session_type=''),
        row('habituation', 4, session_type='habituation'),
        row('raw', 5, errors=['MissingRawData']),
        row('late', 6, hour=9),
        row('early', 6, hour=8),
        row('training', 7, session_type='training'),
        row('posed', 8, min_peak_val=0.7),
    ])


class TestFlowCounts:

    def test_counts_each_recording_at_its_first_step(self):
        """Excluded subject, bad target and histology fall before the start;
        the later of a same-day pair leaves as a duplicate; survivors split by
        group and by min_peak_val > 0.5, NaN counting as no pose."""
        group = PhotometrySessionGroup(
            label_session_groups(_flow_catalog(), SESSION_GROUPS),
            one=MagicMock())
        group.filter_sessions(targetnms=VALID_TARGETNMS, photometry_qc=False,
                              exclude_eids=False, min_performance=False,
                              required_contrasts=False)

        n_start, steps, splits = flow_counts(group)

        assert n_start == 7
        assert steps == [
            ('invalid session type', 1), ('habituation', 1), ('passive', 0),
            ('other task', 0), ('missing raw data', 1), ('not extracted', 0),
            ('insufficient trials', 0), ('bad trial data', 0),
            ('band inversion', 0), ('duplicate session', 1)]
        assert splits == {'training': {'pose': 0, 'no pose': 1},
                          'proficient': {'pose': 1, 'no pose': 1}}


class TestPackSessions:

    def test_sessions_packed_left_rows_grouped_by_target(self):
        """Each fiber's sessions take columns 0, 1, ... in date order; rows
        follow TARGETNM2POSITION, then the subject's first session."""
        recordings = pd.DataFrame({
            'subject': ['B', 'A', 'A', 'C'],
            'brain_region': ['DR', 'VTA', 'VTA', 'VTA'],
            'hemisphere': ['l', 'r', 'r', 'l'],
            'target_NM': ['DR-5HT', 'VTA-DA', 'VTA-DA', 'VTA-DA'],
            'start_time': ['2026-01-01', '2026-03-09', '2026-01-05',
                           '2026-02-01'],
        })

        packed, row_order = pack_sessions(recordings)

        assert list(packed['packed_n']) == [0, 1, 0, 0]
        assert list(row_order) == ['A VTA-r', 'C VTA-l', 'B DR-l']


class TestConcatLogsIntegration:
    """Tests for concat_logs used in dataset_overview context."""

    def test_upstream_logs_concatenated(self):
        """Upstream script logs are concatenated without information loss."""
        log1 = pd.DataFrame({
            'eid': ['a'], 'error_type': ['ValueError'],
            'error_message': ['bad data'], 'traceback': [None],
        })
        log2 = pd.DataFrame({
            'eid': ['b'], 'error_type': ['KeyError'],
            'error_message': ['missing key'], 'traceback': [None],
        })
        result = concat_logs([log1, log2])

        assert len(result) == 2
        assert list(result.columns) == LOG_COLUMNS

    def test_flag_errors_mixed_with_upstream(self):
        """Flag-derived errors are concatenated with upstream logs."""
        upstream = pd.DataFrame({
            'eid': ['a'], 'error_type': ['ValueError'],
            'error_message': ['bad'], 'traceback': [None],
        })
        flag_entries = [
            make_log_entry('b', error_type='MissingRawTask', error_message='has_raw_task=False'),
            make_log_entry('c', error_type='BandInversion', error_message='n_band_inversions > 0'),
        ]
        df_flags = pd.DataFrame(flag_entries)
        result = concat_logs([upstream, df_flags])

        assert len(result) == 3
        assert set(result['error_type']) == {'ValueError', 'MissingRawTask', 'BandInversion'}

    def test_same_eid_multiple_errors(self):
        """A session can have errors from multiple sources."""
        log1 = pd.DataFrame({
            'eid': ['a'], 'error_type': ['ValueError'],
            'error_message': ['bad data'], 'traceback': [None],
        })
        log2 = pd.DataFrame({
            'eid': ['a'], 'error_type': ['MissingRawTask'],
            'error_message': ['has_raw_task=False'], 'traceback': [None],
        })
        result = concat_logs([log1, log2])

        assert len(result) == 2
        assert (result['eid'] == 'a').all()

    def test_empty_upstream_with_flags(self):
        """Works when upstream logs are empty but flag errors exist."""
        flag_entries = [
            make_log_entry('a', error_type='MissingExtractedTask', error_message='has_extracted_task=False'),
        ]
        result = concat_logs([pd.DataFrame(columns=LOG_COLUMNS), pd.DataFrame(flag_entries)])

        assert len(result) == 1
        assert result.iloc[0]['error_type'] == 'MissingExtractedTask'
