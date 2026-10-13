"""Tests for iblnm.data module."""
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from unittest.mock import MagicMock, patch

from iblnm.config import REQUIRED_CONTRASTS, WHEEL_FS
from iblnm.data import WHEEL_LABEL
from iblnm.util import LOG_COLUMNS, contrast_transform

# =============================================================================
# Exception Tests
# =============================================================================

class TestCustomExceptions:
    """Custom exception classes exist and behave correctly."""

    def test_insufficient_trials_is_exception(self):
        from iblnm.validation import InsufficientTrials
        assert issubclass(InsufficientTrials, Exception)

    def test_block_structure_bug_is_exception(self):
        from iblnm.validation import BlockStructureBug
        assert issubclass(BlockStructureBug, Exception)

    def test_incomplete_event_times_is_exception(self):
        from iblnm.validation import IncompleteEventTimes
        assert issubclass(IncompleteEventTimes, Exception)

    def test_incomplete_event_times_stores_missing_events(self):
        from iblnm.validation import IncompleteEventTimes
        exc = IncompleteEventTimes(['goCue_times', 'feedback_times'])
        assert exc.missing_events == ['goCue_times', 'feedback_times']
        assert 'goCue_times' in str(exc)

    def test_trials_not_in_photometry_time_is_exception(self):
        from iblnm.validation import TrialsNotInPhotometryTime
        assert issubclass(TrialsNotInPhotometryTime, Exception)

    def test_missing_extracted_data_is_exception(self):
        from iblnm.validation import MissingExtractedData
        assert issubclass(MissingExtractedData, Exception)

    def test_missing_raw_data_is_exception(self):
        from iblnm.validation import MissingRawData
        assert issubclass(MissingRawData, Exception)

    def test_band_inversion_is_exception(self):
        from iblnm.validation import BandInversion
        assert issubclass(BandInversion, Exception)

    def test_early_samples_is_exception(self):
        from iblnm.validation import EarlySamples
        assert issubclass(EarlySamples, Exception)


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def mock_session_series():
    """Mock session metadata."""
    return pd.Series({
        'eid': 'test-eid-123',
        'subject': 'test_mouse',
        'start_time': '2024-01-01T10:00:00',
        'number': 1,
        'lab': 'test_lab',
        'projects': ['test_project'],
        'url': 'https://example.com',
        'session_n': 1,
        'task_protocol': 'test_protocol',
        'session_type': 'training',
    })


@pytest.fixture
def mock_photometry_data():
    """Synthetic photometry data with known bleaching and correlation."""
    np.random.seed(42)
    t = np.linspace(0, 600, 18000)  # 30 min at ~30 Hz

    # Known bleaching decay: tau = 300
    # Use low noise so exponential fit recovers tau accurately
    bleaching = 1000 * np.exp(-t / 300)
    noise_gcamp = 1 * np.random.randn(len(t))  # Low noise for accurate tau recovery

    gcamp = pd.DataFrame({
        'VTA': bleaching + noise_gcamp + 500,
    }, index=t)

    # Isosbestic: correlated with GCaMP bleaching (same decay, different scale)
    noise_iso = 0.5 * np.random.randn(len(t))
    iso = pd.DataFrame({
        'VTA': 0.8 * bleaching + noise_iso + 400,
    }, index=t)

    return {'GCaMP': gcamp, 'Isosbestic': iso}


@pytest.fixture
def mock_photometry_session(mock_session_series, mock_photometry_data, tmp_path):
    """PhotometrySession with injected mock data, writing into tmp_path.

    `filepath` is redirected away from SESSIONS_H5_DIR because the load
    methods write the products they build — a test calling `preprocess`
    would otherwise land in the real store.
    """
    from iblnm.data import PhotometrySession

    mock_one = MagicMock()
    session = PhotometrySession(mock_session_series, one=mock_one, load_data=False)
    session.filepath = tmp_path / f'{session.eid}.h5'

    # Inject mock photometry
    session.photometry = mock_photometry_data

    return session

@pytest.fixture
def minimal_session_series():
    """Minimal session metadata — only fields available from REST list."""
    return pd.Series({
        'eid': 'test-eid-minimal',
        'subject': 'test_mouse',
        'start_time': '2024-01-01T10:00:00',
        'number': 1,
    })


@pytest.fixture
def full_session_series():
    """Full session metadata — all SESSION_SCHEMA fields populated."""
    return pd.Series({
        'eid': 'test-eid-full',
        'subject': 'test_mouse',
        'start_time': '2024-01-01T10:00:00',
        'number': 1,
        'lab': 'test_lab',
        'projects': ['test_project'],
        'url': 'https://example.com',
        'session_n': 3,
        'task_protocol': '_iblrig_tasks_biasedChoiceWorld',
        'session_type': 'biased',
        'NM': 'DA',
        'strain': 'Thy1-GCaMP6s',
        'line': 'Thy1',
        'genotype': ['Thy1-GCaMP6s/wt'],
        'users': ['user1', 'user2'],
        'end_time': '2024-01-01T11:00:00',
        'brain_region': ['VTA', 'SNc'],
        'hemisphere': ['l', 'r'],
        'target_NM': ['VTA-DA', 'SNc-DA'],
        'datasets': ['_ibl_trials.table.pqt'],
        'session_length': 3600,
        'day_n': 5,
    })


# =============================================================================
# Init and Serialization Tests
# =============================================================================

class TestInit:
    """Tests for PhotometrySession.__init__."""

    def test_minimal_init(self, minimal_session_series):
        """Init with only required fields; optional fields get defaults."""
        from iblnm.data import PhotometrySession
        mock_one = MagicMock()
        ps = PhotometrySession(minimal_session_series, one=mock_one, load_data=False)

        assert ps.eid == 'test-eid-minimal'
        assert ps.subject == 'test_mouse'
        assert ps.number == 1
        # Optional fields should have safe defaults
        assert ps.task_protocol == ''
        assert ps.session_type == ''
        assert ps.NM is None
        assert ps.strain is None
        assert ps.line is None
        assert ps.genotype == []
        assert ps.users == []
        assert ps.end_time is None
        assert ps.brain_region == []
        assert ps.hemisphere == []
        assert ps.target_NM == []
        assert ps.datasets == []
        assert ps.session_length is None
        assert ps.day_n is None
        assert ps.errors == []

    def test_init_sets_default_filepath(self, minimal_session_series):
        """filepath defaults to SESSIONS_H5_DIR / {eid}.h5 on init."""
        from iblnm.data import PhotometrySession
        from iblnm.config import SESSIONS_H5_DIR
        mock_one = MagicMock()
        ps = PhotometrySession(minimal_session_series, one=mock_one, load_data=False)
        assert ps.filepath == SESSIONS_H5_DIR / 'test-eid-minimal.h5'

    def test_full_init(self, full_session_series):
        """Init with all fields populated."""
        from iblnm.data import PhotometrySession
        mock_one = MagicMock()
        ps = PhotometrySession(full_session_series, one=mock_one, load_data=False)

        assert ps.eid == 'test-eid-full'
        assert ps.strain == 'Thy1-GCaMP6s'
        assert ps.line == 'Thy1'
        assert ps.genotype == ['Thy1-GCaMP6s/wt']
        assert ps.NM == 'DA'
        assert ps.users == ['user1', 'user2']
        assert ps.end_time == '2024-01-01T11:00:00'
        assert ps.target_NM == ['VTA-DA', 'SNc-DA']
        assert ps.session_length == 3600
        assert ps.day_n == 5
        assert ps.session_type == 'biased'
        assert ps.task_protocol == '_iblrig_tasks_biasedChoiceWorld'

    def test_errors_initialized_empty(self, mock_session_series):
        """errors list is initialized empty."""
        from iblnm.data import PhotometrySession
        mock_one = MagicMock()
        ps = PhotometrySession(mock_session_series, one=mock_one, load_data=False)
        assert ps.errors == []
        assert isinstance(ps.errors, list)

    def test_scalar_region_fields_normalized_to_lists(self):
        """Scalar region fields (a recording row) become length-1 lists."""
        from iblnm.data import PhotometrySession
        recording_row = pd.Series({
            'eid': 'test-eid-rec',
            'subject': 'test_mouse',
            'start_time': '2024-01-01T10:00:00',
            'number': 1,
            'brain_region': 'VTA',
            'hemisphere': 'l',
            'target_NM': 'VTA-DA',
        })
        mock_one = MagicMock()
        ps = PhotometrySession(recording_row, one=mock_one, load_data=False)
        assert ps.brain_region == ['VTA']
        assert ps.hemisphere == ['l']
        assert ps.target_NM == ['VTA-DA']

    def test_data_attributes_absent_until_loaded(self, minimal_session_series):
        """A data attribute exists only once that product has been built.

        The load methods guard on the attribute being there, so a session that
        has fetched nothing must carry none of them — including the ones the
        loader parent declares as dataclass fields.
        """
        from iblnm.data import PhotometrySession
        ps = PhotometrySession(minimal_session_series, one=MagicMock(),
                               load_data=False)
        for attribute in ('trials', 'performance', 'neurophotometrics',
                          'neurophotometrics_qc', 'photometry_responses',
                          'photometry_qc', 'wheel_position', 'wheel_velocity',
                          'wheel_responses', 'pose', 'pose_times',
                          'motion_energy', 'movement_signals',
                          'movement_responses', 'pose_xcorr'):
            assert not hasattr(ps, attribute), attribute

    def test_init_without_one(self, full_session_series):
        """Constructing with no ONE connection populates all metadata."""
        from iblnm.data import PhotometrySession
        ps = PhotometrySession(full_session_series)

        assert ps.one is None
        assert ps.eid == 'test-eid-full'
        assert ps.subject == 'test_mouse'
        assert ps.brain_region == ['VTA', 'SNc']
        assert ps.hemisphere == ['l', 'r']
        assert ps.target_NM == ['VTA-DA', 'SNc-DA']


@pytest.fixture
def stored_session(minimal_session_series, tmp_path):
    """Session whose H5 file is built by hand, with a group-writing helper."""
    import h5py
    from iblnm.data import PhotometrySession

    ps = PhotometrySession(minimal_session_series)
    ps.filepath = tmp_path / f'{ps.eid}.h5'

    def write(path, data=True):
        """Create `path` in the session's H5 file, with data unless told not to."""
        with h5py.File(ps.filepath, 'a') as h5:
            group = h5.require_group(path)
            if data:
                group.create_dataset('values', data=np.arange(3.0))

    return ps, write


class TestStoredProductExists:
    """Tests for PhotometrySession.stored_product_exists."""

    def test_absent_when_file_missing(self, stored_session):
        """No H5 file at all means every product is absent."""
        ps, _ = stored_session
        assert not ps.filepath.exists()
        assert not ps.stored_product_exists('trials/table')

    def test_absent_when_modality_group_missing(self, stored_session):
        """A file holding other modalities still reports this one absent."""
        ps, write = stored_session
        write('trials/table')
        assert not ps.stored_product_exists('photometry/preprocessed')

    def test_absent_when_product_group_missing(self, stored_session):
        """The modality exists but not this product under it."""
        ps, write = stored_session
        write('photometry/VTA/preprocessed')
        assert not ps.stored_product_exists('photometry/responses')

    def test_present_for_unlabelled_product(self, stored_session):
        """A product with no label level is found directly under its modality."""
        ps, write = stored_session
        write('trials/table')
        assert ps.stored_product_exists('trials/table')

    def test_present_for_labelled_product(self, stored_session):
        """A labelled product is found by walking the label level."""
        ps, write = stored_session
        write('photometry/VTA/raw/qc')
        write('photometry/SNc/raw/qc')
        assert ps.stored_product_exists('photometry/raw/qc')

    def test_present_for_a_group_carrying_only_attrs(self, stored_session):
        """QC products are flat attrs with no datasets, and still count."""
        import h5py
        ps, _ = stored_session
        with h5py.File(ps.filepath, 'a') as h5:
            h5.require_group('video/times/qc').attrs['framerate_from_tpts'] = 60.0
        assert ps.stored_product_exists('video/times/qc')

    def test_absent_for_a_container_holding_only_a_subgroup(self, stored_session):
        """`photometry/{region}/raw` with `store_raw` off holds only its qc/."""
        ps, write = stored_session
        write('photometry/VTA/raw/qc')
        assert not ps.stored_product_exists('photometry/raw')

    def test_absent_for_a_group_carrying_only_an_old_stamp(self, stored_session):
        """A stamp left by an earlier version is not data: the product is absent."""
        import h5py
        import json
        ps, write = stored_session
        write('photometry/VTA/raw', data=False)
        with h5py.File(ps.filepath, 'a') as h5:
            h5['photometry/VTA/raw'].attrs['spec_json'] = json.dumps({'fs': 30})
        assert not ps.stored_product_exists('photometry/raw')


class TestLoadingPrimitives:
    """Round-trip tests for the three save/load pairs keyed by data structure."""

    @pytest.fixture
    def writing_session(self, minimal_session_series, tmp_path):
        """Session with an H5 path to write the primitives into."""
        from iblnm.data import PhotometrySession
        ps = PhotometrySession(minimal_session_series)
        ps.filepath = tmp_path / f'{ps.eid}.h5'
        return ps

    def test_time_series_roundtrip_series(self, writing_session):
        """A time-indexed Series survives the round trip as float64."""
        import h5py
        from iblnm.data import _load_time_series, _save_time_series
        ps = writing_session
        signal = pd.Series(np.array([1.0, 2.5, -3.25]),
                           index=np.array([0.0, 0.1, 0.2]))

        with h5py.File(ps.filepath, 'w') as h5:
            _save_time_series(h5.create_group('photometry/VTA/preprocessed'),
                              signal)
        with h5py.File(ps.filepath, 'r') as h5:
            out = _load_time_series(h5['photometry/VTA/preprocessed'])

        assert isinstance(out, pd.Series)
        assert out.dtype == np.float64
        np.testing.assert_array_equal(out.index.values, signal.index.values)
        np.testing.assert_array_equal(out.values, signal.values)

    def test_time_series_roundtrip_dataframe(self, writing_session):
        """A multi-column time-indexed DataFrame survives with its columns."""
        import h5py
        from iblnm.data import _load_time_series, _save_time_series
        ps = writing_session
        frame = pd.DataFrame(
            {'VTA': [1.0, 2.0, 3.0], 'SNc': [-1.0, -2.0, -3.0]},
            index=np.array([0.0, 0.1, 0.2]),
        )

        with h5py.File(ps.filepath, 'w') as h5:
            _save_time_series(h5.create_group('photometry/preprocessed'),
                              frame)
        with h5py.File(ps.filepath, 'r') as h5:
            out = _load_time_series(h5['photometry/preprocessed'])

        assert isinstance(out, pd.DataFrame)
        pd.testing.assert_frame_equal(out[frame.columns], frame)

    def test_time_series_save_is_found_by_the_presence_check(self, writing_session):
        """What the save writes is what `stored_product_exists` looks for."""
        import h5py
        from iblnm.data import _save_time_series
        ps = writing_session
        signal = pd.Series([1.0, 2.0], index=[0.0, 0.1])

        with h5py.File(ps.filepath, 'w') as h5:
            _save_time_series(h5.create_group('photometry/VTA/preprocessed'),
                              signal)

        assert ps.stored_product_exists('photometry/preprocessed')

    def test_peri_event_matrix_roundtrip(self, writing_session):
        """A DataArray(event, trial, time) survives with its coords intact.

        Trial coords are non-contiguous integers: the trial axis is keyed by
        the raw ONE trials-table index, so extraction that drops trials leaves
        gaps that must not be re-indexed away.
        """
        import h5py
        from iblnm.data import _load_peri_event_matrix, _save_peri_event_matrix
        ps = writing_session
        trials = np.array([0, 3, 7, 12])
        responses = xr.DataArray(
            np.arange(2 * 4 * 5, dtype=np.float64).reshape(2, 4, 5),
            dims=['event', 'trial', 'time'],
            coords={'event': ['stimOnTrigger_times', 'feedback_times'],
                    'trial': trials,
                    'time': np.linspace(-0.2, 0.8, 5)},
        )

        with h5py.File(ps.filepath, 'w') as h5:
            _save_peri_event_matrix(h5.create_group('photometry/VTA/responses'),
                                    responses)
        with h5py.File(ps.filepath, 'r') as h5:
            out = _load_peri_event_matrix(h5['photometry/VTA/responses'])

        xr.testing.assert_allclose(out.sortby('event'), responses.sortby('event'))
        np.testing.assert_array_equal(out.coords['trial'].values, trials)
        assert ps.stored_product_exists('photometry/responses')

    def test_scalars_roundtrip_with_nan(self, writing_session):
        """A flat scalar mapping survives as attrs, NaN included.

        A metric that could not be computed is stored as NaN rather than
        omitted, so the reader must not confuse it with a missing key.
        """
        import h5py
        from iblnm.data import _load_scalars, _save_scalars
        ps = writing_session
        qc = {'n_unique_samples_GCaMP': 0.031,
              'median_absolute_deviance_GCaMP': np.nan,
              'ar_score_GCaMP': -1.5}

        with h5py.File(ps.filepath, 'w') as h5:
            _save_scalars(h5.create_group('photometry/VTA/raw/qc'), qc)
        with h5py.File(ps.filepath, 'r') as h5:
            out = _load_scalars(h5['photometry/VTA/raw/qc'])

        assert set(out) == set(qc)
        assert np.isnan(out['median_absolute_deviance_GCaMP'])
        assert out['n_unique_samples_GCaMP'] == pytest.approx(0.031)
        assert out['ar_score_GCaMP'] == pytest.approx(-1.5)
        assert ps.stored_product_exists('photometry/raw/qc')


class TestStoreRawGating:
    """`config.store_raw` decides whether the raw/ groups are written at all."""

    @pytest.fixture
    def raw_session(self, mock_session_series, mock_photometry_data, tmp_path):
        """Session holding raw photometry bands and one region's raw QC."""
        from iblnm.data import PhotometrySession
        session = PhotometrySession(mock_session_series, one=MagicMock(),
                                    load_data=False)
        session.filepath = tmp_path / f'{session.eid}.h5'
        session.photometry = dict(mock_photometry_data)
        session.photometry_qc = {'VTA': {'n_unique_samples_GCaMP': 0.5}}
        return session

    def test_photometry_raw_absent_but_qc_stored_when_off(self, raw_session):
        """Raw bands are dropped; the QC scored from them is kept regardless."""
        raw_session.save_h5(groups=['photometry'])

        assert not raw_session.stored_product_exists('photometry/raw')
        assert raw_session.stored_product_exists('photometry/raw/qc')

    def test_photometry_raw_roundtrips_when_on(self, raw_session, monkeypatch,
                                               mock_session_series,
                                               mock_photometry_data):
        """Flipping the constant stores each band, stamped, and reads it back."""
        from iblnm.data import PhotometrySession
        monkeypatch.setattr('iblnm.data.store_raw', True)
        raw_session.save_h5(groups=['photometry'])

        assert raw_session.stored_product_exists('photometry/raw')
        fresh = PhotometrySession(mock_session_series, one=MagicMock(),
                                  load_data=False)
        fresh.load_h5(raw_session.filepath)
        for band, frame in mock_photometry_data.items():
            pd.testing.assert_frame_equal(fresh.photometry[band], frame)

    def test_wheel_raw_gated(self, raw_session, monkeypatch,
                             mock_session_series):
        """The encoder position is written only with the constant flipped on."""
        from iblnm.data import PhotometrySession
        raw_session.wheel_position = pd.Series([0.0, 0.1, 0.3],
                                               index=[0.0, 0.5, 1.7])
        raw_session.save_h5(groups=['wheel'])
        assert not raw_session.stored_product_exists('wheel/raw')

        monkeypatch.setattr('iblnm.data.store_raw', True)
        raw_session.save_h5(groups=['wheel'])
        assert raw_session.stored_product_exists('wheel/raw')

        fresh = PhotometrySession(mock_session_series, one=MagicMock(),
                                  load_data=False)
        fresh.load_h5(raw_session.filepath)
        pd.testing.assert_series_equal(fresh.wheel_position,
                                       raw_session.wheel_position)

    def test_load_raw_wheel_reads_stored_position_without_fetching(
            self, raw_session, monkeypatch, mock_session_series):
        """Stored encoder samples make the raw wheel readable without Alyx."""
        from iblnm.data import PhotometrySession
        monkeypatch.setattr('iblnm.data.store_raw', True)
        raw_session.wheel_position = pd.Series([0.0, 0.1, 0.3],
                                               index=[0.0, 0.5, 1.7])
        raw_session.save_h5(groups=['wheel'])

        fresh = PhotometrySession(mock_session_series, one=MagicMock(),
                                  load_data=False)
        fresh.filepath = raw_session.filepath
        position = fresh.load_raw_wheel()

        fresh.one.load_object.assert_not_called()
        pd.testing.assert_series_equal(position, raw_session.wheel_position)

    def test_load_raw_wheel_fetches_when_position_not_stored(
            self, raw_session, mock_session_series):
        """With the encoder samples dropped, the same read goes back to Alyx."""
        from iblnm.data import PhotometrySession
        raw_session.wheel_position = pd.Series([0.0, 0.1, 0.3],
                                               index=[0.0, 0.5, 1.7])
        raw_session.save_h5(groups=['wheel'])

        fresh = PhotometrySession(mock_session_series, one=MagicMock(),
                                  load_data=False)
        fresh.filepath = raw_session.filepath
        fresh.one.load_object.return_value = {'position': [0.0, 0.2],
                                              'timestamps': [0.0, 0.4]}
        position = fresh.load_raw_wheel()

        assert fresh.one.load_object.call_count == 1
        pd.testing.assert_series_equal(
            position, pd.Series([0.0, 0.2], index=[0.0, 0.4]))

    def test_video_raw_datasets_gated(self, raw_session, monkeypatch,
                                      mock_session_series):
        """Each of the three independently-fetched video datasets is gated."""
        from iblnm.data import PhotometrySession
        products = ('video/times', 'video/pose', 'video/motion_energy')
        pose = pd.DataFrame({'paw_l_x': [1.0, 2.0, 3.0],
                             'paw_l_likelihood': [0.9, 0.8, 0.99]})
        raw_session.pose_times = np.array([0.0, 0.05, 0.10])
        raw_session.pose = pose
        raw_session.motion_energy = np.array([0.5, 1.5, 2.5])
        raw_session.save_h5(groups=['video'])
        assert not any(raw_session.stored_product_exists(p) for p in products)

        monkeypatch.setattr('iblnm.data.store_raw', True)
        raw_session.save_h5(groups=['video'])
        assert all(raw_session.stored_product_exists(p) for p in products)

        fresh = PhotometrySession(mock_session_series, one=MagicMock(),
                                  load_data=False)
        fresh.load_h5(raw_session.filepath)
        np.testing.assert_array_equal(fresh.pose_times, raw_session.pose_times)
        pd.testing.assert_frame_equal(fresh.pose[pose.columns], pose)
        np.testing.assert_array_equal(fresh.motion_energy,
                                      raw_session.motion_energy)

    @pytest.fixture
    def counted_fetch(self, monkeypatch, mock_photometry_data):
        """Patch the Alyx photometry fetch; returns the list of trips made."""
        from iblphotometry.fpio import PhotometrySessionLoader
        fetches = []

        def fake_fetch(session, **kwargs):
            fetches.append(kwargs)
            session.photometry.update(mock_photometry_data)

        monkeypatch.setattr(PhotometrySessionLoader, 'load_photometry',
                            fake_fetch)
        return fetches

    def test_load_photometry_reads_stored_raw_without_fetching(
            self, raw_session, monkeypatch, mock_session_series, counted_fetch):
        """Stored raw is enough to rebuild the preprocessed signal offline."""
        from iblnm.data import PhotometrySession
        monkeypatch.setattr('iblnm.data.store_raw', True)
        raw_session.save_h5(groups=['photometry'])

        fresh = PhotometrySession(mock_session_series, one=MagicMock(),
                                  load_data=False)
        fresh.filepath = raw_session.filepath
        signal = fresh.load_photometry()

        assert counted_fetch == []
        assert list(signal.columns) == ['VTA']

    def test_load_photometry_fetches_when_raw_not_stored(
            self, raw_session, mock_session_series, counted_fetch):
        """With the raw dropped, the same rebuild goes back to Alyx."""
        from iblnm.data import PhotometrySession
        raw_session.save_h5(groups=['photometry'])

        fresh = PhotometrySession(mock_session_series, one=MagicMock(),
                                  load_data=False)
        fresh.filepath = raw_session.filepath
        fresh.load_photometry()

        assert len(counted_fetch) == 1


class TestToDict:
    """Tests for PhotometrySession.to_dict and to_series."""

    def test_to_dict_includes_all_metadata(self, full_session_series):
        """to_dict includes all metadata fields."""
        from iblnm.data import PhotometrySession
        mock_one = MagicMock()
        ps = PhotometrySession(full_session_series, one=mock_one, load_data=False)
        d = ps.to_dict()

        assert d['eid'] == 'test-eid-full'
        assert d['subject'] == 'test_mouse'
        assert d['strain'] == 'Thy1-GCaMP6s'
        assert d['line'] == 'Thy1'
        assert d['genotype'] == ['Thy1-GCaMP6s/wt']
        assert d['NM'] == 'DA'
        assert d['brain_region'] == ['VTA', 'SNc']
        assert d['hemisphere'] == ['l', 'r']
        assert d['target_NM'] == ['VTA-DA', 'SNc-DA']
        assert d['users'] == ['user1', 'user2']
        assert d['session_type'] == 'biased'
        assert d['datasets'] == ['_ibl_trials.table.pqt']
        assert d['session_length'] == 3600

    def test_to_series_roundtrip(self, full_session_series):
        """to_series produces a Series that can reconstruct the session."""
        from iblnm.data import PhotometrySession
        mock_one = MagicMock()
        ps1 = PhotometrySession(full_session_series, one=mock_one, load_data=False)
        s = ps1.to_series()
        ps2 = PhotometrySession(s, one=mock_one, load_data=False)

        assert ps2.eid == ps1.eid
        assert ps2.strain == ps1.strain
        assert ps2.brain_region == ps1.brain_region
        assert ps2.target_NM == ps1.target_NM
        assert ps2.session_type == ps1.session_type


# =============================================================================
# H5 Metadata and Error Persistence Tests
# =============================================================================

class TestH5Metadata:
    """Tests for metadata save/load in H5."""

    def test_save_load_default_to_filepath(self, full_session_series, tmp_path):
        """save_h5/load_h5 with no fpath use self.filepath."""
        from iblnm.data import PhotometrySession
        mock_one = MagicMock()
        ps = PhotometrySession(full_session_series, one=mock_one, load_data=False)
        ps.filepath = tmp_path / f'{ps.eid}.h5'

        ps.save_h5(groups=['metadata'])
        ps2 = PhotometrySession(full_session_series, one=mock_one, load_data=False)
        ps2.filepath = ps.filepath
        ps2.strain = None
        ps2.load_h5(groups=['metadata'])

        assert ps2.strain == ps.strain

    def test_save_load_metadata_roundtrip(self, full_session_series, tmp_path):
        """Metadata survives H5 roundtrip with all field types."""
        from iblnm.data import PhotometrySession
        mock_one = MagicMock()
        ps = PhotometrySession(full_session_series, one=mock_one, load_data=False)
        fpath = tmp_path / f'{ps.eid}.h5'

        ps.save_h5(fpath, groups=['metadata'])
        ps2 = PhotometrySession(full_session_series, one=mock_one, load_data=False)
        # Clear fields that should be restored from H5
        ps2.strain = None
        ps2.brain_region = []
        ps2.load_h5(fpath, groups=['metadata'])

        assert ps2.eid == ps.eid
        assert ps2.subject == ps.subject
        assert ps2.strain == 'Thy1-GCaMP6s'
        assert ps2.line == 'Thy1'
        assert ps2.genotype == ['Thy1-GCaMP6s/wt']
        assert ps2.NM == 'DA'
        assert ps2.brain_region == ['VTA', 'SNc']
        assert ps2.hemisphere == ['l', 'r']
        assert ps2.target_NM == ['VTA-DA', 'SNc-DA']
        assert ps2.users == ['user1', 'user2']
        assert ps2.session_type == 'biased'
        assert ps2.session_length == 3600
        assert ps2.day_n == 5
        assert ps2.number == 1

    def test_save_metadata_creates_metadata_group(self, full_session_series, tmp_path):
        """H5 file contains a /metadata group."""
        import h5py
        from iblnm.data import PhotometrySession
        mock_one = MagicMock()
        ps = PhotometrySession(full_session_series, one=mock_one, load_data=False)
        fpath = tmp_path / f'{ps.eid}.h5'

        ps.save_h5(fpath, groups=['metadata'])
        with h5py.File(fpath, 'r') as f:
            assert 'metadata' in f
            assert f['metadata'].attrs['eid'] == 'test-eid-full'
            assert f['metadata'].attrs['strain'] == 'Thy1-GCaMP6s'
            # List fields stored as datasets
            assert list(f['metadata']['brain_region'][:]) == [b'VTA', b'SNc']

    def test_load_metadata_backward_compat(self, mock_session_series, tmp_path):
        """load_h5 with groups=['metadata'] on old H5 (no /metadata) is a no-op."""
        import h5py
        from iblnm.data import PhotometrySession
        mock_one = MagicMock()
        fpath = tmp_path / 'old.h5'
        # Create old-style H5 with root attrs only
        with h5py.File(fpath, 'w') as f:
            f.attrs['eid'] = 'test-eid-123'
        ps = PhotometrySession(mock_session_series, one=mock_one, load_data=False)
        ps.load_h5(fpath, groups=['metadata'])  # should not raise
        assert ps.eid == 'test-eid-123'

    def test_metadata_none_values_handled(self, minimal_session_series, tmp_path):
        """None scalar values are stored and restored correctly."""
        from iblnm.data import PhotometrySession
        mock_one = MagicMock()
        ps = PhotometrySession(minimal_session_series, one=mock_one, load_data=False)
        fpath = tmp_path / f'{ps.eid}.h5'

        ps.save_h5(fpath, groups=['metadata'])
        ps2 = PhotometrySession(minimal_session_series, one=mock_one, load_data=False)
        ps2.load_h5(fpath, groups=['metadata'])
        assert ps2.strain is None
        assert ps2.brain_region == []

    def test_load_metadata_keeps_session_value_when_file_empty(
            self, minimal_session_series, tmp_path):
        """An empty stored field leaves the session's own value standing."""
        from iblnm.data import PhotometrySession
        mock_one = MagicMock()
        ps = PhotometrySession(minimal_session_series, one=mock_one, load_data=False)
        fpath = tmp_path / f'{ps.eid}.h5'
        ps.save_h5(fpath, groups=['metadata'])

        ps2 = PhotometrySession(minimal_session_series, one=mock_one, load_data=False)
        ps2.strain = 'Thy1-GCaMP6s'
        ps2.brain_region = ['LC']
        ps2.load_h5(fpath, groups=['metadata'])

        assert ps2.strain == 'Thy1-GCaMP6s'
        assert ps2.brain_region == ['LC']

    def test_load_metadata_fills_empty_session_field(
            self, minimal_session_series, tmp_path):
        """An empty session field takes the stored value."""
        from iblnm.data import PhotometrySession
        mock_one = MagicMock()
        ps = PhotometrySession(minimal_session_series, one=mock_one, load_data=False)
        ps.strain = 'Thy1-GCaMP6s'
        ps.brain_region = ['LC']
        fpath = tmp_path / f'{ps.eid}.h5'
        ps.save_h5(fpath, groups=['metadata'])

        ps2 = PhotometrySession(minimal_session_series, one=mock_one, load_data=False)
        ps2.load_h5(fpath, groups=['metadata'])

        assert ps2.strain == 'Thy1-GCaMP6s'
        assert ps2.brain_region == ['LC']

    def test_load_metadata_raises_on_list_conflict(
            self, minimal_session_series, tmp_path):
        """Two populated, disagreeing list fields are a conflict, not a fill."""
        from iblnm.data import PhotometrySession
        from iblnm.validation import MetadataMismatch
        mock_one = MagicMock()
        ps = PhotometrySession(minimal_session_series, one=mock_one, load_data=False)
        ps.brain_region = ['VTA']
        fpath = tmp_path / f'{ps.eid}.h5'
        ps.save_h5(fpath, groups=['metadata'])

        ps2 = PhotometrySession(minimal_session_series, one=mock_one, load_data=False)
        ps2.brain_region = ['DR']
        with pytest.raises(MetadataMismatch):
            ps2.load_h5(fpath, groups=['metadata'])

    def test_load_metadata_raises_on_scalar_conflict(
            self, minimal_session_series, tmp_path):
        """Two populated, disagreeing scalar fields are a conflict."""
        from iblnm.data import PhotometrySession
        from iblnm.validation import MetadataMismatch
        mock_one = MagicMock()
        ps = PhotometrySession(minimal_session_series, one=mock_one, load_data=False)
        ps.NM = 'DA'
        fpath = tmp_path / f'{ps.eid}.h5'
        ps.save_h5(fpath, groups=['metadata'])

        ps2 = PhotometrySession(minimal_session_series, one=mock_one, load_data=False)
        ps2.NM = 'NE'
        with pytest.raises(MetadataMismatch):
            ps2.load_h5(fpath, groups=['metadata'])

    def test_genotype_list_roundtrip(self, tmp_path):
        """genotype (a list from Alyx) survives H5 save/load and from_h5."""
        from iblnm.data import PhotometrySession
        mock_one = MagicMock()
        row = pd.Series({
            'eid': 'gt-test', 'subject': 'ZFM-01',
            'start_time': '2024-01-01T10:00:00', 'number': 1,
            'genotype': ['ChAT-IRES-Cre +/-', 'Ai148-G6f +/-'],
        })
        ps = PhotometrySession(row, one=mock_one, load_data=False)
        assert ps.genotype == ['ChAT-IRES-Cre +/-', 'Ai148-G6f +/-']

        fpath = tmp_path / 'gt-test.h5'
        ps.save_h5(fpath, groups=['metadata'])

        # load_h5 path
        ps2 = PhotometrySession(row, one=mock_one, load_data=False)
        ps2.genotype = []
        ps2.load_h5(fpath, groups=['metadata'])
        assert ps2.genotype == ['ChAT-IRES-Cre +/-', 'Ai148-G6f +/-']

        # from_h5 path (no ONE)
        ps3 = PhotometrySession.from_h5(fpath)
        assert ps3.genotype == ['ChAT-IRES-Cre +/-', 'Ai148-G6f +/-']

    def test_genotype_empty_list_roundtrip(self, tmp_path):
        """Empty genotype list survives H5 roundtrip."""
        from iblnm.data import PhotometrySession
        mock_one = MagicMock()
        row = pd.Series({
            'eid': 'gt-empty', 'subject': 'ZFM-01',
            'start_time': '2024-01-01T10:00:00', 'number': 1,
            'genotype': [],
        })
        ps = PhotometrySession(row, one=mock_one, load_data=False)
        assert ps.genotype == []

        fpath = tmp_path / 'gt-empty.h5'
        ps.save_h5(fpath, groups=['metadata'])

        ps2 = PhotometrySession.from_h5(fpath)
        assert ps2.genotype == []


class TestLogError:
    """Tests for PhotometrySession.log_error."""

    def test_log_error_accumulates(self, mock_session_series):
        """Multiple errors are accumulated in order."""
        from iblnm.data import PhotometrySession
        from iblnm.validation import InvalidStrain, InvalidLine
        mock_one = MagicMock()
        ps = PhotometrySession(mock_session_series, one=mock_one, load_data=False)

        try:
            raise InvalidStrain("bad strain")
        except InvalidStrain as e:
            ps.log_error(e)
        try:
            raise InvalidLine("bad line")
        except InvalidLine as e:
            ps.log_error(e)

        assert len(ps.errors) == 2
        assert ps.errors[0]['error_type'] == 'InvalidStrain'
        assert ps.errors[1]['error_type'] == 'InvalidLine'
        assert ps.errors[0]['eid'] == 'test-eid-123'

    def test_log_error_records_product(self, mock_session_series):
        """The product being built is carried on the entry; default is None."""
        from iblnm.data import PhotometrySession
        mock_one = MagicMock()
        ps = PhotometrySession(mock_session_series, one=mock_one, load_data=False)

        try:
            raise ValueError("pose failed")
        except ValueError as e:
            ps.log_error(e, product='video/pose')
        try:
            raise ValueError("no product")
        except ValueError as e:
            ps.log_error(e)

        assert ps.errors[0]['product'] == 'video/pose'
        assert ps.errors[1]['product'] is None

    def test_log_error_preserves_traceback(self, mock_session_series):
        """Traceback string is captured."""
        from iblnm.data import PhotometrySession
        mock_one = MagicMock()
        ps = PhotometrySession(mock_session_series, one=mock_one, load_data=False)

        try:
            raise ValueError("test error")
        except ValueError as e:
            ps.log_error(e)

        assert ps.errors[0]['traceback'] is not None
        assert 'ValueError' in ps.errors[0]['traceback']

    def test_the_same_failure_is_logged_once(self, mock_session_series):
        """A session reloaded and rebuilt must not stack up one failure.

        The entries a session read out of its file are already on `ps.errors`
        when a build re-attempts the product, so a failure that recurs would
        otherwise be recorded again on every run.
        """
        from iblnm.data import PhotometrySession
        mock_one = MagicMock()
        ps = PhotometrySession(mock_session_series, one=mock_one, load_data=False)

        for _ in range(2):
            try:
                raise ValueError("same failure")
            except ValueError as e:
                ps.log_error(e, product='photometry')

        assert len(ps.errors) == 1

    def test_the_same_error_from_a_different_place_is_kept(
            self, mock_session_series):
        """Two failures alike in type and message are distinct if raised apart.

        The traceback is what separates them — the same `KeyError` from the
        response cut and from the wheel reduction are different faults.
        """
        from iblnm.data import PhotometrySession
        mock_one = MagicMock()
        ps = PhotometrySession(mock_session_series, one=mock_one, load_data=False)

        def raise_here():
            raise ValueError("same failure")

        def raise_there():
            raise ValueError("same failure")

        for raiser in (raise_here, raise_there):
            try:
                raiser()
            except ValueError as e:
                ps.log_error(e, product='photometry')

        assert len(ps.errors) == 2


class TestClearErrors:
    """A build attempt discards the entries its previous attempt left."""

    def _session_with_two_products_failed(self, series):
        from iblnm.data import PhotometrySession
        ps = PhotometrySession(series, one=MagicMock(), load_data=False)
        for product in ('photometry', 'wheel'):
            try:
                raise ValueError(f'{product} failed')
            except ValueError as e:
                ps.log_error(e, product=product)
        return ps

    def test_one_product_is_cleared_and_the_rest_stand(self, mock_session_series):
        """A pass re-attempting one product leaves the others' entries alone."""
        ps = self._session_with_two_products_failed(mock_session_series)

        ps.clear_errors('photometry')

        assert [e['product'] for e in ps.errors] == ['wheel']

    def test_clearing_without_a_product_empties_the_log(self,
                                                        mock_session_series):
        """`download.py` rebuilds every product, so it owns the whole log."""
        ps = self._session_with_two_products_failed(mock_session_series)

        ps.clear_errors()

        assert ps.errors == []


class TestH5Errors:
    """Tests for error save/load in H5."""

    def test_save_load_errors_roundtrip(self, mock_session_series, tmp_path):
        """Errors survive H5 roundtrip."""
        from iblnm.data import PhotometrySession
        from iblnm.validation import InvalidStrain
        mock_one = MagicMock()
        ps = PhotometrySession(mock_session_series, one=mock_one, load_data=False)
        fpath = tmp_path / f'{ps.eid}.h5'

        try:
            raise InvalidStrain("bad strain")
        except InvalidStrain as e:
            ps.log_error(e)

        ps.save_h5(fpath, groups=['metadata', 'errors'])

        ps2 = PhotometrySession(mock_session_series, one=mock_one, load_data=False)
        ps2.load_h5(fpath, groups=['errors'])
        assert len(ps2.errors) == 1
        assert ps2.errors[0]['error_type'] == 'InvalidStrain'
        assert ps2.errors[0]['error_message'] == 'bad strain'
        assert 'InvalidStrain' in ps2.errors[0]['traceback']

    def test_errors_sort_into_their_product_groups(self, mock_session_series,
                                                   tmp_path):
        """Each entry lands under errors/{product} with all five fields intact."""
        import h5py
        from iblnm.data import PhotometrySession
        from iblnm.validation import MissingRawData, MissingLP
        mock_one = MagicMock()
        ps = PhotometrySession(mock_session_series, one=mock_one, load_data=False)
        fpath = tmp_path / f'{ps.eid}.h5'

        try:
            raise MissingRawData("no photometry")
        except MissingRawData as e:
            ps.log_error(e, product='photometry/raw')
        try:
            raise MissingLP("no pose")
        except MissingLP as e:
            ps.log_error(e, product='video/pose')

        ps.save_h5(fpath, groups=['metadata', 'errors'])

        with h5py.File(fpath, 'r') as f:
            assert f['errors/photometry/raw/error_type'][0].decode() \
                == 'MissingRawData'
            assert f['errors/video/pose/error_type'][0].decode() \
                == 'MissingLP'

        ps2 = PhotometrySession(mock_session_series, one=mock_one, load_data=False)
        ps2.load_h5(fpath, groups=['errors'])
        by_product = {e['product']: e for e in ps2.errors}
        assert set(by_product) == {'photometry/raw', 'video/pose'}
        entry = by_product['photometry/raw']
        assert entry['eid'] == ps.eid
        assert entry['error_type'] == 'MissingRawData'
        assert entry['error_message'] == 'no photometry'
        assert 'MissingRawData' in entry['traceback']

    def test_a_cleared_product_loses_its_group_on_disk(self, mock_session_series,
                                                       tmp_path):
        """The written log is the log held: a fixed product leaves no group.

        `clear_errors` drops the entries in memory; the save has to carry that
        through, or the stored tree keeps reporting a failure that no longer
        happens.
        """
        import h5py
        from iblnm.data import PhotometrySession
        from iblnm.validation import MissingRawData, MissingLP
        mock_one = MagicMock()
        ps = PhotometrySession(mock_session_series, one=mock_one, load_data=False)
        fpath = tmp_path / f'{ps.eid}.h5'

        for product, error in (('photometry', MissingRawData("no photometry")),
                               ('video/pose', MissingLP("no pose"))):
            try:
                raise error
            except Exception as e:
                ps.log_error(e, product=product)
        ps.save_h5(fpath, groups=['metadata', 'errors'])

        ps.clear_errors('photometry')
        ps.save_h5(fpath, groups=['errors'])

        with h5py.File(fpath, 'r') as f:
            assert list(f['errors']) == ['video']

    def test_save_errors_empty_list(self, mock_session_series, tmp_path):
        """Saving with no errors creates empty /errors group."""
        import h5py
        from iblnm.data import PhotometrySession
        mock_one = MagicMock()
        ps = PhotometrySession(mock_session_series, one=mock_one, load_data=False)
        fpath = tmp_path / f'{ps.eid}.h5'

        ps.save_h5(fpath, groups=['metadata', 'errors'])
        with h5py.File(fpath, 'r') as f:
            assert 'errors' in f

        ps2 = PhotometrySession(mock_session_series, one=mock_one, load_data=False)
        ps2.load_h5(fpath, groups=['errors'])
        assert ps2.errors == []

    def test_save_errors_append_mode(self, mock_session_series, tmp_path):
        """Errors can be saved in append mode to existing H5."""
        from iblnm.data import PhotometrySession
        mock_one = MagicMock()
        ps = PhotometrySession(mock_session_series, one=mock_one, load_data=False)
        fpath = tmp_path / f'{ps.eid}.h5'

        # First write metadata
        ps.save_h5(fpath, groups=['metadata'])
        # Then append errors
        try:
            raise ValueError("test")
        except ValueError as e:
            ps.log_error(e)
        ps.save_h5(fpath, groups=['errors'], mode='a')

        ps2 = PhotometrySession(mock_session_series, one=mock_one, load_data=False)
        ps2.load_h5(fpath, groups=['metadata', 'errors'])
        assert ps2.strain is None  # metadata loaded
        assert len(ps2.errors) == 1  # errors loaded

    def test_rebuild_replaces_that_products_group_only(self, mock_session_series,
                                                       tmp_path):
        """Last attempt wins for the rebuilt product; other products survive.

        The second pass opens the file first, as every pipeline pass does, so
        it holds the whole log and clears only the product it re-attempts.
        """
        from iblnm.data import PhotometrySession
        from iblnm.validation import MissingRawData, MissingLP
        mock_one = MagicMock()
        fpath = tmp_path / f"{mock_session_series['eid']}.h5"

        # First pass: photometry/raw and video/pose both fail.
        ps1 = PhotometrySession(mock_session_series, one=mock_one, load_data=False)
        try:
            raise MissingRawData("first attempt")
        except MissingRawData as e:
            ps1.log_error(e, product='photometry/raw')
        try:
            raise MissingLP("no pose")
        except MissingLP as e:
            ps1.log_error(e, product='video/pose')
        ps1.save_h5(fpath, groups=['metadata', 'errors'], mode='w')

        # Second pass: only photometry/raw is retried, and fails differently.
        ps2 = PhotometrySession(mock_session_series, one=mock_one, load_data=False)
        ps2.load_h5(fpath, groups=['errors'])
        ps2.clear_errors('photometry/raw')
        try:
            raise MissingRawData("second attempt")
        except MissingRawData as e:
            ps2.log_error(e, product='photometry/raw')
        ps2.save_h5(fpath, groups=['errors'], mode='a')

        ps3 = PhotometrySession(mock_session_series, one=mock_one, load_data=False)
        ps3.load_h5(fpath, groups=['errors'])
        by_product = {e['product']: e for e in ps3.errors}
        assert len(ps3.errors) == 2
        assert by_product['photometry/raw']['error_message'] == 'second attempt'
        assert by_product['video/pose']['error_message'] == 'no pose'

    def test_error_without_data_group_roundtrips(self, mock_session_series,
                                                 tmp_path):
        """A failed build leaves an error group and no data group."""
        import h5py
        from iblnm.data import PhotometrySession
        from iblnm.validation import MissingLP
        mock_one = MagicMock()
        ps = PhotometrySession(mock_session_series, one=mock_one, load_data=False)
        fpath = tmp_path / f'{ps.eid}.h5'

        try:
            raise MissingLP("no pose")
        except MissingLP as e:
            ps.log_error(e, product='video/pose')
        ps.save_h5(fpath, groups=['metadata', 'errors'])

        with h5py.File(fpath, 'r') as f:
            assert 'errors/video/pose' in f
            assert 'video' not in f

        ps2 = PhotometrySession(mock_session_series, one=mock_one, load_data=False)
        ps2.load_h5(fpath, groups=['errors'])
        assert [e['product'] for e in ps2.errors] == ['video/pose']

    def test_reads_group_written_before_product_field(self, mock_session_series,
                                                      tmp_path):
        """Groups in the store predating the product field still load."""
        import h5py
        from iblnm.data import PhotometrySession
        mock_one = MagicMock()
        fpath = tmp_path / f"{mock_session_series['eid']}.h5"

        with h5py.File(fpath, 'w') as f:
            grp = f.create_group('errors')
            for col, value in [('eid', 'test-eid-123'),
                               ('error_type', 'MissingRawData'),
                               ('error_message', 'no raw data'),
                               ('traceback', '')]:
                grp.create_dataset(col, data=[value],
                                   dtype=h5py.string_dtype())

        ps = PhotometrySession(mock_session_series, one=mock_one, load_data=False)
        ps.load_h5(fpath, groups=['errors'])
        assert len(ps.errors) == 1
        assert ps.errors[0]['error_type'] == 'MissingRawData'
        assert ps.errors[0]['product'] is None

class TestFromAlyx:
    """Tests for PhotometrySession.from_alyx instance method."""

    def _setup_mock_one(self, mock_one):
        """Configure mock ONE to return valid session data."""
        # get_session_dict: sessions/read
        mock_one.alyx.rest.return_value = {
            'users': ['alice'],
            'lab': 'cortexlab',
            'end_time': '2024-01-01T11:00:00',
            'data_dataset_session_related': [
                {'name': '_ibl_trials.table.pqt'},
            ],
        }
        # get_subject_info: subjects/list
        def rest_side_effect(endpoint, action, **kwargs):
            if endpoint == 'subjects':
                return [{
                    'strain': 'Ai148xDATCre',
                    'line': 'Ai148xDat',
                    'genotype': 'Ai148xDATCre/wt',
                }]
            if endpoint == 'sessions' and action == 'read':
                return {
                    'users': ['alice'], 'lab': 'cortexlab',
                    'end_time': '2024-01-01T11:00:00',
                    'data_dataset_session_related': [
                        {'name': '_ibl_trials.table.pqt'},
                    ],
                }
            return []
        mock_one.alyx.rest.side_effect = rest_side_effect
        # get_brain_region: load_dataset, the locations file before the
        # experiment description
        def load_dataset_side_effect(eid, dataset, **kwargs):
            if dataset == 'photometryROI.locations.pqt':
                return pd.DataFrame(
                    {'fiber': ['fiber_VTA'], 'brain_region': ['VTA-l']},
                    index=pd.Index(['Region3G'], name='ROI'),
                )
            return {'devices': {'neurophotometrics': {'fibers': {
                'G0': {'location': 'VTA-l'},
            }}}}
        mock_one.load_dataset.side_effect = load_dataset_side_effect
        # get_datasets: list_datasets
        mock_one.list_datasets.return_value = [
            '_ibl_trials.table.pqt',
            '_iblrig_taskData.raw.jsonable',
        ]

    def test_from_alyx_populates_metadata(self, mock_session_series):
        """from_alyx enriches session with Alyx data."""
        from iblnm.data import PhotometrySession
        mock_one = MagicMock()
        self._setup_mock_one(mock_one)
        ps = PhotometrySession(mock_session_series, one=mock_one, load_data=False)
        ps.from_alyx()

        assert ps.strain == 'Ai148xDATCre'
        assert ps.line == 'Ai148xDat'
        assert ps.genotype == ['Ai148xDATCre/wt']
        assert ps.NM == 'DA'
        assert ps.lab == 'cortexlab'
        assert ps.brain_region == ['VTA-l']

    def test_from_alyx_logs_validation_errors(self, mock_session_series):
        """Validation failures are logged, not raised."""
        from iblnm.data import PhotometrySession
        mock_one = MagicMock()
        self._setup_mock_one(mock_one)
        # Make subject info return unknown strain
        def rest_side_effect(endpoint, action, **kwargs):
            if endpoint == 'subjects':
                return [{
                    'strain': 'UNKNOWN_STRAIN',
                    'line': 'UNKNOWN_LINE',
                    'genotype': 'xx',
                }]
            if endpoint == 'sessions' and action == 'read':
                return {
                    'users': ['alice'], 'lab': 'cortexlab',
                    'end_time': '2024-01-01T11:00:00',
                    'data_dataset_session_related': [],
                }
            return []
        mock_one.alyx.rest.side_effect = rest_side_effect

        ps = PhotometrySession(mock_session_series, one=mock_one, load_data=False)
        ps.from_alyx()

        # Errors logged but not raised
        error_types = [e['error_type'] for e in ps.errors]
        assert 'InvalidStrain' in error_types
        assert 'InvalidLine' in error_types

    def test_from_alyx_returns_self(self, mock_session_series):
        """from_alyx returns self for chaining."""
        from iblnm.data import PhotometrySession
        mock_one = MagicMock()
        self._setup_mock_one(mock_one)
        ps = PhotometrySession(mock_session_series, one=mock_one, load_data=False)
        result = ps.from_alyx()
        assert result is ps


class TestFromH5:
    """Tests for PhotometrySession.from_h5 classmethod."""

    def test_from_h5_restores_metadata(self, full_session_series, tmp_path):
        """from_h5 creates session with correct metadata."""
        from iblnm.data import PhotometrySession
        mock_one = MagicMock()
        ps = PhotometrySession(full_session_series, one=mock_one, load_data=False)
        fpath = tmp_path / f'{ps.eid}.h5'
        ps.save_h5(fpath, groups=['metadata'])

        ps2 = PhotometrySession.from_h5(fpath)
        assert ps2.eid == 'test-eid-full'
        assert ps2.subject == 'test_mouse'
        assert ps2.strain == 'Thy1-GCaMP6s'
        assert ps2.brain_region == ['VTA', 'SNc']
        assert ps2.target_NM == ['VTA-DA', 'SNc-DA']
        assert ps2.session_type == 'biased'
        assert ps2.number == 1

    def test_from_h5_sets_filepath(self, full_session_series, tmp_path):
        """from_h5 sets filepath to the file it loaded from."""
        from iblnm.data import PhotometrySession
        mock_one = MagicMock()
        ps = PhotometrySession(full_session_series, one=mock_one, load_data=False)
        fpath = tmp_path / f'{ps.eid}.h5'
        ps.save_h5(fpath, groups=['metadata'])

        ps2 = PhotometrySession.from_h5(fpath)
        assert ps2.filepath == fpath

    def test_from_h5_restores_errors(self, mock_session_series, tmp_path):
        """from_h5 loads errors from H5."""
        from iblnm.data import PhotometrySession
        mock_one = MagicMock()
        ps = PhotometrySession(mock_session_series, one=mock_one, load_data=False)
        fpath = tmp_path / f'{ps.eid}.h5'
        try:
            raise ValueError("test error")
        except ValueError as e:
            ps.log_error(e)
        ps.save_h5(fpath, groups=['metadata', 'errors'])

        ps2 = PhotometrySession.from_h5(fpath)
        assert len(ps2.errors) == 1
        assert ps2.errors[0]['error_type'] == 'ValueError'

    def test_from_h5_with_one(self, full_session_series, tmp_path):
        """from_h5 accepts an optional ONE connection."""
        from iblnm.data import PhotometrySession
        mock_one = MagicMock()
        ps = PhotometrySession(full_session_series, one=mock_one, load_data=False)
        fpath = tmp_path / f'{ps.eid}.h5'
        ps.save_h5(fpath, groups=['metadata'])

        ps2 = PhotometrySession.from_h5(fpath, one=mock_one)
        assert ps2.one is mock_one

    @pytest.mark.parametrize('with_one', [False, True])
    def test_from_h5_restores_same_metadata_with_or_without_one(
            self, full_session_series, tmp_path, with_one):
        """Metadata read back from H5 matches what was saved, ONE or not."""
        from iblnm.data import PhotometrySession
        ps = PhotometrySession(full_session_series, one=MagicMock(), load_data=False)
        fpath = tmp_path / f'{ps.eid}.h5'
        ps.save_h5(fpath, groups=['metadata'])

        ps2 = PhotometrySession.from_h5(fpath, one=MagicMock() if with_one else None)
        assert ps2.to_dict() == ps.to_dict()

    @pytest.mark.parametrize('with_one', [False, True])
    def test_from_h5_leaves_unstored_products_off_the_session(
            self, full_session_series, tmp_path, with_one):
        """A metadata-only file yields a session carrying no data attributes.

        The load handlers read a mapping per label, and an empty one means the
        file held no such product. Assigning it anyway would leave the session
        holding an empty product its load method would then never build.
        """
        from iblnm.data import PhotometrySession
        ps = PhotometrySession(full_session_series, one=MagicMock(), load_data=False)
        fpath = tmp_path / f'{ps.eid}.h5'
        ps.save_h5(fpath, groups=['metadata'])

        ps2 = PhotometrySession.from_h5(fpath, one=MagicMock() if with_one else None)
        for attribute in ('trials', 'performance', 'photometry_responses',
                          'photometry_qc', 'wheel_responses',
                          'movement_responses'):
            assert not hasattr(ps2, attribute), attribute


# =============================================================================
# Load Method Tests
# =============================================================================

class TestLoadTrials:
    """Tests for PhotometrySession.load_trials."""

    def test_reads_the_stored_table_without_fetching(self, mock_session_series,
                                                     tmp_path):
        """A stored `trials/table` is read off the H5, not refetched from Alyx.

        The load tiers are memory, then the store, then Alyx. Trials are stored
        like every other product, so a session holding one must not go to the
        network for it.
        """
        from iblnm.data import PhotometrySession

        ps = PhotometrySession(mock_session_series, one=MagicMock(),
                               load_data=False)
        ps.filepath = tmp_path / 'session.h5'
        ps.trials = pd.DataFrame({
            'trial': [0, 1],
            'choice': [1, -1],
            'feedbackType': [1, -1],
        })
        ps.save_h5(groups=['trials'])
        del ps.trials

        with patch.object(PhotometrySession, 'fetch_trials',
                          side_effect=AssertionError('fetched from Alyx')):
            trials = ps.load_trials()

        assert list(trials['trial']) == [0, 1]
        assert list(trials['choice']) == [1, -1]
        assert trials is ps.trials

    def test_propagates_exception(self, mock_session_series):
        """load_trials should let exceptions propagate."""
        from iblnm.data import PhotometrySession

        mock_one = MagicMock()
        session = PhotometrySession(mock_session_series, one=mock_one, load_data=False)

        with patch.object(
            PhotometrySession.__bases__[0], 'load_trials',
            side_effect=Exception("ALF object not found")
        ):
            with pytest.raises(Exception, match="ALF object not found"):
                session.load_trials()


class TestFetchTier:
    """The `fetch_*` methods: Alyx in, session attribute out, nothing else."""

    def test_fetch_trials_adds_the_derived_columns(self, mock_session_series):
        """`fetch_trials` is the whole trials fetch, derived columns included."""
        from iblnm.data import PhotometrySession
        session = PhotometrySession(mock_session_series, one=MagicMock(),
                                    load_data=False)
        table = pd.DataFrame({
            'contrastLeft': [0.25, np.nan],
            'contrastRight': [np.nan, 1.0],
            'feedbackType': [1, -1],
        })

        def _populate(*args, **kwargs):
            session.trials = table

        with patch.object(PhotometrySession.__bases__[0], 'load_trials',
                          side_effect=_populate):
            trials = session.fetch_trials()

        assert {'trial', 'stim_side', 'signed_contrast', 'contrast'} <= set(
            trials.columns)
        assert trials is session.trials

    def test_fetch_photometry_refetches_over_a_stored_product(
            self, mock_session_series, mock_photometry_data, tmp_path,
            monkeypatch):
        """A fetch never consults the store, however current the store is."""
        from iblnm.data import PhotometrySession
        monkeypatch.setattr('iblnm.data.store_raw', True)
        session = PhotometrySession(mock_session_series, one=MagicMock(),
                                    load_data=False)
        session.filepath = tmp_path / f'{session.eid}.h5'

        def _populate(*args, **kwargs):
            session.photometry = dict(mock_photometry_data)

        with patch.object(PhotometrySession.__bases__[0], 'load_photometry',
                          side_effect=_populate) as fetch:
            session.load_raw_photometry()
            session.save_h5(groups=['photometry'])
            assert session.stored_product_exists('photometry/raw')
            session.load_raw_photometry()
            assert fetch.call_count == 1
            session.fetch_photometry()
            assert fetch.call_count == 2

    def test_fetch_neurophotometrics_assigns_the_source_table(
            self, mock_session_series):
        """The source table lands on the session, not just in the QC scorer."""
        from iblnm.data import PhotometrySession
        session = PhotometrySession(mock_session_series, one=MagicMock(),
                                    load_data=False)
        raw = pd.DataFrame({'times': [0.0, 1.0], 'signal': [1.0, 2.0]})
        with patch('iblnm.data.from_neurophotometrics_df_to_photometry_df',
                   return_value=raw) as convert:
            table = session.fetch_neurophotometrics()

        convert.assert_called_once()
        assert table is session.neurophotometrics
        assert table.index.name == 'times'


class TestLoadRawPhotometry:
    """Tests for PhotometrySession.load_raw_photometry — the Alyx fetch."""

    def test_populates_raw_bands(self, mock_session_series, mock_photometry_data):
        """The fetched bands land in self.photometry under their band names."""
        from iblnm.data import PhotometrySession

        session = PhotometrySession(mock_session_series, one=MagicMock(),
                                    load_data=False)

        def _populate(*args, **kwargs):
            session.photometry = mock_photometry_data

        with patch.object(PhotometrySession.__bases__[0], 'load_photometry',
                          side_effect=_populate):
            session.load_raw_photometry()

        assert set(session.photometry) == {'GCaMP', 'Isosbestic'}

    def test_propagates_exception(self, mock_session_series):
        """load_raw_photometry should let exceptions propagate."""
        from iblnm.data import PhotometrySession

        mock_one = MagicMock()
        session = PhotometrySession(mock_session_series, one=mock_one, load_data=False)

        with patch.object(
            PhotometrySession.__bases__[0], 'load_photometry',
            side_effect=Exception("No photometry data")
        ):
            with pytest.raises(Exception, match="No photometry data"):
                session.load_raw_photometry()

    def test_no_flat_aliases(self, mock_photometry_session):
        """load_raw_photometry should not create self.channels or self.targets."""
        session = mock_photometry_session
        assert not hasattr(session, 'channels')
        assert not hasattr(session, 'targets')


class TestLoadPhotometry:
    """`load_photometry` returns the preprocessed product, building if absent.

    `load_raw_photometry` is the session's only route to Alyx, so patching it
    both supplies the raw bands and counts the trips a real run would make.
    """

    @pytest.fixture
    def fetching_session(self, mock_session_series, mock_photometry_data, tmp_path):
        """(session, fetch) where `fetch` is the patched Alyx call, un-started."""
        from iblnm.data import PhotometrySession
        session = PhotometrySession(mock_session_series, one=MagicMock(),
                                    load_data=False)
        session.filepath = tmp_path / f'{session.eid}.h5'

        def _populate():
            session.photometry.update(mock_photometry_data)

        return session, patch.object(PhotometrySession, 'load_raw_photometry',
                                     side_effect=_populate)

    def test_builds_and_stores_when_absent(self, fetching_session):
        """With nothing stored, the raw signal is fetched once and written."""
        session, fetch = fetching_session
        with fetch as fetch_mock:
            signal = session.load_photometry()

        assert fetch_mock.call_count == 1
        assert list(signal.columns) == ['VTA']
        assert session.photometry['GCaMP_preprocessed'] is signal
        assert session.stored_product_exists('photometry/preprocessed')

    def test_saves_what_the_extraction_returned(self, fetching_session,
                                                mock_photometry_session):
        """The load is what writes: same signal as the bare extraction, stored."""
        import h5py
        session, fetch = fetching_session
        with fetch:
            loaded = session.load_photometry()

        extracted = mock_photometry_session.extract_preprocessed_photometry()
        np.testing.assert_allclose(loaded['VTA'].values, extracted['VTA'].values)
        with h5py.File(session.filepath, 'r') as h5:
            assert 'photometry/VTA/preprocessed' in h5

    def test_writes_the_diagnostics_as_attrs(self, fetching_session):
        """The diagnostics ride as attrs on the preprocessed group it wrote.

        They describe the preprocessing run, not the raw signal, so they hang
        off `preprocessed/` and leave `qc/` depending only on `raw/`.
        """
        import h5py
        from iblnm.data import _load_scalars
        session, fetch = fetching_session
        with fetch:
            session.load_photometry()

        with h5py.File(session.filepath, 'r') as h5:
            stored = _load_scalars(h5['photometry/VTA/preprocessed'])
        assert set(stored) == {'bleaching_tau', 'iso_correlation'}
        assert stored == pytest.approx(session.preprocessing_diagnostics['VTA'])

    def test_reads_stored_product_without_fetching(self, fetching_session,
                                                   mock_session_series):
        """A second session over the same file reads it and never fetches."""
        from iblnm.data import PhotometrySession
        session, fetch = fetching_session
        with fetch:
            built = session.load_photometry()

        fresh = PhotometrySession(mock_session_series, one=MagicMock(),
                                  load_data=False)
        fresh.filepath = session.filepath
        with patch.object(PhotometrySession, 'load_raw_photometry') as fetch_mock:
            signal = fresh.load_photometry()

        fetch_mock.assert_not_called()
        np.testing.assert_allclose(signal['VTA'].values, built['VTA'].values)
        assert fresh.preprocessing_diagnostics['VTA'] == pytest.approx(
            session.preprocessing_diagnostics['VTA'])

    def test_reads_a_stored_product_built_with_other_parameters(
            self, fetching_session):
        """Parameters differing from config.py do not stop the stored read.

        Files written before this change carry a `spec_json` attr naming the
        parameters that produced them. Nothing compares it against `config.py`
        any more: a stored product is present or absent, so the read returns
        the signal rather than raising.
        """
        import json
        import h5py
        from iblnm.data import PhotometrySession
        session, fetch = fetching_session
        with fetch:
            built = session.load_photometry()
        with h5py.File(session.filepath, 'a') as h5:
            h5['photometry/VTA/preprocessed'].attrs['spec_json'] = json.dumps(
                {'fs': 15})

        # A session holding the signal answers from memory, so the stored copy
        # is only met by one that has to read it.
        fresh = PhotometrySession(session.to_dict(), one=MagicMock(),
                                  load_data=False)
        fresh.filepath = session.filepath
        with patch.object(PhotometrySession, 'load_raw_photometry') as fetch_mock:
            signal = fresh.load_photometry()

        fetch_mock.assert_not_called()
        np.testing.assert_allclose(signal['VTA'].values, built['VTA'].values)
        assert fresh.errors == []

    def test_returns_the_held_signal_without_reading_the_file(self,
                                                              fetching_session):
        """A second load answers from memory: the file it wrote is not needed."""
        session, fetch = fetching_session
        with fetch as fetch_mock:
            signal = session.load_photometry()
            session.filepath.unlink()

            assert session.load_photometry() is signal
        assert fetch_mock.call_count == 1

    def test_never_returns_raw(self, fetching_session, mock_photometry_data):
        """Holding the raw bands is not enough: the fetch failure propagates.

        The raw signal is never a stand-in for the preprocessed one — an
        analysis silently running on raw data is the failure this split exists
        to prevent.
        """
        from iblnm.data import PhotometrySession
        from iblnm.validation import MissingExtractedData
        session, _ = fetching_session
        session.photometry.update(mock_photometry_data)

        with patch.object(PhotometrySession, 'load_raw_photometry',
                          side_effect=MissingExtractedData('photometry.signal.pqt')):
            with pytest.raises(MissingExtractedData):
                session.load_photometry()


# =============================================================================
# Validation Tests
# =============================================================================

class TestValidateNTrials:
    """Tests for PhotometrySession.validate_n_trials."""

    def test_raises_when_insufficient(self, mock_session_series):
        from iblnm.data import PhotometrySession
        from iblnm.validation import InsufficientTrials
        session = PhotometrySession(mock_session_series, one=MagicMock(), load_data=False)
        session.trials = pd.DataFrame({'a': range(50)})  # 50 < MIN_NTRIALS (90)
        with pytest.raises(InsufficientTrials, match='n_trials=50'):
            session.validate_n_trials()

    def test_does_not_raise_when_sufficient(self, mock_session_series):
        from iblnm.data import PhotometrySession
        session = PhotometrySession(mock_session_series, one=MagicMock(), load_data=False)
        session.trials = pd.DataFrame({'a': range(200)})
        session.validate_n_trials()  # should not raise


class TestValidateBlockStructure:
    """Tests for PhotometrySession.validate_block_structure."""

    def test_raises_with_corrupted_blocks(self, mock_session_series):
        """Flipping blocks with JSON mismatch raises BlockStructureBug."""
        from iblnm.data import PhotometrySession
        from iblnm.validation import BlockStructureBug
        series = mock_session_series.copy()
        series['session_type'] = 'biased'
        session = PhotometrySession(series, one=MagicMock(), load_data=False)
        session.trials = pd.DataFrame({'probabilityLeft': np.tile([0.8, 0.2], 50)})

        # JSON says blocks should be [50, 50] — doesn't match trials
        rng = np.random.default_rng(0)
        positions = np.empty(100)
        positions[:50] = rng.choice([-35, 35], size=50, p=[0.8, 0.2])
        positions[50:] = rng.choice([-35, 35], size=50, p=[0.2, 0.8])
        session._block_info = {
            'len_blocks': [50, 50],
            'positions': positions,
            'block_probability_set': [0.2, 0.8],
        }
        with pytest.raises(BlockStructureBug):
            session.validate_block_structure()

    def test_does_not_raise_with_valid_blocks(self, mock_session_series):
        from iblnm.data import PhotometrySession
        series = mock_session_series.copy()
        series['session_type'] = 'biased'
        session = PhotometrySession(series, one=MagicMock(), load_data=False)
        session.trials = pd.DataFrame({
            'probabilityLeft': np.concatenate([np.full(100, 0.8), np.full(100, 0.2)]),
        })
        session.validate_block_structure()  # should not raise

    def test_raises_for_training_with_non_uniform_pleft(self, mock_session_series):
        from iblnm.data import PhotometrySession
        from iblnm.validation import BlockStructureBug
        series = mock_session_series.copy()
        series['session_type'] = 'training'
        session = PhotometrySession(series, one=MagicMock(), load_data=False)
        session.trials = pd.DataFrame({'probabilityLeft': np.tile([0.8, 0.2], 50)})
        with pytest.raises(BlockStructureBug, match="Training session"):
            session.validate_block_structure()

    def test_does_not_raise_for_training_with_uniform_pleft(self, mock_session_series):
        from iblnm.data import PhotometrySession
        series = mock_session_series.copy()
        series['session_type'] = 'training'
        session = PhotometrySession(series, one=MagicMock(), load_data=False)
        session.trials = pd.DataFrame({'probabilityLeft': np.full(100, 0.5)})
        session.validate_block_structure()  # should not raise

    def test_missing_block_info_logs_and_raises(self, mock_session_series):
        """When LEN_BLOCKS is None, logs MissingBlockInfo and raises BlockStructureBug."""
        from iblnm.data import PhotometrySession
        from iblnm.validation import BlockStructureBug
        series = mock_session_series.copy()
        series['session_type'] = 'biased'
        session = PhotometrySession(series, one=MagicMock(), load_data=False)
        session.trials = pd.DataFrame({'probabilityLeft': np.tile([0.8, 0.2], 50)})
        session._block_info = {
            'len_blocks': None, 'positions': None, 'block_probability_set': None,
        }
        with pytest.raises(BlockStructureBug):
            session.validate_block_structure()
        error_types = [e['error_type'] for e in session.errors]
        assert 'MissingBlockInfo' in error_types

    def test_json_match_no_raise(self, mock_session_series):
        """Short last block that matches JSON should not raise."""
        from iblnm.data import PhotometrySession
        series = mock_session_series.copy()
        series['session_type'] = 'biased'
        session = PhotometrySession(series, one=MagicMock(), load_data=False)
        # Short last block — cheap check flags, but JSON matches
        prob_left = np.concatenate([
            np.full(50, 0.5), np.full(30, 0.8), np.full(3, 0.2),
        ])
        session.trials = pd.DataFrame({'probabilityLeft': prob_left})

        rng = np.random.default_rng(0)
        positions = np.empty(100)
        positions[:50] = rng.choice([-35, 35], size=50, p=[0.5, 0.5])
        positions[50:80] = rng.choice([-35, 35], size=30, p=[0.8, 0.2])
        positions[80:] = rng.choice([-35, 35], size=20, p=[0.2, 0.8])
        session._block_info = {
            'len_blocks': [50, 30, 20],
            'positions': positions,
            'block_probability_set': [0.2, 0.8],
        }
        session.validate_block_structure()  # should not raise


class TestFixBlockStructure:
    """Tests for PhotometrySession.fix_block_structure."""

    def test_fixes_corrupted_trials(self, mock_session_series):
        from iblnm.data import PhotometrySession
        series = mock_session_series.copy()
        series['session_type'] = 'biased'
        session = PhotometrySession(series, one=MagicMock(), load_data=False)
        # Corrupted: trial-by-trial flipping
        session.trials = pd.DataFrame({'probabilityLeft': np.tile([0.8, 0.2], 50)})

        rng = np.random.default_rng(0)
        positions = np.empty(100)
        positions[:50] = rng.choice([-35, 35], size=50, p=[0.8, 0.2])
        positions[50:] = rng.choice([-35, 35], size=50, p=[0.2, 0.8])
        session._block_info = {
            'len_blocks': [50, 50],
            'positions': positions,
            'block_probability_set': [0.2, 0.8],
        }
        assert session.fix_block_structure() is True
        np.testing.assert_array_equal(session.trials['probabilityLeft'][:50], 0.8)
        np.testing.assert_array_equal(session.trials['probabilityLeft'][50:], 0.2)

    def test_fixes_training_to_uniform_pleft(self, mock_session_series):
        from iblnm.data import PhotometrySession
        series = mock_session_series.copy()
        series['session_type'] = 'training'
        session = PhotometrySession(series, one=MagicMock(), load_data=False)
        session.trials = pd.DataFrame({'probabilityLeft': np.tile([0.8, 0.2], 50)})
        assert session.fix_block_structure() is True
        np.testing.assert_array_equal(session.trials['probabilityLeft'], 0.5)

    def test_returns_false_without_block_info(self, mock_session_series):
        from iblnm.data import PhotometrySession
        series = mock_session_series.copy()
        series['session_type'] = 'biased'
        session = PhotometrySession(series, one=MagicMock(), load_data=False)
        session.trials = pd.DataFrame({'probabilityLeft': np.tile([0.8, 0.2], 50)})
        session._block_info = {
            'len_blocks': None, 'positions': None, 'block_probability_set': None,
        }
        assert session.fix_block_structure() is False


class TestValidateEventCompleteness:
    """Tests for PhotometrySession.validate_event_completeness."""

    def test_raises_with_incomplete_events(self, mock_session_series):
        from iblnm.data import PhotometrySession
        from iblnm.validation import IncompleteEventTimes
        from iblnm.config import RESPONSE_EVENTS
        session = PhotometrySession(mock_session_series, one=MagicMock(), load_data=False)
        data = {e: np.random.rand(100) for e in RESPONSE_EVENTS}
        data[RESPONSE_EVENTS[0]][:85] = np.nan   # 15% present — below threshold
        data[RESPONSE_EVENTS[1]][:85] = np.nan
        session.trials = pd.DataFrame(data)
        with pytest.raises(IncompleteEventTimes) as exc_info:
            session.validate_event_completeness()
        assert RESPONSE_EVENTS[0] in exc_info.value.missing_events
        assert RESPONSE_EVENTS[1] in exc_info.value.missing_events

    def test_does_not_raise_when_all_complete(self, mock_session_series):
        from iblnm.data import PhotometrySession
        from iblnm.config import RESPONSE_EVENTS
        session = PhotometrySession(mock_session_series, one=MagicMock(), load_data=False)
        session.trials = pd.DataFrame({e: np.random.rand(100) for e in RESPONSE_EVENTS})
        session.validate_event_completeness()  # should not raise

    def test_missing_column_included_in_missing_events(self, mock_session_series):
        from iblnm.data import PhotometrySession
        from iblnm.validation import IncompleteEventTimes
        from iblnm.config import RESPONSE_EVENTS
        session = PhotometrySession(mock_session_series, one=MagicMock(), load_data=False)
        session.trials = pd.DataFrame({'stimOnTrigger_times': np.random.rand(100)})
        with pytest.raises(IncompleteEventTimes) as exc_info:
            session.validate_event_completeness()
        for event in RESPONSE_EVENTS:
            if event != 'stimOnTrigger_times':
                assert event in exc_info.value.missing_events


class TestValidateTrialsInPhotometryTime:
    """Tests for PhotometrySession.validate_trials_in_photometry_time."""

    def test_raises_when_trials_outside(self, mock_session_series, mock_photometry_data):
        from iblnm.data import PhotometrySession
        from iblnm.validation import TrialsNotInPhotometryTime
        session = PhotometrySession(mock_session_series, one=MagicMock(), load_data=False)
        session.photometry = mock_photometry_data
        session.trials = pd.DataFrame({
            'stimOnTrigger_times': [-10.0, 100.0],
            'feedback_times': [100.0, 200.0],
        })
        with pytest.raises(TrialsNotInPhotometryTime):
            session.validate_trials_in_photometry_time()

    def test_does_not_raise_when_trials_inside(self, mock_session_series, mock_photometry_data):
        from iblnm.data import PhotometrySession
        session = PhotometrySession(mock_session_series, one=MagicMock(), load_data=False)
        session.photometry = mock_photometry_data
        session.trials = pd.DataFrame({
            'stimOnTrigger_times': [10.0, 100.0],
            'feedback_times': [100.0, 500.0],
        })
        session.validate_trials_in_photometry_time()  # should not raise

    def test_uses_preprocessed_band_when_no_raw(self, mock_photometry_session):
        """Should fall back to GCaMP_preprocessed when GCaMP is not available."""
        session = mock_photometry_session
        session.extract_preprocessed_photometry()
        del session.photometry['GCaMP']
        del session.photometry['Isosbestic']
        session.trials = pd.DataFrame({
            'stimOnTrigger_times': [10.0, 100.0],
            'feedback_times': [100.0, 500.0],
        })
        session.validate_trials_in_photometry_time()  # should not raise


class TestValidateQc:
    """Tests for PhotometrySession.validate_qc."""

    def test_does_not_raise_when_qc_clean(self, mock_session_series):
        from iblnm.data import PhotometrySession
        session = PhotometrySession(mock_session_series, one=MagicMock(), load_data=False)
        session.neurophotometrics_qc = {'n_band_inversions': 0.0,
                                        'n_early_samples': 0.0}
        session.validate_qc()  # should not raise

    def test_raises_on_band_inversions(self, mock_session_series):
        from iblnm.data import PhotometrySession
        from iblnm.validation import QCValidationError
        session = PhotometrySession(mock_session_series, one=MagicMock(), load_data=False)
        session.neurophotometrics_qc = {'n_band_inversions': 3.0,
                                        'n_early_samples': 0.0}
        with pytest.raises(QCValidationError, match='band inversions'):
            session.validate_qc()

    def test_raises_on_early_samples(self, mock_session_series):
        from iblnm.data import PhotometrySession
        from iblnm.validation import QCValidationError
        session = PhotometrySession(mock_session_series, one=MagicMock(), load_data=False)
        session.neurophotometrics_qc = {'n_band_inversions': 0.0,
                                        'n_early_samples': 5.0}
        with pytest.raises(QCValidationError, match='early samples'):
            session.validate_qc()

    def test_raises_with_both_issues_in_message(self, mock_session_series):
        from iblnm.data import PhotometrySession
        from iblnm.validation import QCValidationError
        session = PhotometrySession(mock_session_series, one=MagicMock(), load_data=False)
        session.neurophotometrics_qc = {'n_band_inversions': 3.0,
                                        'n_early_samples': 5.0}
        with pytest.raises(QCValidationError) as exc_info:
            session.validate_qc()
        msg = str(exc_info.value)
        assert 'band inversions' in msg
        assert 'early samples' in msg

    def test_raises_on_attrs_read_back_from_h5(self, mock_photometry_session):
        """The verdict comes from the stored attrs, not from a live QC run."""
        from iblnm.data import PhotometrySession
        from iblnm.validation import QCValidationError
        session = mock_photometry_session
        session.neurophotometrics_qc = {'n_band_inversions': 2.0}
        session.save_h5(groups=['photometry'])

        reopened = PhotometrySession(session.to_dict(), one=MagicMock(),
                                     load_data=False)
        reopened.load_h5(session.filepath, groups=['photometry'])
        with pytest.raises(QCValidationError, match='band inversions'):
            reopened.validate_qc()

    def test_does_not_raise_when_qc_empty(self, mock_session_series):
        from iblnm.data import PhotometrySession
        session = PhotometrySession(mock_session_series, one=MagicMock(), load_data=False)
        session.validate_qc()  # should not raise


# =============================================================================
# Preprocess Tests
# =============================================================================

class TestExtractPreprocessedPhotometry:
    """Tests for PhotometrySession.extract_preprocessed_photometry."""

    def test_preprocess_adds_new_band(self, mock_photometry_session):
        """Preprocess should add preprocessed signal as new band in photometry dict."""
        session = mock_photometry_session

        session.extract_preprocessed_photometry()

        assert 'GCaMP_preprocessed' in session.photometry
        assert isinstance(session.photometry['GCaMP_preprocessed'], pd.DataFrame)
        assert 'VTA' in session.photometry['GCaMP_preprocessed'].columns

    def test_preprocess_computes_diagnostics(self, mock_photometry_session):
        """Preprocess reports bleaching_tau and iso_correlation per region."""
        session = mock_photometry_session

        session.extract_preprocessed_photometry()

        diagnostics = session.preprocessing_diagnostics['VTA']
        tau = diagnostics['bleaching_tau']
        assert 100 < tau < 600  # Known fixture tau=300, allow wide margin for fit
        assert 0.8 < diagnostics['iso_correlation'] <= 1.0

    def test_preprocess_raises_when_no_photometry(self, mock_session_series):
        """Should raise if photometry not loaded (no explicit guard — natural error)."""
        from iblnm.data import PhotometrySession

        mock_one = MagicMock()
        session = PhotometrySession(mock_session_series, one=mock_one, load_data=False)

        with pytest.raises((AttributeError, KeyError, TypeError)):
            session.extract_preprocessed_photometry()

    def test_preprocess_single_band_pipeline(self, mock_photometry_session):
        """Single-band pipeline should work without reference."""
        from iblphotometry.pipelines import sliding_mad_pipeline

        session = mock_photometry_session

        session.extract_preprocessed_photometry(
            pipeline=sliding_mad_pipeline,
            reference_band=None
        )

        assert 'GCaMP_preprocessed' in session.photometry
        diagnostics = session.preprocessing_diagnostics['VTA']
        assert 'iso_correlation' not in diagnostics
        assert not pd.isna(diagnostics['bleaching_tau'])

    def test_preprocess_raises_when_dual_band_no_reference(self, mock_photometry_session):
        """Should raise ValueError if dual-band pipeline but no reference."""
        from iblphotometry.pipelines import isosbestic_correction_pipeline

        with pytest.raises(ValueError, match="requires reference"):
            mock_photometry_session.extract_preprocessed_photometry(
                pipeline=isosbestic_correction_pipeline,
                reference_band=None
            )

    def test_preprocess_custom_output_band(self, mock_photometry_session):
        """Can specify custom output band name."""
        mock_photometry_session.extract_preprocessed_photometry(
            output_band='corrected')

        assert 'corrected' in mock_photometry_session.photometry
        assert 'GCaMP_preprocessed' not in mock_photometry_session.photometry

    def test_preprocess_resamples_to_target_fs(self, mock_photometry_session):
        """Preprocessed signal should be resampled to TARGET_FS."""
        from iblnm.config import TARGET_FS
        session = mock_photometry_session
        session.extract_preprocessed_photometry()
        signal = session.photometry['GCaMP_preprocessed']['VTA']
        dt = np.diff(signal.index.values)
        np.testing.assert_allclose(dt, 1 / TARGET_FS, atol=1e-10)

    def test_preprocess_zscores_signal(self, mock_photometry_session):
        """Preprocessed signal should be z-scored (mean≈0, std≈1)."""
        session = mock_photometry_session
        session.extract_preprocessed_photometry()
        signal = session.photometry['GCaMP_preprocessed']['VTA'].values
        np.testing.assert_allclose(np.mean(signal), 0, atol=0.01)
        np.testing.assert_allclose(np.std(signal), 1, atol=0.01)

    def test_preprocess_puts_the_signal_on_the_target_grid(self, mock_photometry_session):
        """Resampling still happens; it moved into the pipeline, ahead of the
        z-score, so that the z-score is what the stored signal was last through."""
        from iblnm.config import TARGET_FS
        session = mock_photometry_session
        session.extract_preprocessed_photometry()

        times = session.photometry['GCaMP_preprocessed'].index.values
        np.testing.assert_allclose(np.diff(times), 1 / TARGET_FS)

    def test_preprocess_accepts_regression_method(self, mock_photometry_session):
        """The extraction should accept regression_method without error."""
        mock_photometry_session.extract_preprocessed_photometry(
            regression_method='mse')
        assert 'GCaMP_preprocessed' in mock_photometry_session.photometry

    def test_extract_assigns_the_band_and_writes_nothing(
            self, mock_photometry_session):
        """The computation is pure: it assigns, and the H5 file stays absent."""
        session = mock_photometry_session
        assert not session.filepath.exists()

        signal = session.extract_preprocessed_photometry()

        assert signal is session.photometry['GCaMP_preprocessed']
        assert 'VTA' in signal.columns
        assert not session.filepath.exists()


# =============================================================================
# Extract Responses and Trial Data Tests
# =============================================================================

def _make_trials(n=50, **columns):
    """Trials table spanning the synthetic photometry signal.

    Carries the `trial` identity column that `load_trials` adds, since
    `extract_responses` reads trial identity from it. Extra columns are
    appended as given.
    """
    return pd.DataFrame({
        'trial': np.arange(n),
        'stimOnTrigger_times': np.linspace(99.5, 499.5, n),
        'firstMovement_times': np.linspace(100.3, 500.3, n),
        'feedback_times': np.linspace(101, 501, n),
        **columns,
    })


class TestLoadResponses:
    """`load_responses(modality)` reads the stored matrices or cuts them."""

    @pytest.fixture
    def preprocessed_session(self, mock_photometry_session):
        """Session with a stored preprocessed signal and trials in hand.

        The extraction no longer writes, so the save is explicit here: without
        the stored product `load_responses` would send `load_photometry` back
        to the mocked Alyx.
        """
        session = mock_photometry_session
        session.extract_preprocessed_photometry()
        session.save_h5(groups=['photometry'])
        session.trials = _make_trials()
        return session

    def test_builds_and_stores_when_absent(self, preprocessed_session):
        """Nothing stored: the matrices are cut, assigned, and written."""
        session = preprocessed_session
        assert not session.stored_product_exists('photometry/responses')

        responses = session.load_responses('photometry')

        assert isinstance(responses['VTA'], xr.DataArray)
        assert session.photometry_responses is responses
        assert session.stored_product_exists('photometry/responses')

    def test_roundtrips_a_dataarray_per_region(self, preprocessed_session,
                                               mock_session_series):
        """A fresh session reads back the same matrix, coords included."""
        from iblnm.data import PhotometrySession
        session = preprocessed_session
        built = session.load_responses('photometry')

        fresh = PhotometrySession(mock_session_series, one=MagicMock(),
                                  load_data=False)
        fresh.filepath = session.filepath
        reloaded = fresh.load_responses('photometry')

        assert set(reloaded) == set(built)
        xr.testing.assert_allclose(reloaded['VTA'].sortby('event'),
                                   built['VTA'].sortby('event'))

    def test_returns_the_held_matrices_without_reading_the_file(
            self, preprocessed_session):
        """A second call answers from memory: the stored matrices go unread."""
        session = preprocessed_session
        responses = session.load_responses('photometry')
        session.filepath.unlink()

        assert session.load_responses('photometry') is responses

class TestExtractResponses:
    def test_returns_dict_without_assigning_attribute(self, mock_photometry_session):
        """The engine returns its dict; the caller owns the attribute."""
        import xarray as xr
        session = mock_photometry_session
        session.extract_preprocessed_photometry()
        session.trials = _make_trials()
        responses = session.extract_responses(
            session.photometry['GCaMP_preprocessed']
        )
        assert isinstance(responses, dict)
        assert isinstance(responses['VTA'], xr.DataArray)
        assert not hasattr(session, 'photometry_responses')

    def test_labels_come_from_signals_mapping(self, mock_photometry_session):
        """Any mapping of label -> time-indexed Series is a valid signal source."""
        session = mock_photometry_session
        session.extract_preprocessed_photometry()
        session.trials = _make_trials()
        signal = session.photometry['GCaMP_preprocessed']['VTA']
        responses = session.extract_responses({'paw_speed': signal})
        assert list(responses) == ['paw_speed']
        assert set(responses['paw_speed'].dims) == {'event', 'trial', 'time'}

    def test_returns_xarray_dataarray(self, mock_photometry_session):
        import xarray as xr
        session = mock_photometry_session
        session.extract_preprocessed_photometry()
        session.trials = _make_trials()
        session.photometry_responses = session.extract_responses(
            session.photometry['GCaMP_preprocessed']
        )
        assert isinstance(session.photometry_responses, dict)
        assert isinstance(session.photometry_responses['VTA'], xr.DataArray)

    def test_has_correct_dims(self, mock_photometry_session):
        from iblnm.config import RESPONSE_EVENTS
        session = mock_photometry_session
        session.extract_preprocessed_photometry()
        n = 50
        session.trials = _make_trials(n)
        session.photometry_responses = session.extract_responses(
            session.photometry['GCaMP_preprocessed'])
        assert 'VTA' in session.photometry_responses
        region_responses = session.photometry_responses['VTA']
        assert set(region_responses.dims) == {'event', 'trial', 'time'}
        for event in RESPONSE_EVENTS:
            assert event in region_responses.coords['event'].values
        assert region_responses.sizes['trial'] == n

    def test_sel_region_event(self, mock_photometry_session):
        """Selecting by event returns (trial, time) array."""
        session = mock_photometry_session
        session.extract_preprocessed_photometry()
        n = 50
        session.trials = _make_trials(n)
        session.photometry_responses = session.extract_responses(
            session.photometry['GCaMP_preprocessed'])
        sel = session.photometry_responses['VTA'].sel(event='stimOnTrigger_times')
        assert sel.dims == ('trial', 'time')
        assert sel.shape[0] == n

    def test_time_coord_matches_window(self, mock_photometry_session):
        """Time coordinate should span RESPONSE_WINDOW."""
        from iblnm.config import RESPONSE_WINDOW
        session = mock_photometry_session
        session.extract_preprocessed_photometry()
        session.trials = _make_trials()
        session.photometry_responses = session.extract_responses(
            session.photometry['GCaMP_preprocessed'], events=['feedback_times'])
        tpts = session.photometry_responses['VTA'].coords['time'].values
        assert tpts[0] == pytest.approx(RESPONSE_WINDOW[0], abs=0.05)
        assert tpts[-1] == pytest.approx(RESPONSE_WINDOW[1], abs=0.05)

    def test_custom_events(self, mock_photometry_session):
        session = mock_photometry_session
        session.extract_preprocessed_photometry()
        session.trials = _make_trials()
        session.photometry_responses = session.extract_responses(
            session.photometry['GCaMP_preprocessed'], events=['feedback_times'])
        region_responses = session.photometry_responses['VTA']
        assert list(region_responses.coords['event'].values) == ['feedback_times']
        assert region_responses.sizes['event'] == 1

    def test_per_trial_window_end_named_by_a_trials_column(
            self, mock_photometry_session):
        """A window end given as a column name ends each trial at its own event.

        This is the mechanism behind the wheel's cut: every trial shares one
        time axis spanning to the longest, and is NaN-padded from its own
        endpoint onward.
        """
        session = mock_photometry_session
        session.extract_preprocessed_photometry()
        n = 50
        session.trials = _make_trials(
            n, feedback_times=np.linspace(99.5, 499.5, n) + np.linspace(0.5, 2.5, n))
        responses = session.extract_responses(
            session.photometry['GCaMP_preprocessed'],
            events=['stimOnTrigger_times'], window=(0.0, 'feedback_times'))

        cut = responses['VTA'].sel(event='stimOnTrigger_times')
        tpts = cut.coords['time'].values
        assert tpts[-1] == pytest.approx(2.5, abs=0.1)
        durations = (session.trials['feedback_times']
                     - session.trials['stimOnTrigger_times']).to_numpy()
        for trial, duration in enumerate(durations):
            values = cut.values[trial]
            assert not np.any(np.isnan(values[tpts <= duration]))
            assert np.all(np.isnan(values[tpts > duration]))

    def test_trial_coord_comes_from_trial_column(self, mock_photometry_session):
        """Trial identity is the 'trial' column, not the row position.

        A trials table filtered before extraction keeps its original trial
        numbers, so responses stay aligned to the trials they came from.
        """
        session = mock_photometry_session
        session.extract_preprocessed_photometry()
        trial_numbers = np.array([3, 7, 8, 15, 40])
        session.trials = pd.DataFrame({
            'trial': trial_numbers,
            'feedback_times': np.linspace(101, 501, len(trial_numbers)),
        })
        responses = session.extract_responses(
            session.photometry['GCaMP_preprocessed'], events=['feedback_times'])
        np.testing.assert_array_equal(
            responses['VTA'].coords['trial'].values, trial_numbers)



# =============================================================================
# HDF5 Save/Load Tests
# =============================================================================

class TestWriteReadDataframe:
    def test_string_dtype_column_roundtrips(self, tmp_path):
        """A pandas string-dtype column survives _write_dataframe/_read_dataframe.

        pandas 3.0 makes a dedicated ``string`` dtype the default for text
        columns, whose ``.values`` is a StringArray that is not numpy ``object``.
        The writer must still encode it to bytes rather than handing h5py a
        non-native dtype.
        """
        import h5py
        from iblnm.data import _write_dataframe, _read_dataframe

        df = pd.DataFrame({
            'probabilityLeft': np.full(3, 0.5),
            'stim_side': pd.array(['left', 'right', 'left'], dtype='string'),
            'contrast': np.array([50., 100., 25.]),
        })
        fpath = tmp_path / 'frame.h5'
        with h5py.File(fpath, 'w') as f:
            _write_dataframe(f.create_group('trials'), df)
        with h5py.File(fpath, 'r') as f:
            out = _read_dataframe(f['trials'])

        assert set(out.columns) == {'probabilityLeft', 'stim_side', 'contrast'}
        assert out['stim_side'].tolist() == ['left', 'right', 'left']


def _full_one_trials_frame(n=6, index=None):
    """Trials frame carrying every ONE table column plus the derived four.

    The 13 ONE columns are the verbatim `_ibl_trials.table.pqt` schema; the
    derived columns (`contrast`, `signed_contrast`, `stim_side`, `trial`) are
    what `load_trials` adds. `index` sets the `trial` values, defaulting to a
    contiguous range.
    """
    trial = np.arange(n) if index is None else np.asarray(index)
    return pd.DataFrame({
        'intervals_0':         np.linspace(99.0, 499.0, n),
        'intervals_1':         np.linspace(102.0, 502.0, n),
        'goCue_times':         np.linspace(99.6, 499.6, n),
        'response_times':      np.linspace(100.4, 500.4, n),
        'choice':              np.tile([-1.0, 1.0], n // 2),
        'stimOnTrigger_times':        np.linspace(99.5, 499.5, n),
        'contrastLeft':        np.tile([0.25, np.nan], n // 2),
        'contrastRight':       np.tile([np.nan, 1.0], n // 2),
        'feedback_times':      np.linspace(101.0, 501.0, n),
        'feedbackType':        np.tile([1.0, -1.0], n // 2),
        'rewardVolume':        np.tile([0.0, 1.5], n // 2),
        'probabilityLeft':     np.full(n, 0.5),
        'firstMovement_times': np.linspace(100.3, 500.3, n),
        'contrast':            np.tile([25.0, 100.0], n // 2),
        'signed_contrast':     np.tile([-25.0, 100.0], n // 2),
        'stim_side':           np.tile(['left', 'right'], n // 2),
        'trial':               trial,
    })


class TestTrialsTableProduct:
    """The `trials/table` product: verbatim ONE table plus trial identity."""

    def _session(self, mock_session_series, tmp_path):
        from iblnm.data import PhotometrySession
        ps = PhotometrySession(mock_session_series, one=MagicMock(),
                               load_data=False)
        ps.filepath = tmp_path / f'{ps.eid}.h5'
        return ps

    def test_full_table_roundtrips_with_noncontiguous_trial(
            self, mock_session_series, tmp_path):
        """Every ONE column plus the derived four survive, trial values intact."""
        ps = self._session(mock_session_series, tmp_path)
        ps.trials = _full_one_trials_frame(n=6, index=[0, 3, 7, 12, 13, 20])
        original = ps.trials.copy()
        ps.save_h5(groups=['trials'])

        reloaded = self._session(mock_session_series, tmp_path)
        reloaded.load_h5(groups=['trials'])

        assert set(reloaded.trials.columns) == set(original.columns)
        pd.testing.assert_frame_equal(
            reloaded.trials[original.columns], original, check_dtype=False)

    def test_saved_table_is_found_in_the_store(self, mock_session_series, tmp_path):
        """save_h5 writes trials/table where the presence check looks for it."""
        ps = self._session(mock_session_series, tmp_path)
        assert not ps.stored_product_exists('trials/table')
        ps.trials = _full_one_trials_frame()
        ps.save_h5(groups=['trials'])
        assert ps.stored_product_exists('trials/table')

    def test_load_trials_records_one_index_as_trial(self, mock_session_series,
                                                    tmp_path):
        """The raw ONE index becomes the `trial` column, before contrasts."""
        from iblnm.data import PhotometrySession
        ps = self._session(mock_session_series, tmp_path)
        one_index = [0, 3, 7, 12]
        raw = pd.DataFrame({
            'contrastLeft':  [0.25, np.nan, np.nan, 0.0625],
            'contrastRight': [np.nan, 1.0, 0.0, np.nan],
        }, index=one_index)

        def _set_trials():
            ps.trials = raw

        with patch.object(PhotometrySession.__bases__[0], 'load_trials',
                          side_effect=_set_trials):
            ps.load_trials()

        np.testing.assert_array_equal(ps.trials['trial'].values, one_index)
        assert {'contrast', 'signed_contrast', 'stim_side'} <= set(ps.trials.columns)

    def test_signed_zero_survives_roundtrip(self, mock_session_series, tmp_path):
        """Zero-contrast stimulus side rides on the sign bit of signed_contrast."""
        ps = self._session(mock_session_series, tmp_path)
        ps.trials = _full_one_trials_frame(n=4)
        ps.trials['signed_contrast'] = np.array([-0.0, 0.0, -0.0, 25.0])
        expected = np.signbit(ps.trials['signed_contrast'].values)
        ps.save_h5(groups=['trials'])

        reloaded = self._session(mock_session_series, tmp_path)
        reloaded.load_h5(groups=['trials'])
        np.testing.assert_array_equal(
            np.signbit(reloaded.trials['signed_contrast'].values), expected)


class TestSaveLoadH5:
    def test_auto_detect_writes_only_the_groups_held(self, mock_session_series,
                                                     tmp_path):
        """A session holding only trials writes the trials group and no other.

        `save_h5` with no `groups` asks the session which products it carries,
        which is a question of the attribute being there — a session that never
        fetched photometry must not raise on the way to writing its trials.
        """
        from iblnm.data import PhotometrySession
        session = PhotometrySession(mock_session_series, one=MagicMock(),
                                    load_data=False)
        session.trials = _make_trials()
        fpath = tmp_path / f'{session.eid}.h5'
        session.save_h5(fpath)

        import h5py
        with h5py.File(fpath, 'r') as h5:
            assert 'trials/table' in h5
            assert 'photometry' not in h5
            assert 'wheel' not in h5
            assert 'video' not in h5

    def test_save_preprocessed_float64(self, mock_photometry_session, tmp_path):
        """save_h5 should write preprocessed signal as float64 with timestamps."""
        session = mock_photometry_session
        session.extract_preprocessed_photometry()
        fpath = tmp_path / f'{session.eid}.h5'
        session.save_h5(fpath)

        import h5py
        with h5py.File(fpath, 'r') as f:
            pp_grp = f['photometry/VTA/preprocessed']
            assert pp_grp['signal'].dtype == np.float64
            np.testing.assert_allclose(
                pp_grp['signal'][:],
                session.photometry['GCaMP_preprocessed']['VTA'].values,
                rtol=1e-10
            )
            np.testing.assert_allclose(
                pp_grp['times'][:],
                session.photometry['GCaMP_preprocessed'].index.values,
                rtol=1e-10
            )

    def test_saved_photometry_products_are_found_in_the_store(
            self, mock_photometry_session, tmp_path):
        """save_h5 writes each product where the presence check looks for it.

        Covers the orchestrator wiring, not the primitives: `_save_photometry`
        must write each product into its own group, or the file it just wrote
        reads back as empty.
        """
        session = mock_photometry_session
        session.extract_preprocessed_photometry()
        session.trials = _make_trials()
        session.photometry_responses = session.extract_responses(
            session.photometry['GCaMP_preprocessed'])
        session.filepath = tmp_path / f'{session.eid}.h5'
        session.save_h5()

        assert session.stored_product_exists('photometry/preprocessed')
        assert session.stored_product_exists('photometry/responses')

    def test_preprocessed_band_comes_from_the_product(self, mock_photometry_session,
                                                       mock_session_series, tmp_path):
        """Which self.photometry key holds the preprocessed signal is fixed.

        It is named by the `photometry/preprocessed` product, so neither the
        save nor the load takes it as an argument.
        """
        from iblnm.data import PREPROCESSED_BAND, PhotometrySession
        session = mock_photometry_session
        session.extract_preprocessed_photometry()
        fpath = tmp_path / f'{session.eid}.h5'
        session.save_h5(fpath)

        reloaded = PhotometrySession(mock_session_series, one=MagicMock(),
                                     load_data=False)
        reloaded.load_h5(fpath, groups=['photometry'])

        assert PREPROCESSED_BAND in reloaded.photometry
        np.testing.assert_allclose(
            reloaded.photometry[PREPROCESSED_BAND]['VTA'].values,
            session.photometry[PREPROCESSED_BAND]['VTA'].values)

    def test_save_trials_and_responses(self, mock_photometry_session, tmp_path):
        """save_h5 in append mode should add trials and xarray responses."""
        session = mock_photometry_session
        session.extract_preprocessed_photometry()
        n = 50
        session.trials = _make_trials(
            n,
            goCue_times=np.linspace(100, 500, n),
            response_times=np.linspace(100.5, 500.5, n),
            intervals_0=np.linspace(99, 499, n),
            intervals_1=np.linspace(102, 502, n),
            choice=np.random.choice([-1, 1], n),
            feedbackType=np.random.choice([-1, 1], n),
            probabilityLeft=np.random.choice([0.2, 0.5, 0.8], n),
            signed_contrast=np.random.choice([-100, -25, 0, 25, 100], n).astype(float),
            contrast=np.random.choice([0, 25, 100], n).astype(float),
        )
        session.photometry_responses = session.extract_responses(
            session.photometry['GCaMP_preprocessed'], events=['stimOnTrigger_times', 'feedback_times'])

        fpath = tmp_path / f'{session.eid}.h5'
        session.save_h5(fpath)  # Create with preprocessed
        session.save_h5(fpath, mode='a')  # Append trials + responses

        import h5py
        with h5py.File(fpath, 'r') as f:
            assert 'photometry/VTA/preprocessed/signal' in f
            assert 'trials/table/choice' in f
            assert 'photometry/VTA/responses/stimOnTrigger_times' in f
            assert 'photometry/VTA/responses/feedback_times' in f
            # fs is never read back (the time axis is rebuilt from `times`)
            assert 'fs' not in f['photometry/VTA/responses'].attrs
            # Verify response data matches xarray content
            resp_h5 = f['photometry/VTA/responses/stimOnTrigger_times'][:]
            resp_xr = session.photometry_responses['VTA'].sel(event='stimOnTrigger_times').values
            np.testing.assert_allclose(resp_h5, resp_xr, rtol=1e-5)
            np.testing.assert_array_equal(
                f['trials/table/choice'][:],
                session.trials['choice'].values
            )

    def test_load_h5_restores_xarray_responses(self, mock_photometry_session, tmp_path):
        """load_h5 should restore responses as xarray DataArray."""
        import xarray as xr
        session = mock_photometry_session
        session.extract_preprocessed_photometry()
        session.trials = _make_trials()
        session.photometry_responses = session.extract_responses(
            session.photometry['GCaMP_preprocessed'], events=['stimOnTrigger_times', 'feedback_times'])
        original = {r: da.copy() for r, da in session.photometry_responses.items()}

        fpath = tmp_path / f'{session.eid}.h5'
        session.save_h5(fpath)
        session.save_h5(fpath, mode='a')

        # Clear and reload
        session.photometry_responses = {}
        session.load_h5(fpath)
        assert isinstance(session.photometry_responses, dict)
        assert isinstance(session.photometry_responses['VTA'], xr.DataArray)
        assert set(session.photometry_responses['VTA'].dims) == {'event', 'trial', 'time'}
        np.testing.assert_allclose(
            session.photometry_responses['VTA'].sel(event='stimOnTrigger_times').values,
            original['VTA'].sel(event='stimOnTrigger_times').values,
            rtol=1e-5,
        )

    def test_load_h5_restores_trials(self, mock_photometry_session, tmp_path):
        """load_h5 should restore trials saved in the HDF5 trials group."""
        session = mock_photometry_session
        session.extract_preprocessed_photometry()
        n = 50
        session.trials = pd.DataFrame({
            'stimOnTrigger_times':        np.linspace(99.5, 499.5, n),
            'firstMovement_times': np.linspace(100.3, 500.3, n),
            'feedback_times':      np.linspace(101.0, 501.0, n),
            'goCue_times':         np.linspace(99.6, 499.6, n),
            'response_times':      np.linspace(100.4, 500.4, n),
            'intervals_0':         np.linspace(99.0, 499.0, n),
            'intervals_1':         np.linspace(102.0, 502.0, n),
            'choice':              np.random.choice([-1, 1], n).astype(float),
            'feedbackType':        np.random.choice([-1, 1], n).astype(float),
            'probabilityLeft':     np.full(n, 0.5),
            'signed_contrast':     np.zeros(n),
            'contrast':            np.zeros(n),
        })
        saved_stim = session.trials['stimOnTrigger_times'].values.copy()
        fpath = tmp_path / f'{session.eid}.h5'
        session.save_h5(fpath)
        session.save_h5(fpath, mode='a')
        session.trials = None
        session.load_h5(fpath)
        assert session.trials is not None
        assert 'stimOnTrigger_times' in session.trials.columns
        np.testing.assert_allclose(session.trials['stimOnTrigger_times'].values, saved_stim)

    def test_save_load_qc_roundtrip(self, mock_session_series, tmp_path):
        """Per-region QC attrs under photometry/<region>/raw/qc/ survive H5 roundtrip."""
        from iblnm.data import PhotometrySession
        mock_one = MagicMock()
        ps = PhotometrySession(mock_session_series, one=mock_one, load_data=False)
        ps.photometry_qc = {
            'VTA': {'n_unique_samples_GCaMP': 0.4,
                    'n_unique_samples_Isosbestic': 0.6},
            'SNc': {'n_unique_samples_GCaMP': 0.2,
                    'n_unique_samples_Isosbestic': 0.3},
        }
        ps.neurophotometrics_qc = {'n_band_inversions': 0.0}
        fpath = tmp_path / f'{ps.eid}.h5'
        ps.save_h5(fpath, groups=['metadata', 'photometry'])

        ps2 = PhotometrySession(mock_session_series, one=mock_one, load_data=False)
        ps2.load_h5(fpath, groups=['photometry'])
        assert ps2.photometry_qc == ps.photometry_qc
        assert ps2.neurophotometrics_qc == ps.neurophotometrics_qc

    def test_load_h5_roundtrip(self, mock_photometry_session, tmp_path):
        """load_h5 should restore preprocessed signal from saved file."""
        session = mock_photometry_session
        session.extract_preprocessed_photometry()
        fpath = tmp_path / f'{session.eid}.h5'
        session.save_h5(fpath)

        original = session.photometry['GCaMP_preprocessed']['VTA'].values.copy()

        # Clear and reload
        session.photometry.pop('GCaMP_preprocessed')
        session.load_h5(fpath)
        reloaded = session.photometry['GCaMP_preprocessed']['VTA'].values
        np.testing.assert_allclose(reloaded, original, rtol=1e-10)

    def _make_video_session(self, mock_session_series, manual_qc=None):
        """PhotometrySession carrying synthetic movement responses + xcorr."""
        import xarray as xr
        from iblnm.config import MOVEMENT_EVENTS
        from iblnm.data import PhotometrySession
        ps = PhotometrySession(mock_session_series, one=MagicMock(),
                               load_data=False)
        n_trial, n_time = 4, 20
        labels = ['paw', 'nose', 'tongue_speed', 'tongue_likelihood']
        rng = np.random.default_rng(0)
        ps.movement_responses = {
            label: xr.DataArray(
                rng.standard_normal((len(MOVEMENT_EVENTS), n_trial, n_time)),
                dims=['event', 'trial', 'time'],
                coords={
                    'event': list(MOVEMENT_EVENTS),
                    'trial': np.arange(n_trial),
                    'time': np.linspace(-1, 1, n_time),
                },
            )
            for label in labels
        }
        n_lags = 11
        ps.pose_xcorr = {
            'functions': rng.standard_normal((3, n_lags)),
            'lags': np.linspace(-5, 5, n_lags),
            'peak_lags': np.array([0.1, 0.2, 0.4]),
            'drift': 0.3,
        }
        ps.video_manual_qc = dict(manual_qc or {})
        return ps

    def test_save_load_video_roundtrip(self, mock_session_series, tmp_path):
        """video group round-trips movement responses, xcorr, and QC labels."""
        from iblnm.data import PhotometrySession
        ps = self._make_video_session(
            mock_session_series,
            manual_qc={'qc_lp': 'FAIL', 'qc_movement': 'WARNING'})
        fpath = tmp_path / f'{ps.eid}.h5'
        ps.save_h5(fpath, groups=['video'])

        ps2 = PhotometrySession(mock_session_series, one=MagicMock(),
                                load_data=False)
        ps2.load_h5(fpath, groups=['video'])

        assert set(ps2.movement_responses) == set(ps.movement_responses)
        for label, responses in ps.movement_responses.items():
            for event in responses.coords['event'].values:
                np.testing.assert_allclose(
                    ps2.movement_responses[label].sel(event=event).values,
                    responses.sel(event=event).values,
                )
        np.testing.assert_allclose(ps2.pose_xcorr['functions'],
                                   ps.pose_xcorr['functions'])
        np.testing.assert_allclose(ps2.pose_xcorr['lags'], ps.pose_xcorr['lags'])
        np.testing.assert_allclose(ps2.pose_xcorr['peak_lags'],
                                   ps.pose_xcorr['peak_lags'])
        assert ps2.pose_xcorr['drift'] == ps.pose_xcorr['drift']
        assert ps2.video_manual_qc == {'qc_lp': 'FAIL', 'qc_movement': 'WARNING'}

    def test_save_video_writes_per_label_responses_groups(
            self, mock_session_series, tmp_path):
        """Movement responses persist under video/{label}/responses, the same
        layout photometry uses — the old flat trace groups are gone."""
        import h5py
        ps = self._make_video_session(mock_session_series)
        fpath = tmp_path / f'{ps.eid}.h5'
        ps.save_h5(fpath, groups=['video'])

        with h5py.File(fpath, 'r') as f:
            video = f['video']
            assert 'traces' not in video and 'baseline_traces' not in video
            for label in ps.movement_responses:
                assert 'responses' in video[label]
                assert set(ps.movement_responses[label].coords['event'].values) \
                    <= set(video[label]['responses'].keys())

    def test_rebuilding_responses_leaves_manual_qc(self, mock_session_series,
                                                   tmp_path):
        """Re-cutting the responses of a session holding no verdicts leaves the
        stored ones standing — manual_qc is its own group, not part of any
        derived product."""
        from iblnm.data import PhotometrySession
        ps = self._make_video_session(
            mock_session_series,
            manual_qc={'qc_lp': 'FAIL', 'qc_movement': 'CRITICAL'})
        fpath = tmp_path / f'{ps.eid}.h5'
        ps.save_h5(fpath, groups=['video'])

        # Fresh session with only automatic data, holding no verdicts at all.
        ps_auto = self._make_video_session(mock_session_series)
        assert ps_auto.video_manual_qc == {}
        ps_auto.save_h5(fpath, groups=['video'])

        ps2 = PhotometrySession(mock_session_series, one=MagicMock(),
                                load_data=False)
        ps2.load_h5(fpath, groups=['video'])
        assert ps2.video_manual_qc == {'qc_lp': 'FAIL',
                                       'qc_movement': 'CRITICAL'}


class TestManualQC:
    """Manual QC labels, per photometry region and per session for video."""

    def _session(self, mock_session_series, tmp_path):
        from iblnm.data import PhotometrySession
        ps = PhotometrySession(mock_session_series, one=MagicMock(),
                               load_data=False)
        ps.filepath = tmp_path / f'{ps.eid}.h5'
        return ps

    def test_set_manual_qc_round_trips_for_region_and_video(
            self, mock_session_series, tmp_path):
        """A label set through the session is what a fresh session reads back,
        under video/manual_qc for the session and photometry/{region}/manual_qc
        for one recording."""
        ps = self._session(mock_session_series, tmp_path)
        ps.set_manual_qc('qc_lp', 'FAIL')
        ps.set_manual_qc('qc_movement', 'PASS', region='VTA')

        ps2 = self._session(mock_session_series, tmp_path)
        ps2.load_h5(groups=['photometry', 'video'])
        assert ps2.video_manual_qc == {'qc_lp': 'FAIL'}
        assert ps2.photometry_manual_qc == {'VTA': {'qc_movement': 'PASS'}}

    @pytest.mark.parametrize('field, value', [('qc_lp', 'GOOD'),
                                              ('qc_other', 'PASS')])
    def test_set_manual_qc_rejects_bad_input_before_writing(
            self, mock_session_series, tmp_path, field, value):
        """An out-of-vocabulary verdict or field raises and writes nothing, so a
        typo in a viewer cannot leave a half-written file behind."""
        ps = self._session(mock_session_series, tmp_path)
        with pytest.raises(ValueError):
            ps.set_manual_qc(field, value)
        assert not ps.filepath.exists()

    def test_refetching_raw_photometry_clears_every_region(
            self, mock_session_series, tmp_path):
        """The raw fetch brings back all regions at once, so it invalidates the
        verdicts passed on all of them."""
        from iblnm.data import PhotometrySession
        ps = self._session(mock_session_series, tmp_path)
        ps.set_manual_qc('qc_lp', 'FAIL', region='VTA')

        with patch.object(PhotometrySession.__bases__[0], 'load_photometry',
                          side_effect=lambda *a, **k: None):
            ps.load_raw_photometry()

        assert ps.photometry_manual_qc == {}
        fresh = self._session(mock_session_series, tmp_path)
        fresh.load_h5(groups=['photometry'])
        assert fresh.photometry_manual_qc == {}


def _hmm_fit(n_states=3):
    """One K's DDM-HMM fit as `ps.hmm` holds it: per-trial frame plus attrs."""
    trials = pd.DataFrame({
        'trial': [0, 1, 2], 'viterbi_state': [1, 2, n_states],
        'p_state_1': [.9, .1, 0.], 'omission': [False, False, True],
        'eid': ['e', 'e', 'e'],
    })
    attrs = {
        'BIC': 1.5, 'converged': False, 'host': 'scc',
        'B': np.r_[np.arange(1., n_states), np.nan],
        'kind': np.array(['ddm'] * (n_states - 1) + ['omission']),
    }
    return {'trials': trials, 'attrs': attrs}


class TestHmmProduct:
    """The `hmm/ddm-k{K}` product: handlers and `load_hmm`."""

    def _session(self, mock_session_series, tmp_path):
        from iblnm.data import PhotometrySession
        ps = PhotometrySession(mock_session_series, one=MagicMock(),
                               load_data=False)
        ps.filepath = tmp_path / f'{ps.eid}.h5'
        return ps

    def _assert_fit_equal(self, actual, expected):
        pd.testing.assert_frame_equal(
            actual['trials'][expected['trials'].columns],
            expected['trials'], check_dtype=False)
        assert set(actual['attrs']) == set(expected['attrs'])
        for key, value in expected['attrs'].items():
            np.testing.assert_array_equal(actual['attrs'][key], value)
        assert actual['attrs']['kind'].dtype.kind == 'U'

    def test_round_trips_every_k(self, mock_session_series, tmp_path):
        """Each K's frame and attrs come back as written, strings as str."""
        ps = self._session(mock_session_series, tmp_path)
        ps.hmm = {4: _hmm_fit(5), 3: _hmm_fit(4)}
        ps.save_h5(groups=['hmm'])

        fresh = self._session(mock_session_series, tmp_path)
        fresh.load_h5(groups=['hmm'])
        assert set(fresh.hmm) == {3, 4}
        for k, fit in ps.hmm.items():
            self._assert_fit_equal(fresh.hmm[k], fit)

    def test_empty_mapping_deletes_group(self, mock_session_series, tmp_path):
        """A session absent from its mouse's fit keeps no stale `hmm` group."""
        ps = self._session(mock_session_series, tmp_path)
        ps.hmm = {4: _hmm_fit()}
        ps.save_h5(groups=['hmm'])
        ps.hmm = {}
        ps.save_h5(groups=['hmm'])
        with h5py.File(ps.filepath, 'r') as h5:
            assert 'hmm' not in h5

    def test_load_hmm_reads_store(self, mock_session_series, tmp_path):
        """With no attribute held, the stored K is read back."""
        writer = self._session(mock_session_series, tmp_path)
        writer.hmm = {4: _hmm_fit(5)}
        writer.save_h5(groups=['hmm'])

        ps = self._session(mock_session_series, tmp_path)
        self._assert_fit_equal(ps.load_hmm(4), writer.hmm[4])

    def test_load_hmm_raises_for_missing_k(self, mock_session_series,
                                           tmp_path):
        """A K the store does not hold raises, naming the eid and the K."""
        writer = self._session(mock_session_series, tmp_path)
        writer.hmm = {4: _hmm_fit(5)}
        writer.save_h5(groups=['hmm'])

        ps = self._session(mock_session_series, tmp_path)
        with pytest.raises(KeyError, match=f'{ps.eid}.*6'):
            ps.load_hmm(6)


class TestFetchVideoQC:
    """PhotometrySession.fetch_video_qc selects the 8 VIDEO_QC_COLS, unstored."""

    def test_returns_eight_qc_cols(self, mock_session_series):
        from iblnm.config import VIDEO_QC_COLS
        from iblnm.data import PhotometrySession
        ps = PhotometrySession(mock_session_series, one=MagicMock(),
                               load_data=False)
        fetched = pd.Series({col: 'PASS' for col in VIDEO_QC_COLS})
        fetched['qc_videoLeft_timestamps'] = 'FAIL'
        with patch('iblnm.io.get_extended_qc', return_value=fetched):
            video_qc = ps.fetch_video_qc()
        assert set(video_qc) == set(VIDEO_QC_COLS)
        assert video_qc['qc_videoLeft_timestamps'] == 'FAIL'
        assert video_qc['qc_videoLeft_focus'] == 'PASS'
        assert ps.video_qc == video_qc

    def test_missing_cols_default_not_set(self, mock_session_series):
        from iblnm.config import VIDEO_QC_COLS
        from iblnm.data import LP_QC_NOT_SET, PhotometrySession
        ps = PhotometrySession(mock_session_series, one=MagicMock(),
                               load_data=False)
        with patch('iblnm.io.get_extended_qc',
                   return_value=pd.Series({'eid': ps.eid})):
            ps.fetch_video_qc()
        assert set(ps.video_qc) == set(VIDEO_QC_COLS)
        assert all(v == LP_QC_NOT_SET for v in ps.video_qc.values())


# =============================================================================
# Pose (LightningPose) Method Tests
# =============================================================================

class TestPoseMethods:
    """PhotometrySession LP pose loading and extraction."""

    def test_load_pose_loads_only_lightningpose(self, mock_session_series, tmp_path):
        """load_pose pulls only lightningPose via load_dataset (never the whole
        leftCamera object) and no longer loads camera times."""
        from iblnm.data import PhotometrySession
        pose_df = pd.DataFrame({'paw_l_x': [0.0, 1.0], 'paw_l_y': [0.0, 0.0],
                                'paw_l_likelihood': [1.0, 1.0]})

        one = MagicMock()
        one.load_dataset.return_value = pose_df
        ps = PhotometrySession(mock_session_series, one=one, load_data=False)
        ps.filepath = tmp_path / f'{ps.eid}.h5'
        ps.load_pose()
        one.load_object.assert_not_called()
        pd.testing.assert_frame_equal(ps.pose, pose_df)
        assert not hasattr(ps, 'pose_times')
        loaded_names = [call.args[1] for call in one.load_dataset.call_args_list]
        assert all('lightningPose' in name for name in loaded_names)

    def test_load_pose_missing_raises_missing_lp(self, mock_session_series, tmp_path):
        """load_pose raises MissingLP when the pose dataset is absent."""
        from one.alf.exceptions import ALFObjectNotFound
        from iblnm.data import PhotometrySession
        from iblnm.validation import MissingLP

        one = MagicMock()
        one.load_dataset.side_effect = ALFObjectNotFound('leftCamera.lightningPose')
        ps = PhotometrySession(mock_session_series, one=one, load_data=False)
        ps.filepath = tmp_path / f'{ps.eid}.h5'
        with pytest.raises(MissingLP):
            ps.load_pose()

    def test_load_camera_times_sets_pose_times(self, mock_session_series, tmp_path):
        """load_camera_times loads only leftCamera.times into pose_times."""
        from iblnm.data import PhotometrySession
        times = np.array([0.0, 0.1, 0.2])

        one = MagicMock()
        one.load_dataset.return_value = times
        ps = PhotometrySession(mock_session_series, one=one, load_data=False)
        ps.filepath = tmp_path / f'{ps.eid}.h5'
        ps.load_camera_times()
        np.testing.assert_array_equal(ps.pose_times, times)
        loaded_names = [call.args[1] for call in one.load_dataset.call_args_list]
        assert all('times' in name for name in loaded_names)

    def test_load_camera_times_missing_raises(self, mock_session_series, tmp_path):
        """load_camera_times raises MissingVideoTimestamps when times are absent."""
        from one.alf.exceptions import ALFObjectNotFound
        from iblnm.data import PhotometrySession
        from iblnm.validation import MissingVideoTimestamps

        one = MagicMock()
        one.load_dataset.side_effect = ALFObjectNotFound('leftCamera.times')
        ps = PhotometrySession(mock_session_series, one=one, load_data=False)
        ps.filepath = tmp_path / f'{ps.eid}.h5'
        with pytest.raises(MissingVideoTimestamps):
            ps.load_camera_times()

    def test_load_motion_energy_sets_array(self, mock_session_series, tmp_path):
        """load_motion_energy loads ROIMotionEnergy (no _ibl_ prefix) into
        self.motion_energy."""
        from iblnm.data import PhotometrySession
        me = np.array([0.0, 1.0, 2.0, 3.0])

        one = MagicMock()
        one.load_dataset.return_value = me
        ps = PhotometrySession(mock_session_series, one=one, load_data=False)
        ps.filepath = tmp_path / f'{ps.eid}.h5'
        ps.load_motion_energy()
        np.testing.assert_array_equal(ps.motion_energy, me)
        loaded_names = [call.args[1] for call in one.load_dataset.call_args_list]
        assert all('ROIMotionEnergy' in name and '_ibl_' not in name
                   for name in loaded_names)

    def test_load_motion_energy_missing_raises(self, mock_session_series, tmp_path):
        """load_motion_energy raises MissingMotionEnergy when the dataset is absent."""
        from one.alf.exceptions import ALFObjectNotFound
        from iblnm.data import PhotometrySession
        from iblnm.validation import MissingMotionEnergy

        one = MagicMock()
        one.load_dataset.side_effect = ALFObjectNotFound('leftCamera.ROIMotionEnergy')
        ps = PhotometrySession(mock_session_series, one=one, load_data=False)
        ps.filepath = tmp_path / f'{ps.eid}.h5'
        with pytest.raises(MissingMotionEnergy):
            ps.load_motion_energy()

    def test_run_video_times_qc(self, mock_session_series, tmp_path):
        """run_video_times_qc yields hand-computed discrepancy and framerate."""
        from iblnm.data import PhotometrySession
        ps = PhotometrySession(mock_session_series, one=MagicMock(),
                               load_data=False)
        ps.filepath = tmp_path / f'{ps.eid}.h5'
        ps.pose_times = np.array([1.0, 1.1, 1.2, 1.35])
        ps.session_length = 0.3
        measures = ps.run_video_times_qc()
        # video span 0.35 - session_length 0.3 = 0.05
        assert measures['length_discrepancy'] == pytest.approx(0.05)
        # diffs: [0.1, 0.1, 0.15] -> median 0.1
        assert measures['framerate_from_tpts'] == pytest.approx(0.1)

    def test_video_measures_round_trip_without_responses(self, mock_session_series,
                                                          tmp_path):
        """save_h5(['video']) with no responses but measures set writes a video
        group that load_h5 restores both measures from."""
        from iblnm.data import PhotometrySession
        ps = PhotometrySession(mock_session_series, one=MagicMock(),
                               load_data=False)
        ps.video_times_qc = {'length_discrepancy': 0.05,
                             'framerate_from_tpts': 0.0333}
        fpath = tmp_path / f'{ps.eid}.h5'
        ps.save_h5(fpath, groups=['video'])

        ps2 = PhotometrySession(mock_session_series, one=MagicMock(),
                                load_data=False)
        ps2.load_h5(fpath, groups=['video'])
        assert not hasattr(ps2, 'movement_responses')
        assert ps2.video_times_qc == pytest.approx(ps.video_times_qc)

    def test_available_save_groups_includes_video_for_measures_only(
            self, mock_session_series):
        """A traceless session with only basic-video measures still saves the
        video group (so MissingLP sessions persist their measures)."""
        from iblnm.data import PhotometrySession
        ps = PhotometrySession(mock_session_series, one=MagicMock(),
                               load_data=False)
        ps.video_times_qc = {'length_discrepancy': 0.05}
        assert 'video' in ps._available_save_groups()

    def _make_pose_session(self, mock_session_series, tmp_path, fs=30, dur=60.0,
                           tongue_like=(0.2, 0.9), accelerate=False,
                           motion_energy=False):
        """PhotometrySession with injected synthetic pose + camera times + trials.

        With ``accelerate``, keypoint positions grow quadratically so speed rises
        over time and the event a window is locked to changes its value. With
        ``motion_energy``, a per-frame ME ramp is injected on the camera time base.

        `filepath` points into `tmp_path`: `extract_movement_signals` writes the
        product it builds, which would otherwise land in the real store.
        """
        from iblnm.data import PhotometrySession
        ps = PhotometrySession(mock_session_series, one=MagicMock(),
                               load_data=False)
        ps.filepath = tmp_path / f'{ps.eid}.h5'
        t = np.arange(0, dur, 1 / fs)
        n = t.size
        ramp = np.arange(n, dtype=float)
        if accelerate:
            ramp = ramp ** 2
        ones = np.ones(n)
        if motion_energy:
            ps.motion_energy = ramp.copy()
        ps.pose = pd.DataFrame({
            'paw_l_x': ramp * 3.0, 'paw_l_y': ramp * 4.0, 'paw_l_likelihood': ones,
            'paw_r_x': ramp * 6.0, 'paw_r_y': ramp * 8.0, 'paw_r_likelihood': ones,
            'nose_tip_x': ramp, 'nose_tip_y': ramp, 'nose_tip_likelihood': ones,
            'tongue_end_l_x': ramp, 'tongue_end_l_y': ramp,
            'tongue_end_l_likelihood': np.full(n, tongue_like[0]),
            'tongue_end_r_x': ramp, 'tongue_end_r_y': ramp,
            'tongue_end_r_likelihood': np.full(n, tongue_like[1]),
        })
        ps.pose_times = t
        ps.trials = pd.DataFrame({
            'trial': [0, 1, 2],
            'stimOnTrigger_times': [9.0, 19.0, 29.0],
            'firstMovement_times': [10.0, 20.0, 30.0],
            'feedback_times': [12.0, 22.0, 32.0],
        })
        return ps

    def test_movement_responses_shapes_and_labels(self, mock_session_series,
                                                  tmp_path):
        """One (event, trial, time) grid per movement label, full event axis."""
        from iblnm.config import MOVEMENT_EVENTS, POSE_MEASURES
        ps = self._make_pose_session(mock_session_series, tmp_path, fs=30)
        responses = ps.extract_responses(ps.extract_movement_signals(),
                                         events=MOVEMENT_EVENTS)
        assert set(responses) == set(POSE_MEASURES)
        assert responses['paw'].sizes == {'event': 3, 'trial': 3, 'time': 60}
        assert (list(responses['paw'].coords['event'].values)
                == list(MOVEMENT_EVENTS))

    def _movement_responses(self, ps):
        """Movement responses for `ps` through the unified extraction engine."""
        from iblnm.config import MOVEMENT_EVENTS
        return ps.extract_responses(ps.extract_movement_signals(),
                                    events=MOVEMENT_EVENTS)

    def test_movement_responses_own_event_and_stimon_cells(self, mock_session_series,
                                                           tmp_path):
        """The stimOn baseline is a read-time cell of the same grid: the
        stimOn-locked nose channel has identical own-event and stimOn cells,
        while the firstMovement-locked paw channel does not."""
        from iblnm.config import LABEL2EVENT
        ps = self._make_pose_session(mock_session_series, tmp_path, fs=30,
                                     accelerate=True)
        responses = self._movement_responses(ps)
        np.testing.assert_allclose(
            responses['nose'].sel(event=LABEL2EVENT['nose']).values,
            responses['nose'].sel(event='stimOnTrigger_times').values)
        assert not np.allclose(
            responses['paw'].sel(event=LABEL2EVENT['paw']).values,
            responses['paw'].sel(event='stimOnTrigger_times').values,
            equal_nan=True)

    def test_movement_responses_tongue_likelihood_is_max(self, mock_session_series,
                                                         tmp_path):
        """tongue_likelihood trace equals the per-frame max of the two tips."""
        ps = self._make_pose_session(mock_session_series, tmp_path,
                                     tongue_like=(0.2, 0.9))
        responses = self._movement_responses(ps)
        np.testing.assert_allclose(
            responses['tongue_likelihood'].sel(event='feedback_times').values, 0.9)

    def test_movement_responses_common_timebase_across_fps(self, mock_session_series,
                                                           tmp_path):
        """Different camera fps → identical trace time length (resampled to POSE_FS)."""
        r30 = self._movement_responses(
            self._make_pose_session(mock_session_series, tmp_path / '30', fs=30))
        r99 = self._movement_responses(
            self._make_pose_session(mock_session_series, tmp_path / '99', fs=99))
        assert r30['paw'].sizes['time'] == r99['paw'].sizes['time'] == 60

    def test_movement_responses_include_motion_energy(self, mock_session_series,
                                                      tmp_path):
        """pose + ME present → the LP labels plus a motion_energy channel."""
        from iblnm.config import POSE_MEASURES
        ps = self._make_pose_session(mock_session_series, tmp_path,
                                     motion_energy=True)
        responses = self._movement_responses(ps)
        assert set(responses) == set(POSE_MEASURES) | {'motion_energy'}

    def test_movement_responses_motion_energy_only(self, mock_session_series,
                                                   tmp_path):
        """ME present, no pose → exactly ['motion_energy']."""
        ps = self._make_pose_session(mock_session_series, tmp_path,
                                     motion_energy=True)
        del ps.pose
        assert list(self._movement_responses(ps)) == ['motion_energy']

    def test_movement_responses_lp_only_when_no_motion_energy(self,
                                                              mock_session_series,
                                                              tmp_path):
        """pose present, no motion energy → only the LP labels."""
        from iblnm.config import POSE_MEASURES
        ps = self._make_pose_session(mock_session_series, tmp_path)
        assert not hasattr(ps, 'motion_energy')
        assert set(self._movement_responses(ps)) == set(POSE_MEASURES)

    def test_movement_signals_empty_without_sources(self, mock_session_series,
                                                    tmp_path):
        """Neither pose nor motion energy → no signals, hence no responses."""
        ps = self._make_pose_session(mock_session_series, tmp_path)
        del ps.pose
        assert ps.extract_movement_signals() == {}
        assert self._movement_responses(ps) == {}

    @staticmethod
    def _xcorr_session(mock_session_series, wheel_times=None):
        """Build a session with an imposed late-third paw/wheel shift.

        ``wheel_times`` overrides the wheel sample times (default: the uniform
        grid); used to exercise non-uniform / float32 timestamps.
        """
        from iblnm.data import PhotometrySession
        fs, dur, shift = 100, 60.0, 8  # shift in samples
        t = np.arange(0, dur, 1 / fs)
        rng = np.random.default_rng(0)
        freqs = rng.uniform(1.0, 10.0, 40)
        phases = rng.uniform(0, 2 * np.pi, 40)
        def base(tt):
            return np.sin(2 * np.pi * freqs[:, None] * tt[None, :]
                          + phases[:, None]).sum(0)
        # Wheel speed used by the method is |velocity|, so build both signals
        # from the same non-negative pattern for a lag-0 match in aligned thirds.
        wheel_velocity = base(t)
        # Late third: paw pattern leads the wheel by `shift` samples.
        paw_eval = np.where(t >= (2 / 3) * dur, t + shift / fs, t)
        paw_speed = np.abs(base(paw_eval))
        # Integrate paw speed to x positions so keypoint_speed recovers it.
        paw_x = np.concatenate([[0.0], np.cumsum(paw_speed[1:])])

        ps = PhotometrySession(mock_session_series, one=MagicMock(),
                               load_data=False)
        n = t.size
        ps.pose = pd.DataFrame({
            'paw_l_x': paw_x, 'paw_l_y': np.zeros(n), 'paw_l_likelihood': np.ones(n),
            'paw_r_x': np.zeros(n), 'paw_r_y': np.zeros(n),
            'paw_r_likelihood': np.zeros(n),  # untracked → does not contribute
        })
        ps.pose_times = t
        ps.wheel_velocity = pd.Series(
            wheel_velocity, index=t if wheel_times is None else wheel_times)
        return ps, shift, fs

    def test_run_pose_qc_recovers_drift(self, mock_session_series):
        """An imposed late-third paw/wheel shift surfaces in pose_xcorr['drift']."""
        ps, shift, fs = self._xcorr_session(mock_session_series)
        ps.run_pose_qc()
        np.testing.assert_allclose(ps.pose_xcorr['peak_lags'][0], 0.0, atol=1 / fs)
        np.testing.assert_allclose(ps.pose_xcorr['drift'], shift / fs, atol=1 / fs)

    def test_run_pose_qc_float32_wheel_times(self, mock_session_series):
        """float32 (non-uniform) wheel times do not raise — regression for the
        movements() even-sampling crash; drift stays finite."""
        ps, shift, fs = self._xcorr_session(mock_session_series)
        # float32 storage makes consecutive dt non-uniform well above the 1e-10
        # tolerance that brainbox.movements() asserted on (the crash class).
        ps.wheel_velocity.index = ps.wheel_velocity.index.to_numpy().astype(
            np.float32)
        assert not np.all(np.abs(np.diff(ps.wheel_velocity.index.to_numpy())
                                 - (1 / fs)) < 1e-10)  # genuinely non-uniform
        ps.run_pose_qc()
        assert np.isfinite(ps.pose_xcorr['drift'])


# =============================================================================
# Task Performance Method Tests
# =============================================================================

def _make_training_trials(n=200, seed=42):
    """Mock training trials (single 0.5 block)."""
    np.random.seed(seed)
    contrasts = np.random.choice([0, 0.0625, 0.125, 0.25, 0.5, 1.0], size=n)
    sides = np.random.choice([-1, 1], size=n)
    contrast_left = np.where(sides == -1, contrasts, 0).astype(float)
    contrast_right = np.where(sides == 1, contrasts, 0).astype(float)
    choice = sides.copy()
    nogo_idx = np.random.choice(n, size=10, replace=False)
    choice[nogo_idx] = 0
    feedback_type = np.where(choice == sides, 1, -1)
    feedback_type[choice == 0] = -1
    return pd.DataFrame({
        'contrastLeft': contrast_left,
        'contrastRight': contrast_right,
        'contrast': contrasts,
        'choice': choice,
        'feedbackType': feedback_type,
        'probabilityLeft': np.full(n, 0.5),
    })


def _make_biased_trials(seed=42):
    """Mock biased trials with 20/50/80 blocks."""
    np.random.seed(seed)
    probability_left = np.concatenate([
        np.full(50, 0.5), np.full(50, 0.2), np.full(50, 0.8), np.full(50, 0.5),
    ])
    n = len(probability_left)
    contrasts = np.random.choice([0, 0.0625, 0.125, 0.25, 0.5, 1.0], size=n)
    sides = np.random.choice([-1, 1], size=n)
    contrast_left = np.where(sides == -1, contrasts, 0).astype(float)
    contrast_right = np.where(sides == 1, contrasts, 0).astype(float)
    choice = sides.copy()
    nogo_idx = np.random.choice(n, size=10, replace=False)
    choice[nogo_idx] = 0
    feedback_type = np.where(choice == sides, 1, -1)
    feedback_type[choice == 0] = -1
    return pd.DataFrame({
        'contrastLeft': contrast_left,
        'contrastRight': contrast_right,
        'contrast': contrasts,
        'choice': choice,
        'feedbackType': feedback_type,
        'probabilityLeft': probability_left,
    })


class TestExtractTrialTimings:
    """Tests for PhotometrySession.extract_trial_timings()."""

    def _session(self, series, trials):
        from iblnm.data import PhotometrySession
        session = PhotometrySession(series, one=MagicMock(), load_data=False)
        session.trials = trials
        return session

    def test_trial_timings_derives_the_three_durations(self, mock_session_series):
        """The three durations are the differences the models are fitted on."""
        from iblnm.config import STIM_ONSET_EVENT
        trials = pd.DataFrame({
            'trial': [0, 3, 7],
            STIM_ONSET_EVENT: [10.0, 20.0, 30.0],
            'firstMovement_times': [10.2, 20.5, np.nan],
            'response_times': [10.9, 21.0, 31.5],
        })
        session = self._session(mock_session_series, trials)

        out = session.extract_trial_timings()

        np.testing.assert_allclose(out['reaction_time'], [0.2, 0.5, np.nan])
        np.testing.assert_allclose(out['movement_time'], [0.7, 0.5, np.nan])
        np.testing.assert_allclose(out['response_time'], [0.9, 1.0, 1.5])

    def test_trial_timings_nan_without_the_movement_column(
            self, mock_session_series):
        """A session extracted without movement onsets scores NaN, not an error.

        `firstMovement_times` is absent from some sessions' tables, and the
        pass that calls this cannot know which — so the two durations that need
        it come back empty and the third is still derived.
        """
        from iblnm.config import STIM_ONSET_EVENT
        trials = pd.DataFrame({
            'trial': [0, 1],
            STIM_ONSET_EVENT: [10.0, 20.0],
            'response_times': [10.9, 21.0],
        })
        session = self._session(mock_session_series, trials)

        out = session.extract_trial_timings()

        assert out['reaction_time'].isna().all()
        assert out['movement_time'].isna().all()
        np.testing.assert_allclose(out['response_time'], [0.9, 1.0])

    def test_trial_timings_keeps_the_rows_and_trial_index(
            self, mock_session_series):
        """The columns are added onto the trials table, which is not reindexed.

        `trial` is the stored ONE trial index and need not be contiguous; the
        response matrices are keyed by it, so a pass that regenerated it would
        break the join.
        """
        from iblnm.config import STIM_ONSET_EVENT
        trials = pd.DataFrame({
            'trial': [0, 3, 7],
            'choice': [1, -1, 1],
            STIM_ONSET_EVENT: [10.0, 20.0, 30.0],
            'firstMovement_times': [10.2, 20.5, 30.4],
            'response_times': [10.9, 21.0, 31.5],
        })
        session = self._session(mock_session_series, trials)

        out = session.extract_trial_timings()

        assert out is session.trials
        assert len(out) == 3
        assert list(out['trial']) == [0, 3, 7]
        assert list(out['choice']) == [1, -1, 1]


class TestAddTrialColumns:
    """Tests for PhotometrySession.add_trial_columns()."""

    def _session(self, series, trials):
        from iblnm.data import PhotometrySession
        session = PhotometrySession(series, one=MagicMock(), load_data=False)
        session.trials = trials
        return session

    def _trials(self):
        return pd.DataFrame({
            'trial': [0, 3, 7, 9],
            'choice': [1, -1, 1, -1],
        })

    def test_add_trial_columns_joins_a_partial_frame_on_trial(
            self, mock_session_series):
        """A frame covering some trials adds its columns without dropping rows.

        The payload is keyed by `trial`, the stored ONE trial index, which need
        not be contiguous — so the join is on that column, not on row position.
        """
        session = self._session(mock_session_series, self._trials())
        payload = pd.DataFrame(
            {'response': [0.5, 1.5]}, index=pd.Index([3, 9], name='trial'))

        out = session.add_trial_columns(payload)

        assert out is session.trials
        assert len(out) == 4
        assert list(out['trial']) == [0, 3, 7, 9]
        np.testing.assert_allclose(
            out['response'], [np.nan, 0.5, np.nan, 1.5])

    def test_add_trial_columns_lands_an_array_under_the_given_name(
            self, mock_session_series):
        """`wheel_peak_velocity` is an array with no keys of its own.

        It comes off the wheel response matrix one value per trial, in the
        table's own order, so it is aligned by position and named by the
        caller — `peak_velocity`, the name the formulas use.
        """
        session = self._session(mock_session_series, self._trials())

        out = session.add_trial_columns(np.array([1.0, 2.0, 3.0, 4.0]))

        assert len(out) == 4
        np.testing.assert_allclose(out['peak_velocity'], [1.0, 2.0, 3.0, 4.0])

    def test_add_trial_columns_rejects_repeated_trial_keys(
            self, mock_session_series):
        """A many-to-one payload would silently multiply the table's rows.

        The response magnitudes are keyed by fiber x event x trial; handing one
        over without selecting a single fiber and event repeats every trial key,
        and the join would grow the table instead of failing.
        """
        session = self._session(mock_session_series, self._trials())
        payload = pd.DataFrame(
            {'response': [0.5, 1.5, 2.5]},
            index=pd.Index([3, 3, 9], name='trial'),
        )

        with pytest.raises(ValueError):
            session.add_trial_columns(payload)

        assert len(session.trials) == 4
        assert 'response' not in session.trials

    def test_add_trial_columns_names_an_unnamed_series(
            self, mock_session_series):
        """A Series carries one column, and may not carry its name with it."""
        session = self._session(mock_session_series, self._trials())
        payload = pd.Series([0.5, 1.5], index=pd.Index([3, 9], name='trial'))

        out = session.add_trial_columns(payload, name='response')

        np.testing.assert_allclose(
            out['response'], [np.nan, 0.5, np.nan, 1.5])

    def test_add_trial_columns_rejects_a_positionally_indexed_frame(
            self, mock_session_series):
        """A frame indexed by row position is not trial-indexed.

        `trial` is the stored ONE index and skips the trials ONE dropped, so a
        RangeIndex payload lines up with the wrong trials wherever the two
        diverge — silently, since the join would still find keys 0 and 3.
        """
        session = self._session(mock_session_series, self._trials())
        payload = pd.DataFrame({'response': [0.5, 1.5, 2.5, 3.5]})

        with pytest.raises(ValueError):
            session.add_trial_columns(payload)

        assert 'response' not in session.trials


class TestFilterTrials:
    """Tests for PhotometrySession.filter_trials() and the `trials` view."""

    def _session(self, series, trials):
        from iblnm.data import PhotometrySession
        session = PhotometrySession(series, one=MagicMock(), load_data=False)
        session.trials = trials
        return session

    def _trials(self):
        """Six trials, each failing exactly one criterion but the first two."""
        return pd.DataFrame({
            'trial': [0, 1, 2, 3, 4, 5],
            'choice': [1, -1, 0, 1, -1, 1],
            'response_time': [0.8, 1.2, 0.9, 0.02, 1.1, 0.7],
            'reaction_time': [0.2, 0.3, 0.25, 0.1, -0.4, 0.15],
            'probabilityLeft': [0.5, 0.5, 0.5, 0.5, 0.5, 0.8],
            'peak_velocity': [1.0, 2.0, 3.0, 4.0, 5.0, np.nan],
        })

    def test_filter_trials_drops_only_the_trials_each_criterion_names(
            self, mock_session_series):
        """One keyword per exclusion, each recomputing the mask from scratch.

        The behavioral criteria are the ones the retired analysis-side filter
        carried: no-go trials and false starts, plus the block restriction.
        """
        from iblnm.config import MIN_RESPONSE_TIME
        session = self._session(mock_session_series, self._trials())

        session.filter_trials(exclude_nogo=True)
        assert list(session.trials['trial']) == [0, 1, 3, 4, 5]

        session.filter_trials(min_response_time=MIN_RESPONSE_TIME)
        assert list(session.trials['trial']) == [0, 1, 2, 4, 5]

        session.filter_trials(probability_left=0.5)
        assert list(session.trials['trial']) == [0, 1, 2, 3, 4]

        session.filter_trials(complete=['peak_velocity'])
        assert list(session.trials['trial']) == [0, 1, 2, 3, 4]

    def test_filter_trials_without_arguments_clears_a_narrower_mask(
            self, mock_session_series):
        """The unfiltered frame is reachable without a second method.

        This is the one divergence from `filter_sessions`, whose bare call
        applies the analysis defaults instead.
        """
        session = self._session(mock_session_series, self._trials())
        session.filter_trials(exclude_nogo=True, probability_left=0.5)
        assert len(session.trials) == 4

        session.filter_trials()

        assert list(session.trials['trial']) == [0, 1, 2, 3, 4, 5]

    def test_filter_trials_bounds_drops_values_outside_the_named_range(
            self, mock_session_series):
        """`bounds` is the value criterion, `complete` only the blank one.

        A column can be present and still unusable: `code_predictors` takes
        `log10(reaction_time)`, so a zero or negative reaction time codes to
        NaN downstream even though the trials table carries a value for it.
        The comparison is the `(comparison, cutoff)` pair `filter_sessions`
        already takes for the photometry QC, and a NaN fails every comparison,
        so a bound implies the completeness the column would otherwise need.
        """
        trials = pd.DataFrame({
            'trial': [0, 1, 2, 3, 4],
            'reaction_time': [0.2, 0.0, -0.4, np.nan, 0.15],
            'peak_velocity': [1.0, 2.0, 3.0, 4.0, 9.0],
        })
        session = self._session(mock_session_series, trials)

        session.filter_trials(bounds={'reaction_time': ('>', 0)})
        assert list(session.trials['trial']) == [0, 4]

        session.filter_trials(bounds={'reaction_time': ('>=', 0)})
        assert list(session.trials['trial']) == [0, 1, 4]

        session.filter_trials(bounds={'reaction_time': ('>', 0),
                                      'peak_velocity': ('<', 5)})
        assert list(session.trials['trial']) == [0]

    def test_filter_trials_records_the_last_call_alone(
            self, mock_session_series):
        """`_trial_filters` is what is in force, not what has ever been asked.

        The mask is recomputed from scratch on every call, so a record that
        accumulated would claim exclusions the view does not carry — and
        `fit_region_responses` reads it to decide whether the response column
        it is about to model was required to be present.
        """
        session = self._session(mock_session_series, self._trials())

        session.filter_trials(exclude_nogo=True, complete=['peak_velocity'])
        assert session._trial_filters == {
            'exclude_nogo': True, 'complete': ['peak_velocity']}

        session.filter_trials(probability_left=0.5)
        assert session._trial_filters == {'probability_left': 0.5}

        session.filter_trials()
        assert session._trial_filters == {}

    def test_filter_trials_view_keeps_the_lazy_load_contract(
            self, mock_session_series):
        """A session carrying no trials has no `trials`, as before the property.

        Every load method guards on `hasattr`, so a view that answered with an
        empty frame instead of raising would send `load_trials` past its own
        check and leave the session silently empty.
        """
        from iblnm.data import PhotometrySession
        session = PhotometrySession(
            mock_session_series, one=MagicMock(), load_data=False)

        assert not hasattr(session, 'trials')

        session.trials = self._trials()
        assert hasattr(session, 'trials')

    def test_filter_trials_view_is_the_frame_extract_writes_to(
            self, mock_session_series):
        """Unfiltered, the view is the stored table, not a copy of it.

        `extract_trial_timings` and `add_trial_columns` assign onto
        `self.trials`; were the unfiltered view a copy, those columns would land
        on a temporary and vanish.
        """
        session = self._session(mock_session_series, self._trials())

        session.trials['movement_time'] = 1.0

        session.filter_trials(exclude_nogo=True)
        assert 'movement_time' in session.trials


class TestExtractPerformance:
    """Tests for PhotometrySession.extract_performance()."""

    def _session(self, series, session_type, trials):
        from iblnm.data import PhotometrySession
        series = series.copy()
        series['session_type'] = session_type
        session = PhotometrySession(series, one=MagicMock(), load_data=False)
        session.trials = trials
        return session

    def test_biased_returns_basic_and_block_keys(self, mock_session_series):
        """A blocked session is scored with both halves in one call."""
        session = self._session(mock_session_series, 'biased', _make_biased_trials())
        result = session.extract_performance()
        for key in ['n_trials', 'contrasts', 'fraction_correct',
                    'fraction_correct_easy', 'nogo_fraction', 'psych_50_bias',
                    'psych_50_threshold', 'psych_50_r_squared', 'psych_50_n_trials',
                    'psych_20_bias', 'psych_80_bias', 'bias_shift']:
            assert key in result, f"Missing key: {key}"
        assert result is session.performance

    def test_training_omits_block_keys(self, mock_session_series):
        """An unblocked session type is scored with the basic half only."""
        session = self._session(mock_session_series, 'training',
                                _make_training_trials())
        result = session.extract_performance()
        assert not any(key.startswith(('psych_20', 'psych_80')) for key in result)
        assert 'bias_shift' not in result

    def test_no_bias_shift_without_both_blocks(self, mock_session_series):
        """A blocked session type presenting only the 0.5 block has no shift."""
        session = self._session(mock_session_series, 'ephys',
                                _make_training_trials())
        result = session.extract_performance()
        assert 'bias_shift' not in result

    def test_writes_nothing(self, mock_session_series, tmp_path):
        """Scoring is pure: the H5 file absent before the call stays absent."""
        session = self._session(mock_session_series, 'biased', _make_biased_trials())
        session.filepath = tmp_path / f'{session.eid}.h5'
        session.extract_performance()
        assert not session.filepath.exists()

    def test_raises_without_trials(self, mock_session_series):
        """Scoring a session that never fetched its trials raises.

        The processing tier reads its input straight off the session, so a
        missing input surfaces as an `AttributeError` for the caller's error
        handler rather than as an empty score.
        """
        from iblnm.data import PhotometrySession
        session = PhotometrySession(mock_session_series, one=MagicMock(),
                                    load_data=False)
        with pytest.raises(AttributeError):
            session.extract_performance()


# =============================================================================
# QC Method Tests
# =============================================================================

def _score_neurophotometrics(session, n_band_inversions=0, n_early_samples=0):
    """Score a fetched source table with both metrics mocked out."""
    from unittest.mock import patch
    session.neurophotometrics = pd.DataFrame({'col1': [1.0, 2.0]},
                                             index=[0.0, 1.0])
    with patch('iblnm.data.metrics') as mock_metrics:
        mock_metrics.n_band_inversions.return_value = n_band_inversions
        mock_metrics.n_early_samples.return_value = n_early_samples
        return session.run_neurophotometrics_qc()


class TestRunNeurophotometricsQc:
    """Tests for PhotometrySession.run_neurophotometrics_qc."""

    def test_stores_metric_values(self, mock_photometry_session):
        session = mock_photometry_session
        _score_neurophotometrics(session, n_band_inversions=3, n_early_samples=5)
        assert session.neurophotometrics_qc == {'n_band_inversions': 3.0,
                                                'n_early_samples': 5.0}

    def test_scores_the_fetched_table_without_fetching(self,
                                                       mock_photometry_session):
        """It reads `self.neurophotometrics`; the fetch is the caller's job."""
        from unittest.mock import patch
        session = mock_photometry_session
        with patch.object(session, 'fetch_neurophotometrics') as fetch:
            _score_neurophotometrics(session, n_early_samples=2)
        fetch.assert_not_called()

    def test_writes_nothing(self, mock_photometry_session):
        """The computation is pure: scoring alone leaves no H5 file behind."""
        session = mock_photometry_session
        assert not session.filepath.exists()
        _score_neurophotometrics(session, n_band_inversions=1)
        assert not session.filepath.exists()


def _tidy_qc(metric='n_unique_samples', band='GCaMP', region='VTA',
             values=(0.8, 0.9)):
    """One tidy `qc_signals` frame: a whole-signal row plus one row per window."""
    return pd.DataFrame({
        'band': [band] * (len(values) + 1),
        'brain_region': [region] * (len(values) + 1),
        'metric': [metric] * (len(values) + 1),
        'value': [np.mean(values), *values],
        'window': [np.nan, *range(len(values))],
    })


class TestRunPhotometryQc:
    """Tests for PhotometrySession.run_photometry_qc."""

    def test_stores_band_suffixed_metrics_per_region(self, mock_photometry_session):
        from unittest.mock import patch
        session = mock_photometry_session
        tidy = pd.concat([
            _tidy_qc(band='GCaMP', values=(0.8, 0.9)),
            _tidy_qc(band='Isosbestic', values=(0.2, 0.4)),
        ])
        with patch('iblnm.data.qc_signals', return_value=tidy):
            scored = session.run_photometry_qc(sliding_metrics=['n_unique_samples'])
        assert scored is session.photometry_qc
        assert set(session.photometry_qc) == {'VTA'}
        assert set(session.photometry_qc['VTA']) == {
            'n_unique_samples_GCaMP', 'n_unique_samples_Isosbestic'}

    def test_writes_nothing(self, mock_photometry_session):
        """The computation is pure: scoring alone leaves no H5 file behind."""
        from unittest.mock import patch
        session = mock_photometry_session
        assert not session.filepath.exists()
        with patch('iblnm.data.qc_signals', return_value=_tidy_qc()):
            session.run_photometry_qc(sliding_metrics=['n_unique_samples'])
        assert not session.filepath.exists()

    def test_splits_undetrended_metrics_into_own_call(self, mock_photometry_session):
        """n_unique_samples is scored without detrending, the rest with it."""
        from unittest.mock import patch
        session = mock_photometry_session
        with patch('iblnm.data.qc_signals', return_value=_tidy_qc()) as mock_qc:
            session.run_photometry_qc(
                sliding_metrics=['n_unique_samples', 'ar_score'],
                sliding_kwargs={'w_len': 120, 'step_len': 60, 'detrend': True},
            )
        assert mock_qc.call_count == 2
        calls = {call.kwargs['sliding_kwargs']['detrend']: call.kwargs
                 for call in mock_qc.call_args_list}
        assert [m.__name__ for m in calls[False]['metrics']] == ['n_unique_samples']
        assert [m.__name__ for m in calls[True]['metrics']] == ['ar_score']
        for kwargs in calls.values():
            assert kwargs['sliding_kwargs']['w_len'] == 120
            assert kwargs['sliding_kwargs']['step_len'] == 60

    def test_aggregates_each_metric_by_its_own_reducer(self, mock_photometry_session):
        """n_unique_samples takes the windows' q10, ar_score their mean."""
        from unittest.mock import patch
        session = mock_photometry_session
        windows = (0.1, 0.8, 0.9, 1.0)
        # One frame per call, in the order run_photometry_qc issues them:
        # un-detrended first, detrended second.
        per_call = [_tidy_qc(metric='n_unique_samples', values=windows),
                    _tidy_qc(metric='ar_score', values=windows)]
        with patch('iblnm.data.qc_signals', side_effect=per_call):
            session.run_photometry_qc(
                sliding_metrics=['n_unique_samples', 'ar_score'])
        stored = session.photometry_qc['VTA']
        assert stored['n_unique_samples_GCaMP'] == pytest.approx(0.31)
        assert stored['ar_score_GCaMP'] == pytest.approx(0.7)

    def test_propagates_qc_signals_failure(self, mock_photometry_session):
        from unittest.mock import patch
        session = mock_photometry_session
        with patch('iblnm.data.qc_signals', side_effect=Exception("qc_signals failed")):
            with pytest.raises(Exception, match="qc_signals failed"):
                session.run_photometry_qc()


class TestLoadPhotometryQc:
    """`load_photometry_qc` returns the stored product, scoring if absent."""

    def test_scores_when_absent(self, mock_photometry_session):
        from unittest.mock import patch
        session = mock_photometry_session
        with patch('iblnm.data.qc_signals', return_value=_tidy_qc()):
            with patch.object(type(session), 'load_raw_photometry') as fetch:
                stored = session.load_photometry_qc()
        fetch.assert_called_once()
        assert set(stored) == {'VTA'}
        assert 'n_unique_samples_GCaMP' in stored['VTA']
        assert session.stored_product_exists('photometry/raw/qc')

    def test_reads_stored_product_without_rescoring(self, mock_photometry_session,
                                                    mock_session_series):
        from unittest.mock import patch
        from iblnm.data import PhotometrySession
        session = mock_photometry_session
        with patch('iblnm.data.qc_signals', return_value=_tidy_qc()):
            with patch.object(type(session), 'load_raw_photometry'):
                built = session.load_photometry_qc()

        fresh = PhotometrySession(mock_session_series, one=MagicMock(),
                                  load_data=False)
        fresh.filepath = session.filepath
        with patch('iblnm.data.qc_signals') as score:
            assert fresh.load_photometry_qc() == built
        score.assert_not_called()

class TestLoadNeurophotometricsQc:
    """`load_neurophotometrics_qc` returns the stored product, scoring if absent."""

    def _build(self, session, **metric_values):
        """Fetch-and-score through the load path, the source table mocked out."""
        from unittest.mock import patch
        table = pd.DataFrame({'col1': [1.0, 2.0]}, index=[0.0, 1.0])

        def _assign():
            session.neurophotometrics = table

        with patch.object(session, 'fetch_neurophotometrics',
                          side_effect=_assign):
            with patch('iblnm.data.metrics') as mock_metrics:
                mock_metrics.n_band_inversions.return_value = metric_values.get(
                    'n_band_inversions', 0)
                mock_metrics.n_early_samples.return_value = metric_values.get(
                    'n_early_samples', 0)
                return session.load_neurophotometrics_qc()

    def test_fetches_and_scores_when_absent(self, mock_photometry_session):
        session = mock_photometry_session
        assert self._build(session, n_early_samples=4) == {
            'n_band_inversions': 0.0, 'n_early_samples': 4.0}

    def test_writes_group_although_source_table_is_never_stored(
            self, mock_photometry_session):
        """The neurophotometrics QC group persists without its source table."""
        import h5py
        session = mock_photometry_session
        self._build(session, n_band_inversions=1)
        with h5py.File(session.filepath, 'r') as h5:
            group = h5['photometry/neurophotometrics/qc']
            assert group.attrs['n_band_inversions'] == 1.0
            assert list(h5['photometry/neurophotometrics']) == ['qc']
        assert session.stored_product_exists('photometry/neurophotometrics/qc')

    def test_propagates_fetch_failure(self, mock_photometry_session):
        from unittest.mock import patch
        session = mock_photometry_session
        with patch.object(session, 'fetch_neurophotometrics',
                          side_effect=Exception("load failed")):
            with pytest.raises(Exception, match="load failed"):
                session.load_neurophotometrics_qc()

    def test_reads_stored_product_without_rescoring(self, mock_photometry_session,
                                                    mock_session_series):
        from unittest.mock import patch
        from iblnm.data import PhotometrySession
        session = mock_photometry_session
        built = self._build(session, n_early_samples=4)

        fresh = PhotometrySession(mock_session_series, one=MagicMock(),
                                  load_data=False)
        fresh.filepath = session.filepath
        with patch.object(PhotometrySession, 'fetch_neurophotometrics') as fetch:
            assert fresh.load_neurophotometrics_qc() == built
        fetch.assert_not_called()


# =============================================================================
# Baseline Subtraction Tests
# =============================================================================

def _make_responses(tpts, vals, region='R', event='e'):
    """Build a minimal (1 event, n_trials, n_times) DataArray for one region."""
    import xarray as xr
    data = np.array([[vals]] if vals.ndim == 1 else [vals])
    return xr.DataArray(
        data,
        dims=['event', 'trial', 'time'],
        coords={
            'event':  [event],
            'trial':  np.arange(data.shape[1]),
            'time':   tpts,
        },
    )


class TestSubtractBaseline:
    """Tests for PhotometrySession.subtract_baseline."""

    def _session(self, mock_session_series):
        from iblnm.data import PhotometrySession
        return PhotometrySession(mock_session_series, one=MagicMock(), load_data=False)

    def test_subtracts_pretrial_mean(self, mock_session_series):
        session = self._session(mock_session_series)
        tpts = np.array([-1.0, -0.5, -0.1, 0.5, 1.0])
        # window=(-1, 0) → tpts[0:3]=[-1, -0.5, -0.1], mean=4.0
        vals = np.array([2., 4., 6., 8., 10.])
        responses = _make_responses(tpts, vals)
        result = session.subtract_baseline(responses, window=(-1.0, 0.0))
        np.testing.assert_allclose(result.values[0, 0], [-2., 0., 2., 4., 6.])

    def test_subtracts_per_trial(self, mock_session_series):
        """Each trial gets its own baseline removed."""
        session = self._session(mock_session_series)
        tpts = np.array([-1.0, -0.5, 0.5, 1.0])
        # window=(-1, 0) → tpts[0:2]=[-1, -0.5]
        # trial 0: [2, 4, 6, 8], baseline=3.0 → [-1, 1, 3, 5]
        # trial 1: [10, 20, 30, 40], baseline=15.0 → [-5, 5, 15, 25]
        vals = np.array([[2., 4., 6., 8.], [10., 20., 30., 40.]])
        responses = _make_responses(tpts, vals)
        result = session.subtract_baseline(responses, window=(-1.0, 0.0))
        np.testing.assert_allclose(result.values[0, 0], [-1., 1., 3., 5.])
        np.testing.assert_allclose(result.values[0, 1], [-5., 5., 15., 25.])

    def test_does_not_modify_input(self, mock_session_series):
        """Returns new DataArray; input unchanged."""
        session = self._session(mock_session_series)
        tpts = np.array([-1.0, -0.5, 0.5, 1.0])
        vals = np.array([1., 2., 3., 4.])
        responses = _make_responses(tpts, vals)
        original_vals = responses.values.copy()
        result = session.subtract_baseline(responses, window=(-1.0, 0.0))
        np.testing.assert_array_equal(responses.values, original_vals)
        assert result is not responses

    def test_empty_window_produces_nan(self, mock_session_series):
        """Window entirely outside time axis → baseline NaN → output all NaN."""
        session = self._session(mock_session_series)
        tpts = np.array([0.5, 1.0, 1.5])
        vals = np.array([1., 2., 3.])
        responses = _make_responses(tpts, vals)
        result = session.subtract_baseline(responses, window=(-1.0, 0.0))
        assert np.all(np.isnan(result.values))

    def test_default_window_uses_config_baseline(self, mock_session_series):
        """Default window should be BASELINE_WINDOW from config, not RESPONSE_WINDOW."""
        from iblnm.config import BASELINE_WINDOW
        session = self._session(mock_session_series)
        tpts = np.array([-0.3, -0.15, -0.05, 0.0, 0.5, 1.0])
        vals = np.array([1., 2., 3., 4., 5., 6.])
        responses = _make_responses(tpts, vals)
        # Call without explicit window — should use BASELINE_WINDOW
        result_default = session.subtract_baseline(responses)
        result_explicit = session.subtract_baseline(responses, window=BASELINE_WINDOW)
        np.testing.assert_array_equal(result_default.values, result_explicit.values)


# =============================================================================
# Event Masking Tests
# =============================================================================

class TestMaskSubsequentEvents:
    """Tests for PhotometrySession.mask_subsequent_events."""

    def _make_session_and_responses(self, mock_session_series):
        from iblnm.data import PhotometrySession
        import xarray as xr
        session = PhotometrySession(mock_session_series, one=MagicMock(), load_data=False)
        tpts = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
        data = np.ones((2, 2, 5))  # (event, trial, time)
        responses = xr.DataArray(
            data,
            dims=['event', 'trial', 'time'],
            coords={
                'event':  ['stimOnTrigger_times', 'firstMovement_times'],
                'trial':  [0, 1],
                'time':   tpts,
            },
        )
        # trial 0: dt = 0.3 - 0.0 = 0.3 → mask tpts > 0.3 (indices 3, 4)
        # trial 1: firstMovement = NaN → no masking
        session.trials = pd.DataFrame({
            'stimOnTrigger_times':        [0.0, 0.0],
            'firstMovement_times': [0.3, np.nan],
            'feedback_times':      [1.5, 1.5],
        })
        return session, responses

    def test_masks_times_after_each_named_event(self, mock_session_series):
        session, responses = self._make_session_and_responses(mock_session_series)
        result = session.mask_subsequent_events(
            responses, ['firstMovement_times'])
        mat = result.sel(event='stimOnTrigger_times').values
        assert np.isnan(mat[0, 3])       # trial 0, t=0.5 > 0.3 → NaN
        assert np.isnan(mat[0, 4])       # trial 0, t=1.0 > 0.3 → NaN
        assert not np.isnan(mat[0, 2])   # trial 0, t=0.0 ≤ 0.3 → kept
        assert not np.isnan(mat[1, 3])   # trial 1, NaN dt → not masked

    def test_two_masking_events_keep_only_what_both_keep(self,
                                                         mock_session_series):
        """The earliest named event decides, so the two masks intersect."""
        session, responses = self._make_session_and_responses(mock_session_series)
        result = session.mask_subsequent_events(
            responses, ['firstMovement_times', 'feedback_times'])
        mat = result.sel(event='stimOnTrigger_times').values
        assert np.isnan(mat[0, 3])       # trial 0, t=0.5 > 0.3 (firstMovement)
        assert not np.isnan(mat[0, 2])   # trial 0, t=0.0 ≤ 0.3 → kept
        assert not np.isnan(mat[1, 4])   # trial 1, NaN dt and t=1.0 ≤ 1.5

    def test_no_masking_events_blanks_nothing(self, mock_session_series):
        """The `baseline` entry names none, so its cut comes back whole."""
        session, responses = self._make_session_and_responses(mock_session_series)
        result = session.mask_subsequent_events(responses, [])
        np.testing.assert_array_equal(result.values, responses.values)

    def test_an_event_is_not_masked_at_itself(self, mock_session_series):
        """`feedback_times` blanks the stimulus plane and leaves its own whole.

        Masking a plane at its own event would blank every post-event sample,
        so the plane an entry is aligned to keeps its window.
        """
        import xarray as xr
        session, _ = self._make_session_and_responses(mock_session_series)
        session.trials['feedback_times'] = [0.3, 0.3]
        responses = xr.DataArray(
            np.ones((2, 2, 5)),
            dims=['event', 'trial', 'time'],
            coords={'event': ['stimOnTrigger_times', 'feedback_times'],
                    'trial': [0, 1],
                    'time': np.array([-1.0, -0.5, 0.0, 0.5, 1.0])},
        )
        result = session.mask_subsequent_events(responses, ['feedback_times'])
        assert np.isnan(result.sel(event='stimOnTrigger_times').values[0, 3])
        assert not np.any(np.isnan(result.sel(event='feedback_times').values))

    def test_nan_dt_not_masked(self, mock_session_series):
        """Trial 1 has NaN firstMovement → stimOn response fully intact."""
        session, responses = self._make_session_and_responses(mock_session_series)
        result = session.mask_subsequent_events(
            responses, ['firstMovement_times'])
        mat = result.sel(event='stimOnTrigger_times').values
        assert not np.any(np.isnan(mat[1]))

    def test_no_trials_returns_unchanged(self, mock_session_series):
        """If self.trials is None, return responses unchanged."""
        from iblnm.data import PhotometrySession
        session = PhotometrySession(mock_session_series, one=MagicMock(), load_data=False)
        session.trials = None
        tpts = np.array([-1.0, 0.0, 1.0])
        vals = np.array([1., 2., 3.])
        responses = _make_responses(tpts, vals)
        result = session.mask_subsequent_events(responses, ['feedback_times'])
        np.testing.assert_array_equal(result.values, responses.values)

    def test_event_absent_from_trials_skipped(self, mock_session_series):
        """A cut event the trials table has no column for → no error."""
        from iblnm.data import PhotometrySession
        import xarray as xr
        session = PhotometrySession(mock_session_series, one=MagicMock(), load_data=False)
        tpts = np.array([-1.0, 0.0, 1.0])
        data = np.ones((1, 2, 3))
        responses = xr.DataArray(
            data,
            dims=['event', 'trial', 'time'],
            coords={'event': ['goCueTrigger_times'],
                    'trial': [0, 1], 'time': tpts},
        )
        session.trials = pd.DataFrame({
            'stimOnTrigger_times':        [0.0, 0.0],
            'firstMovement_times': [0.3, 0.4],
            'feedback_times':      [1.5, 1.5],
        })
        # goCueTrigger_times is not a trials column → skip without error
        result = session.mask_subsequent_events(responses, ['feedback_times'])
        np.testing.assert_array_equal(result.values, responses.values)

    def test_masking_event_absent_from_trials_masks_nothing(
            self, mock_session_series):
        """A named masking event with no trials column → no error."""
        from iblnm.data import PhotometrySession
        import xarray as xr
        session = PhotometrySession(mock_session_series, one=MagicMock(), load_data=False)
        tpts = np.array([-1.0, 0.0, 1.0])
        responses = xr.DataArray(
            np.ones((1, 2, 3)),
            dims=['event', 'trial', 'time'],
            coords={'event': ['stimOnTrigger_times'],
                    'trial': [0, 1], 'time': tpts},
        )
        session.trials = pd.DataFrame({
            'stimOnTrigger_times': [0.0, 0.0],
            'feedback_times':      [0.3, 0.3],
        })
        result = session.mask_subsequent_events(responses, ['errorCue_times'])
        np.testing.assert_array_equal(result.values, responses.values)

    def test_masks_stimon_at_feedback(self, mock_session_series):
        """The `stimulus` entry's masking: stimOn blanked past feedback."""
        from iblnm.data import PhotometrySession
        import xarray as xr
        session = PhotometrySession(mock_session_series, one=MagicMock(), load_data=False)
        tpts = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
        responses = xr.DataArray(
            np.ones((1, 2, 5)),
            dims=['event', 'trial', 'time'],
            coords={'event': ['stimOnTrigger_times'], 'trial': [0, 1], 'time': tpts},
        )
        session.trials = pd.DataFrame({
            'stimOnTrigger_times':        [0.0, 0.0],
            'firstMovement_times': [np.nan, np.nan],
            'feedback_times':      [0.3, np.nan],
        })
        result = session.mask_subsequent_events(responses, ['feedback_times'])
        mat = result.sel(event='stimOnTrigger_times').values
        assert np.isnan(mat[0, 3])      # t=0.5 > feedback-stimOn=0.3 → masked
        assert np.isnan(mat[0, 4])      # t=1.0 > 0.3 → masked
        assert not np.isnan(mat[0, 2])  # t=0.0 ≤ 0.3 → kept
        assert not np.isnan(mat[1, 3])  # feedback NaN → not masked


class TestMatchPhotometryToMetadata:
    """_match_photometry_to_metadata renames columns to match brain_region metadata."""

    def _make_session(self, mock_session_series, brain_region, hemisphere):
        from iblnm.data import PhotometrySession
        series = mock_session_series.copy()
        series['brain_region'] = brain_region
        series['hemisphere'] = hemisphere
        session = PhotometrySession(series, one=MagicMock(), load_data=False)
        return session

    def test_renames_bare_to_suffixed(self, mock_session_series):
        """Bare column 'VTA' + metadata 'VTA-r' → renames to 'VTA-r'."""
        session = self._make_session(mock_session_series, ['VTA-r'], ['r'])
        t = np.linspace(0, 10, 100)
        session.photometry = {
            'GCaMP': pd.DataFrame({'VTA': np.ones(100)}, index=t),
            'Isosbestic': pd.DataFrame({'VTA': np.ones(100)}, index=t),
        }
        session._match_photometry_to_metadata()

        assert list(session.photometry['GCaMP'].columns) == ['VTA-r']
        assert list(session.photometry['Isosbestic'].columns) == ['VTA-r']

    def test_exact_match_no_rename(self, mock_session_series):
        """Columns already match metadata → no rename."""
        session = self._make_session(mock_session_series, ['VTA-r'], ['r'])
        t = np.linspace(0, 10, 100)
        session.photometry = {
            'GCaMP': pd.DataFrame({'VTA-r': np.ones(100)}, index=t),
        }
        session._match_photometry_to_metadata()

        assert list(session.photometry['GCaMP'].columns) == ['VTA-r']

    def test_midline_exact_match(self, mock_session_series):
        """Midline region 'DR' matches metadata 'DR' exactly."""
        session = self._make_session(mock_session_series, ['DR'], [None])
        t = np.linspace(0, 10, 100)
        session.photometry = {
            'GCaMP': pd.DataFrame({'DR': np.ones(100)}, index=t),
        }
        session._match_photometry_to_metadata()

        assert list(session.photometry['GCaMP'].columns) == ['DR']

    def test_bilateral_suffixed_exact_match(self, mock_session_series):
        """Bilateral NBM with suffixed columns matches metadata."""
        session = self._make_session(mock_session_series, ['NBM-l', 'NBM-r'], ['l', 'r'])
        t = np.linspace(0, 10, 100)
        session.photometry = {
            'GCaMP': pd.DataFrame({
                'NBM-l': np.ones(100), 'NBM-r': np.ones(100),
            }, index=t),
        }
        session._match_photometry_to_metadata()

        assert sorted(session.photometry['GCaMP'].columns) == ['NBM-l', 'NBM-r']

    def test_bilateral_bare_raises_ambiguous(self, mock_session_series):
        """Bare 'NBM' with metadata ['NBM-l','NBM-r'] → AmbiguousRegionMapping."""
        from iblnm.validation import AmbiguousRegionMapping
        session = self._make_session(mock_session_series, ['NBM-l', 'NBM-r'], ['l', 'r'])
        t = np.linspace(0, 10, 100)
        session.photometry = {
            'GCaMP': pd.DataFrame(
                np.ones((100, 2)), columns=['NBM', 'NBM'], index=t,
            ),
        }
        with pytest.raises(AmbiguousRegionMapping, match='multiple'):
            session._match_photometry_to_metadata()

    def test_complete_label_stands_against_other_metadata(self, mock_session_series):
        """Column 'VTA' with metadata ['DR'] → unchanged: the photometry is the authority."""
        session = self._make_session(mock_session_series, ['DR'], [''])
        t = np.linspace(0, 10, 100)
        session.photometry = {
            'GCaMP': pd.DataFrame({'VTA': np.ones(100)}, index=t),
        }
        session._match_photometry_to_metadata()

        assert list(session.photometry['GCaMP'].columns) == ['VTA']

    @pytest.mark.parametrize('label, metadata, expected', [
        ('DRN', ['DR'], 'DR'),
        ('NMB', ['NBM-l'], 'NBM-l'),
        ('SNC-r', ['SNc-r'], 'SNc-r'),
        ('DRN', [], 'DR'),
    ])
    def test_non_standard_label_corrected(self, mock_session_series, label, metadata, expected):
        """A misspelled region is corrected through REGION_NAME_FIXES, then completed."""
        session = self._make_session(mock_session_series, metadata, [''] * len(metadata))
        t = np.linspace(0, 10, 100)
        session.photometry = {
            'GCaMP': pd.DataFrame({label: np.ones(100)}, index=t),
            'Isosbestic': pd.DataFrame({label: np.ones(100)}, index=t),
        }
        session._match_photometry_to_metadata()

        assert list(session.photometry['GCaMP'].columns) == [expected]
        assert list(session.photometry['Isosbestic'].columns) == [expected]

    def test_shared_region_label_keeps_both(self, mock_session_series):
        """Two fibers labelled 'LC' are one region, hemisphere unrecorded: both kept."""
        session = self._make_session(mock_session_series, ['LC', 'LC'], ['', ''])
        t = np.linspace(0, 10, 100)
        signal = np.column_stack([np.zeros(100), np.ones(100)])
        session.photometry = {
            'GCaMP': pd.DataFrame(signal, columns=['LC', 'LC'], index=t),
        }
        session._match_photometry_to_metadata()

        assert list(session.photometry['GCaMP'].columns) == ['LC', 'LC']
        np.testing.assert_array_equal(session.photometry['GCaMP'].values, signal)

    def test_mixed_regions_rename(self, mock_session_series):
        """Multi-region: bare 'VTA' → 'VTA-r', midline 'DR' stays."""
        session = self._make_session(
            mock_session_series, ['VTA-r', 'DR'], ['r', None],
        )
        t = np.linspace(0, 10, 100)
        session.photometry = {
            'GCaMP': pd.DataFrame({'VTA': np.ones(100), 'DR': np.ones(100)}, index=t),
        }
        session._match_photometry_to_metadata()

        assert sorted(session.photometry['GCaMP'].columns) == ['DR', 'VTA-r']

    def test_empty_photometry_noop(self, mock_session_series):
        """Empty photometry dict → no error."""
        session = self._make_session(mock_session_series, ['VTA-r'], ['r'])
        session.photometry = {}
        session._match_photometry_to_metadata()  # should not raise

    def test_empty_brain_region_noop(self, mock_session_series):
        """Empty brain_region list → no error."""
        session = self._make_session(mock_session_series, [], [])
        t = np.linspace(0, 10, 100)
        session.photometry = {
            'GCaMP': pd.DataFrame({'VTA': np.ones(100)}, index=t),
        }
        session._match_photometry_to_metadata()  # should not raise


class TestTrialsPerformanceProduct:
    """The `trials/performance` product: behavioral scalars built from trials."""

    def _session(self, series, tmp_path, trials=None, session_type='training'):
        from iblnm.data import PhotometrySession
        series = series.copy()
        series['session_type'] = session_type
        ps = PhotometrySession(series, one=MagicMock(), load_data=False)
        ps.filepath = tmp_path / f'{ps.eid}.h5'
        ps.trials = trials
        return ps

    def test_built_product_roundtrips_and_reports_current(
            self, mock_session_series, tmp_path):
        """Building from trials stores a stamped product a reload reproduces."""
        ps = self._session(mock_session_series, tmp_path, _make_training_trials())
        built = ps.load_performance()
        assert ps.stored_product_exists('trials/performance')

        reopened = self._session(mock_session_series, tmp_path)
        reloaded = reopened.load_performance()
        assert reloaded == built

    def test_training_stores_no_block_keys(self, mock_session_series, tmp_path):
        """A training session has one block, so no 20/80 psychometrics are fit."""
        ps = self._session(mock_session_series, tmp_path, _make_training_trials())
        stored = ps.load_performance()
        assert {'n_trials', 'contrasts', 'fraction_correct', 'nogo_fraction',
                'psych_50_bias'} <= set(stored)
        assert not any(key.startswith(('psych_20', 'psych_80')) for key in stored)

    def test_biased_stores_block_keys(self, mock_session_series, tmp_path):
        """A biased session adds the per-block psychometrics and the bias shift."""
        ps = self._session(mock_session_series, tmp_path, _make_biased_trials(),
                           session_type='biased')
        stored = ps.load_performance()
        assert {'psych_20_bias', 'psych_80_bias', 'bias_shift'} <= set(stored)
        assert stored['contrasts'] == [0.0, 0.0625, 0.125, 0.25, 0.5, 1.0]


# =============================================================================
# PhotometrySessionGroup Tests
# =============================================================================

def _make_sessions_df(n_eids=2, regions_per=2):
    """Helper to build a session-level DataFrame with list columns."""
    rows = []
    region_names = ['VTA-r', 'DR-l', 'SNc-r', 'LC-l']
    target_names = ['target-0', 'target-1', 'target-2', 'target-3']
    for i in range(n_eids):
        rows.append({
            'eid': f'eid-{i}',
            'subject': f'subj-{i % 2}',
            'brain_region': [region_names[j] for j in range(regions_per)],
            'hemisphere': [region_names[j][-1] for j in range(regions_per)],
            'target_NM': [target_names[j] for j in range(regions_per)],
            'NM': 'NM-0',
            'session_type': 'biased',
            'start_time': '2024-01-01T10:00:00',
            'number': 1,
            'task_protocol': 'biased_protocol',
        })
    return pd.DataFrame(rows)


def _make_recordings_df(n_eids=2, regions_per=2):
    """Helper to build a recordings DataFrame (exploded)."""
    rows = []
    region_names = ['VTA-r', 'DR-l', 'SNc-r', 'LC-l']
    for i in range(n_eids):
        for j in range(regions_per):
            rows.append({
                'eid': f'eid-{i}',
                'subject': f'subj-{i % 2}',
                'brain_region': region_names[j],
                'hemisphere': region_names[j][-1],
                'target_NM': f'target-{j}',
                'NM': f'NM-{j}',
                'session_type': 'biased',
                'start_time': '2024-01-01T10:00:00',
                'number': 1,
                'task_protocol': 'biased_protocol',
            })
    return pd.DataFrame(rows)


class TestFromCatalog:
    """Tests for PhotometrySessionGroup.from_catalog."""

    def _make_catalog(self):
        """Return a minimal catalog DataFrame with parallel list columns."""
        return pd.DataFrame([
            {
                'eid': 'eid-1', 'subject': 'mouse_A',
                'session_type': 'biased', 'start_time': '2024-01-01T10:00:00',
                'number': 1, 'task_protocol': 'biased_protocol',
                'brain_region': ['VTA', 'SNc'], 'hemisphere': ['l', 'r'],
                'target_NM': ['VTA-DA', 'SNc-DA'], 'NM': 'DA',
            },
            {
                'eid': 'eid-2', 'subject': 'mouse_B',
                'session_type': 'training', 'start_time': '2024-01-02T10:00:00',
                'number': 1, 'task_protocol': 'training_protocol',
                'brain_region': ['DR'], 'hemisphere': ['l'],
                'target_NM': ['DR-5HT'], 'NM': '5HT',
            },
            {   # Mismatched lengths — should be dropped
                'eid': 'eid-3', 'subject': 'mouse_C',
                'session_type': 'biased', 'start_time': '2024-01-03T10:00:00',
                'number': 1, 'task_protocol': 'biased_protocol',
                'brain_region': ['VTA'], 'hemisphere': [],
                'target_NM': ['VTA-DA'], 'NM': 'DA',
            },
        ])

    def test_validates_parallel_columns(self):
        """from_catalog validates parallel list columns and drops mismatched."""
        from iblnm.data import PhotometrySessionGroup
        group = PhotometrySessionGroup.from_catalog(self._make_catalog(), one=MagicMock(), h5_dir=None)
        # eid-3 dropped (mismatched), eid-1 and eid-2 kept
        assert len(group.sessions) == 2
        assert 'eid-3' not in group.sessions['eid'].values

    def test_recordings_from_catalog(self):
        """recordings produces one row per region after from_catalog."""
        from iblnm.data import PhotometrySessionGroup
        group = PhotometrySessionGroup.from_catalog(self._make_catalog(), one=MagicMock(), h5_dir=None)
        group.filter_sessions(session_types=False, targetnms=False,
                              qc_blockers=set(), photometry_qc=False,
                              min_performance=False, required_contrasts=False)
        # eid-1 has 2 regions, eid-2 has 1
        assert len(group.recordings) == 3
        assert 'fiber_idx' in group.recordings.columns

    def test_filter_reflected_in_recordings(self):
        """Filtering by session type is reflected in recordings."""
        from iblnm.data import PhotometrySessionGroup
        group = PhotometrySessionGroup.from_catalog(self._make_catalog(), one=MagicMock(), h5_dir=None)
        group.filter_sessions(session_types=('biased',), targetnms=False,
                              qc_blockers=set(),
                              min_performance=False, required_contrasts=False)
        assert all(group.recordings['session_type'] == 'biased')

    def test_from_catalog_enforces_schema(self):
        """from_catalog fills missing schema columns with typed defaults."""
        from iblnm.data import PhotometrySessionGroup
        group = PhotometrySessionGroup.from_catalog(self._make_catalog(), one=MagicMock(), h5_dir=None)
        # 'lab' is in SESSION_SCHEMA but absent from the catalog fixture
        assert 'lab' in group._catalog.columns

    def test_from_catalog_without_a_connection(self):
        """No `one`: an offline group over stored sessions needs no Alyx."""
        from iblnm.data import PhotometrySessionGroup
        group = PhotometrySessionGroup.from_catalog(self._make_catalog(),
                                                    h5_dir=None)
        connected = PhotometrySessionGroup.from_catalog(
            self._make_catalog(), one=MagicMock(), h5_dir=None)
        assert group.one is None
        assert len(group.sessions) == len(connected.sessions)

    def test_recordings_reflects_refilter(self):
        """recordings updates automatically when filter_sessions is re-called."""
        from iblnm.data import PhotometrySessionGroup
        group = PhotometrySessionGroup.from_catalog(self._make_catalog(), one=MagicMock(), h5_dir=None)
        group.filter_sessions(session_types=('biased',), targetnms=False,
                              qc_blockers=set(),
                              min_performance=False, required_contrasts=False)
        assert all(group.recordings['session_type'] == 'biased')

        group.filter_sessions(session_types=('training',), targetnms=False,
                              qc_blockers=set(),
                              min_performance=False, required_contrasts=False)
        assert all(group.recordings['session_type'] == 'training')

    def test_logged_errors_scanned_from_h5(self, tmp_path):
        """from_catalog(h5_dir=...) scans /errors groups; a qc_blocker drops the session."""
        from iblnm.data import PhotometrySessionGroup
        from iblnm.validation import MissingRawData
        from tests.test_util import _write_session_h5
        _write_session_h5(tmp_path, 'eid-1', 'mouse_A', 'biased',
                          brain_region=['VTA'], errors=[MissingRawData('x')])
        _write_session_h5(tmp_path, 'eid-2', 'mouse_B', 'biased', brain_region=['DR'])
        catalog = pd.DataFrame([
            {'eid': 'eid-1', 'subject': 'mouse_A', 'session_type': 'biased',
             'start_time': '2024-01-01T10:00:00', 'number': 1, 'brain_region': ['VTA'],
             'hemisphere': ['l'], 'target_NM': ['VTA-DA'], 'NM': 'DA'},
            {'eid': 'eid-2', 'subject': 'mouse_B', 'session_type': 'biased',
             'start_time': '2024-01-02T10:00:00', 'number': 1, 'brain_region': ['DR'],
             'hemisphere': ['l'], 'target_NM': ['DR-5HT'], 'NM': '5HT'},
        ])
        group = PhotometrySessionGroup.from_catalog(
            catalog, one=MagicMock(), h5_dir=tmp_path)
        group.filter_sessions(session_types=False, targetnms=False,
                              qc_blockers={'MissingRawData'},
                              min_performance=False, required_contrasts=False,
                              photometry_qc=False)
        assert set(group.sessions['eid']) == {'eid-2'}

    def test_scan_reads_the_h5_afresh(self, tmp_path):
        """Nothing is cached: a group built against an empty directory sees no
        errors, however many times the scan has run before."""
        from iblnm.data import PhotometrySessionGroup
        from iblnm.validation import MissingRawData
        from tests.test_util import _write_session_h5
        _write_session_h5(tmp_path, 'eid-1', 'mouse_A', 'biased',
                          brain_region=['VTA'], errors=[MissingRawData('x')])
        catalog = pd.DataFrame([
            {'eid': 'eid-1', 'subject': 'mouse_A', 'session_type': 'biased',
             'start_time': '2024-01-01T10:00:00', 'number': 1,
             'brain_region': ['VTA'], 'hemisphere': ['l'],
             'target_NM': ['VTA-DA'], 'NM': 'DA'},
        ])
        scanned = PhotometrySessionGroup.from_catalog(
            catalog, one=MagicMock(), h5_dir=tmp_path)
        assert scanned._catalog['logged_errors'].iloc[0] == ['MissingRawData']

        rescanned = PhotometrySessionGroup.from_catalog(
            catalog, one=MagicMock(), h5_dir=tmp_path / 'empty')
        assert rescanned._catalog['logged_errors'].iloc[0] == []

    def test_no_h5_dir_leaves_logged_errors_empty(self):
        """Without h5_dir, from_catalog skips the scan and logged_errors are all empty."""
        from iblnm.data import PhotometrySessionGroup
        group = PhotometrySessionGroup.from_catalog(self._make_catalog(), one=MagicMock(), h5_dir=None)
        assert group._catalog['logged_errors'].apply(lambda x: x == []).all()

    def test_scan_h5_false_reuses_existing_column(self, tmp_path):
        """scan_h5=False skips the H5 scan and keeps a pre-existing
        logged_errors column without a merge collision."""
        from iblnm.data import PhotometrySessionGroup
        catalog = self._make_catalog()
        catalog['logged_errors'] = [['MissingRawData'] for _ in range(len(catalog))]
        group = PhotometrySessionGroup.from_catalog(
            catalog, one=MagicMock(), h5_dir=tmp_path, scan_h5=False)
        assert group._catalog['logged_errors'].apply(
            lambda x: x == ['MissingRawData']).all()


def _collector_catalog(session_types):
    """Catalog of single-region sessions, one row per (eid -> session_type)."""
    return pd.DataFrame([
        {'eid': eid, 'subject': f'mouse_{eid}', 'session_type': session_type,
         'start_time': '2024-01-01T10:00:00', 'number': 1,
         'brain_region': ['VTA'], 'hemisphere': ['l'],
         'target_NM': ['VTA-DA'], 'NM': 'DA'}
        for eid, session_type in session_types.items()
    ])


class TestGroupCollectErrors:
    """PhotometrySessionGroup.collect_errors reads the filtered sessions only."""

    def _group(self, tmp_path, session_types, scan_h5=False):
        from iblnm.data import PhotometrySessionGroup
        return PhotometrySessionGroup.from_catalog(
            _collector_catalog(session_types), one=None, h5_dir=tmp_path,
            scan_h5=scan_h5)

    def test_collects_errors_from_every_session(self, tmp_path):
        from tests.test_util import _write_session_h5
        _write_session_h5(tmp_path, 'eid-1', 'mouse_A',
                          errors=[ValueError("bad value")])
        _write_session_h5(tmp_path, 'eid-2', 'mouse_B',
                          errors=[TypeError("bad type"), KeyError("missing")])
        group = self._group(tmp_path, {'eid-1': 'biased', 'eid-2': 'biased'})

        df = group.collect_errors()

        assert len(df) == 3
        assert set(df['eid']) == {'eid-1', 'eid-2'}
        assert set(df['error_type']) == {'ValueError', 'TypeError', 'KeyError'}
        assert list(df.columns) == LOG_COLUMNS

    def test_filtered_out_session_contributes_nothing(self, tmp_path):
        """The behavior change: the directory walk ignored the group's filters."""
        from tests.test_util import _write_session_h5
        _write_session_h5(tmp_path, 'eid-in', 'mouse_A', 'biased',
                          errors=[ValueError("kept")])
        _write_session_h5(tmp_path, 'eid-out', 'mouse_B', 'training',
                          errors=[TypeError("dropped")])
        group = self._group(tmp_path, {'eid-in': 'biased', 'eid-out': 'training'})
        group.filter_sessions(session_types=('biased',), targetnms=False,
                              qc_blockers=set(), min_performance=False,
                              required_contrasts=False, photometry_qc=False)

        df = group.collect_errors()

        assert set(df['eid']) == {'eid-in'}

    def test_session_without_errors_or_file(self, tmp_path):
        from tests.test_util import _write_session_h5
        _write_session_h5(tmp_path, 'eid-clean', 'mouse_A')
        group = self._group(tmp_path, {'eid-clean': 'biased', 'eid-absent': 'biased'})

        assert len(group.collect_errors()) == 0

    def test_errors_from_product_groups_keep_their_product(self, tmp_path):
        from iblnm.data import PhotometrySession
        series = _collector_catalog({'eid-1': 'biased'}).iloc[0]
        ps = PhotometrySession(series, one=MagicMock(), load_data=False)
        try:
            raise ValueError("bad value")
        except ValueError as e:
            ps.log_error(e, product='photometry/raw')
        ps.save_h5(tmp_path / 'eid-1.h5', groups=['metadata', 'errors'])
        group = self._group(tmp_path, {'eid-1': 'biased'})

        df = group.collect_errors()

        assert len(df) == 1
        assert df.iloc[0]['product'] == 'photometry/raw'
        assert df.iloc[0]['error_type'] == 'ValueError'


class TestGroupFromH5Dir:
    """PhotometrySessionGroup.from_h5_dir rebuilds a catalog from the store."""

    def test_catalog_from_h5_metadata_groups(self, tmp_path):
        from iblnm.data import PhotometrySessionGroup
        from tests.test_util import _write_session_h5
        _write_session_h5(tmp_path, 'eid-1', 'mouse_A', 'biased')
        _write_session_h5(tmp_path, 'eid-2', 'mouse_B', 'training')
        _write_session_h5(tmp_path, 'eid-3', 'mouse_A', 'ephys')

        group = PhotometrySessionGroup.from_h5_dir(tmp_path, one=None)

        assert set(group._catalog['eid']) == {'eid-1', 'eid-2', 'eid-3'}
        assert set(group._catalog['subject']) == {'mouse_A', 'mouse_B'}
        assert group.h5_dir == tmp_path

    def test_every_schema_column_present(self, tmp_path):
        from iblnm.config import SESSION_SCHEMA
        from iblnm.data import PhotometrySessionGroup
        from tests.test_util import _write_session_h5
        _write_session_h5(tmp_path, 'eid-1', 'mouse_A')

        group = PhotometrySessionGroup.from_h5_dir(tmp_path, one=None)

        assert set(SESSION_SCHEMA) <= set(group._catalog.columns)

    def test_empty_directory(self, tmp_path):
        from iblnm.data import PhotometrySessionGroup
        assert len(PhotometrySessionGroup.from_h5_dir(tmp_path, one=None)) == 0

    def test_file_without_metadata_group_skipped(self, tmp_path):
        import h5py
        from iblnm.data import PhotometrySessionGroup
        from tests.test_util import _write_session_h5
        with h5py.File(tmp_path / 'old.h5', 'w') as f:
            f.attrs['eid'] = 'old-eid'
        _write_session_h5(tmp_path, 'eid-1', 'mouse_A')

        group = PhotometrySessionGroup.from_h5_dir(tmp_path, one=None)

        assert list(group._catalog['eid']) == ['eid-1']

    def test_logged_errors_scanned(self, tmp_path):
        """The reconstructed catalog carries the errors its files recorded."""
        from iblnm.data import PhotometrySessionGroup
        from iblnm.validation import MissingRawData
        from tests.test_util import _write_session_h5
        _write_session_h5(tmp_path, 'eid-1', 'mouse_A',
                          errors=[MissingRawData('x')])

        group = PhotometrySessionGroup.from_h5_dir(tmp_path, one=None)

        assert group._catalog['logged_errors'].iloc[0] == ['MissingRawData']

    def test_day_and_session_ranks_derived(self, tmp_path):
        """Both per-subject rankings come off the store, with no fixup step."""
        from iblnm.data import PhotometrySessionGroup
        from tests.test_util import _write_session_h5
        _write_session_h5(tmp_path, 'eid-1', 'mouse_A',
                          start_time='2024-01-01T10:00:00')
        _write_session_h5(tmp_path, 'eid-2', 'mouse_A',
                          start_time='2024-01-03T10:00:00')

        group = PhotometrySessionGroup.from_h5_dir(tmp_path, one=None,
                                                   scan_h5=False)

        assert list(group.sessions['day_n']) == [0, 2]
        assert list(group.sessions['session_n']) == [1, 2]

    def test_scan_skipped(self, tmp_path):
        """scan_h5=False leaves the columns complete_catalog would have filled."""
        from iblnm.data import PhotometrySessionGroup
        from iblnm.validation import MissingRawData
        from tests.test_util import _write_session_h5
        _write_session_h5(tmp_path, 'eid-1', 'mouse_A',
                          errors=[MissingRawData('x')])

        group = PhotometrySessionGroup.from_h5_dir(tmp_path, one=None,
                                                   scan_h5=False)

        assert list(group._catalog['logged_errors']) == [[]]


class TestGroupCollectSessionErrors:
    """collect_session_errors feeds filter_sessions, so it reads the catalog."""

    def _group(self, tmp_path, session_types):
        from iblnm.data import PhotometrySessionGroup
        return PhotometrySessionGroup.from_catalog(
            _collector_catalog(session_types), one=None, h5_dir=tmp_path,
            scan_h5=False)

    def test_error_types_per_eid(self, tmp_path):
        from iblnm.validation import MissingRawData, InvalidStrain
        from tests.test_util import _write_session_h5
        _write_session_h5(tmp_path, 'eid-1', 'mouse_A',
                          errors=[MissingRawData('x'), InvalidStrain('y')])
        _write_session_h5(tmp_path, 'eid-2', 'mouse_B')
        group = self._group(tmp_path, {'eid-1': 'biased', 'eid-2': 'biased'})

        result = group.collect_session_errors().set_index('eid')

        assert set(result.loc['eid-1', 'logged_errors']) == {
            'MissingRawData', 'InvalidStrain'}
        assert result.loc['eid-2', 'logged_errors'] == []

    def test_row_per_catalogued_eid_including_filtered_and_missing(self, tmp_path):
        """Every catalog row gets a row: the mask this feeds does not exist yet."""
        from iblnm.validation import MissingRawData
        from tests.test_util import _write_session_h5
        _write_session_h5(tmp_path, 'eid-1', 'mouse_A', 'training',
                          errors=[MissingRawData('x')])
        group = self._group(tmp_path, {'eid-1': 'training', 'eid-absent': 'biased'})
        group.filter_sessions(session_types=('biased',), targetnms=False,
                              qc_blockers=set(), min_performance=False,
                              required_contrasts=False)

        result = group.collect_session_errors()

        assert list(result['eid']) == ['eid-1', 'eid-absent']
        assert result.set_index('eid').loc['eid-absent', 'logged_errors'] == []

    def test_duplicate_errors_deduplicated(self, tmp_path):
        from iblnm.validation import MissingRawData
        from tests.test_util import _write_session_h5
        _write_session_h5(tmp_path, 'eid-1', 'mouse_A',
                          errors=[MissingRawData('x'), MissingRawData('x')])
        group = self._group(tmp_path, {'eid-1': 'biased'})

        result = group.collect_session_errors()

        assert result.iloc[0]['logged_errors'] == ['MissingRawData']

    def test_joins_the_column_filter_sessions_reads(self, tmp_path):
        from iblnm.validation import MissingRawData
        from tests.test_util import _write_session_h5
        _write_session_h5(tmp_path, 'eid-1', 'mouse_A',
                          errors=[MissingRawData('x')])
        _write_session_h5(tmp_path, 'eid-2', 'mouse_B')
        group = self._group(tmp_path, {'eid-1': 'biased', 'eid-2': 'biased'})

        group.collect_session_errors()
        group.filter_sessions(session_types=False, targetnms=False,
                              qc_blockers={'MissingRawData'},
                              min_performance=False, required_contrasts=False,
                              photometry_qc=False)

        assert set(group.sessions['eid']) == {'eid-2'}


def store_photometry_qc(h5_dir, eid, qc_by_region):
    """Write one session's `photometry/{region}/raw/qc` groups."""
    from iblnm.data import PhotometrySession
    ps = PhotometrySession(pd.Series({
        'eid': eid, 'subject': f'mouse_{eid}', 'number': 1,
        'start_time': '2024-01-01T10:00:00', 'session_type': 'biased',
    }), one=None, load_data=False)
    ps.filepath = h5_dir / f'{eid}.h5'
    ps.photometry_qc = qc_by_region
    ps.save_h5(groups=['photometry'])


def qc_group(h5_dir, regions_by_eid, scan_h5=False):
    """Group over a catalog of `eid -> [brain_region, ...]`, reading `h5_dir`."""
    from iblnm.data import PhotometrySessionGroup
    catalog = pd.DataFrame([
        {'eid': eid, 'subject': f'mouse_{eid}', 'session_type': 'biased',
         'start_time': '2024-01-01T10:00:00', 'number': 1,
         'brain_region': regions, 'hemisphere': ['l'] * len(regions),
         'target_NM': [f'{r}-DA' for r in regions], 'NM': 'DA'}
        for eid, regions in regions_by_eid.items()
    ])
    return PhotometrySessionGroup.from_catalog(
        catalog, one=None, h5_dir=h5_dir, scan_h5=scan_h5)


class TestGroupCollectQc:
    """collect_qc reports every catalogued recording's stored raw-QC metrics."""

    def test_one_row_per_recording_with_band_suffixed_metrics(self, tmp_path):
        store_photometry_qc(tmp_path, 'eid-1', {
            'VTA': {'n_unique_samples_GCaMP': 0.5,
                    'n_unique_samples_Isosbestic': 0.4},
            'SNc': {'n_unique_samples_GCaMP': 0.002,
                    'n_unique_samples_Isosbestic': 0.3}})
        group = qc_group(tmp_path, {'eid-1': ['VTA', 'SNc']})

        df = group.collect_qc().set_index('brain_region')

        assert set(df.index) == {'VTA', 'SNc'}
        assert set(df['eid']) == {'eid-1'}
        assert df.loc['VTA', 'n_unique_samples_GCaMP'] == 0.5
        assert df.loc['SNc', 'n_unique_samples_Isosbestic'] == 0.3

    def test_recording_without_stored_qc_is_nan(self, tmp_path):
        """No value to compare, so the threshold in ticket 18 fails it."""
        store_photometry_qc(tmp_path, 'eid-1',
                            {'VTA': {'n_unique_samples_GCaMP': 0.5}})
        group = qc_group(tmp_path, {'eid-1': ['VTA', 'SNc'], 'eid-2': ['DR']})

        df = group.collect_qc().set_index(['eid', 'brain_region'])

        assert np.isnan(df.loc[('eid-1', 'SNc'), 'n_unique_samples_GCaMP'])
        assert np.isnan(df.loc[('eid-2', 'DR'), 'n_unique_samples_GCaMP'])

    def test_reads_the_catalog_not_the_filtered_view(self, tmp_path):
        """It feeds filter_sessions, so it runs before the mask exists."""
        store_photometry_qc(tmp_path, 'eid-1',
                            {'VTA': {'n_unique_samples_GCaMP': 0.5}})
        store_photometry_qc(tmp_path, 'eid-2',
                            {'DR': {'n_unique_samples_GCaMP': 0.1}})
        group = qc_group(tmp_path, {'eid-1': ['VTA'], 'eid-2': ['DR']})
        group.filter_sessions(session_types=False, targetnms=['VTA-DA'],
                              qc_blockers=set(), min_performance=False,
                              required_contrasts=False)

        assert set(group.collect_qc()['eid']) == {'eid-1', 'eid-2'}

    def test_empty_catalog(self, tmp_path):
        group = qc_group(tmp_path, {})
        assert list(group.collect_qc().columns) == ['eid', 'brain_region']


THRESHOLDS = {'n_unique_samples_GCaMP': ('>=', 0.005),
              'n_unique_samples_Isosbestic': ('>=', 0.005)}


class TestFilterPhotometryQc:
    """filter_sessions(photometry_qc=...) drops the recordings that fail."""

    @staticmethod
    def _filter(group, photometry_qc=THRESHOLDS):
        group.filter_sessions(session_types=False, targetnms=False,
                              qc_blockers=set(), min_performance=False,
                              required_contrasts=False,
                              photometry_qc=photometry_qc)

    def test_failing_region_dropped_session_kept(self, tmp_path):
        """A session keeps the regions that pass and loses the ones that fail."""
        store_photometry_qc(tmp_path, 'eid-1', {
            'VTA': {'n_unique_samples_GCaMP': 0.5,
                    'n_unique_samples_Isosbestic': 0.4},
            'SNc': {'n_unique_samples_GCaMP': 0.002,
                    'n_unique_samples_Isosbestic': 0.3}})
        group = qc_group(tmp_path, {'eid-1': ['VTA', 'SNc']})

        self._filter(group)

        assert list(group.recordings['brain_region']) == ['VTA']
        assert list(group.sessions['eid']) == ['eid-1']

    def test_session_lists_name_only_passing_regions(self, tmp_path):
        """The session row `process` hands out cannot reach a failed fiber."""
        store_photometry_qc(tmp_path, 'eid-1', {
            'VTA': {'n_unique_samples_GCaMP': 0.5,
                    'n_unique_samples_Isosbestic': 0.4},
            'SNc': {'n_unique_samples_GCaMP': 0.002,
                    'n_unique_samples_Isosbestic': 0.3}})
        group = qc_group(tmp_path, {'eid-1': ['VTA', 'SNc']})

        self._filter(group)

        session = group.sessions.iloc[0]
        assert session['brain_region'] == ['VTA']
        assert session['hemisphere'] == ['l']
        assert session['target_NM'] == ['VTA-DA']

    def test_session_with_no_passing_region_is_dropped(self, tmp_path):
        """`sessions` is the sessions of `recordings`, so it loses the session
        whose only fiber failed along with the fiber."""
        store_photometry_qc(tmp_path, 'eid-1', {
            'VTA': {'n_unique_samples_GCaMP': 0.5,
                    'n_unique_samples_Isosbestic': 0.4}})
        store_photometry_qc(tmp_path, 'eid-2', {
            'DR': {'n_unique_samples_GCaMP': 0.002,
                   'n_unique_samples_Isosbestic': 0.3}})
        group = qc_group(tmp_path, {'eid-1': ['VTA'], 'eid-2': ['DR']})

        self._filter(group)

        assert list(group.sessions['eid']) == ['eid-1']

    @pytest.mark.parametrize('photometry_qc', [THRESHOLDS, False])
    @pytest.mark.parametrize('targetnms', [['VTA-DA', 'DR-DA'], False])
    @pytest.mark.parametrize('session_types', [('biased',), False])
    def test_sessions_are_the_sessions_of_recordings(
            self, tmp_path, photometry_qc, targetnms, session_types):
        """Whatever the filters, `sessions` regroups `recordings` exactly.

        The catalog holds a session with one fiber passing and one failing, a
        session whose only fiber fails, a session the catalog gave no region,
        and a session of another type.
        """
        passing = {'n_unique_samples_GCaMP': 0.5,
                   'n_unique_samples_Isosbestic': 0.4}
        failing = {'n_unique_samples_GCaMP': 0.002,
                   'n_unique_samples_Isosbestic': 0.3}
        store_photometry_qc(tmp_path, 'eid-1', {'VTA': passing, 'SNc': failing})
        store_photometry_qc(tmp_path, 'eid-2', {'DR': failing})
        store_photometry_qc(tmp_path, 'eid-4', {'DR': passing})
        group = qc_group(tmp_path, {'eid-1': ['VTA', 'SNc'], 'eid-2': ['DR'],
                                    'eid-3': [], 'eid-4': ['DR']})
        group._catalog.loc[group._catalog['eid'] == 'eid-4',
                           'session_type'] = 'training'

        group.filter_sessions(
            session_types=session_types, targetnms=targetnms,
            photometry_qc=photometry_qc, qc_blockers=set(),
            min_performance=False, required_contrasts=False)

        regions = (group.recordings.dropna(subset=['brain_region'])
                   .groupby('eid')['brain_region'].agg(list).to_dict())
        sessions = group.sessions.set_index('eid')['brain_region'].to_dict()
        assert set(sessions) == set(group.recordings['eid'])
        assert sessions == {eid: regions.get(eid, []) for eid in sessions}

    def test_every_removal_is_counted_in_recordings(self, tmp_path, capsys):
        """One table is filtered, so one unit is counted: a two-fiber session
        of the wrong type is two recordings removed."""
        group = qc_group(tmp_path, {'eid-1': ['VTA', 'SNc'], 'eid-2': ['DR']})
        group._catalog.loc[group._catalog['eid'] == 'eid-1',
                           'session_type'] = 'training'

        group.filter_sessions(
            session_types=('biased',), targetnms=False, photometry_qc=False,
            qc_blockers=set(), min_performance=False, required_contrasts=False)

        printed = capsys.readouterr().out
        assert 'filter_sessions: 3 -> 1 recordings' in printed
        assert '-   2 session_type' in printed

    def test_one_failing_band_fails_the_recording(self, tmp_path):
        store_photometry_qc(tmp_path, 'eid-1', {
            'VTA': {'n_unique_samples_GCaMP': 0.5,
                    'n_unique_samples_Isosbestic': 0.001}})
        group = qc_group(tmp_path, {'eid-1': ['VTA']})

        self._filter(group)

        assert len(group.recordings) == 0

    def test_recording_without_stored_qc_is_dropped(self, tmp_path):
        """No value to compare against, so the threshold fails it."""
        store_photometry_qc(tmp_path, 'eid-1', {
            'VTA': {'n_unique_samples_GCaMP': 0.5,
                    'n_unique_samples_Isosbestic': 0.4}})
        group = qc_group(tmp_path, {'eid-1': ['VTA', 'SNc'], 'eid-2': ['DR']})

        self._filter(group)

        assert list(zip(group.recordings['eid'],
                        group.recordings['brain_region'])) == [('eid-1', 'VTA')]

    def test_skipped_when_False(self, tmp_path):
        store_photometry_qc(tmp_path, 'eid-1', {
            'VTA': {'n_unique_samples_GCaMP': 0.5,
                    'n_unique_samples_Isosbestic': 0.4},
            'SNc': {'n_unique_samples_GCaMP': 0.002,
                    'n_unique_samples_Isosbestic': 0.3}})
        group = qc_group(tmp_path, {'eid-1': ['VTA', 'SNc']})

        self._filter(group, photometry_qc=False)

        assert list(group.recordings['brain_region']) == ['VTA', 'SNc']

    def test_printout_counts_dropped_recordings(self, tmp_path, capsys):
        store_photometry_qc(tmp_path, 'eid-1', {
            'VTA': {'n_unique_samples_GCaMP': 0.5,
                    'n_unique_samples_Isosbestic': 0.4},
            'SNc': {'n_unique_samples_GCaMP': 0.002,
                    'n_unique_samples_Isosbestic': 0.3}})
        group = qc_group(tmp_path, {'eid-1': ['VTA', 'SNc']})

        self._filter(group)

        printed = capsys.readouterr().out
        assert '-   1 photometry_qc' in printed


# Level written into every (label, event, window) cell the pose rollup must not
# read; picked far from any test level so a mis-selection cannot pass.
DECOY_LEVEL = -999.0


def store_pose_qc(h5_dir, eid, peak_values, peak_lags=(0.0, 0.0, 0.0), drift=0.0):
    """Write one session's `video/pose/qc`, its three curves peaking at
    `peak_values` (early, mid, late)."""
    from iblnm.data import _save_pose_xcorr
    functions = np.zeros((3, 5))
    functions[:, 2] = peak_values
    with h5py.File(h5_dir / f'{eid}.h5', 'a') as h5:
        _save_pose_xcorr(h5.create_group('video/pose/qc'), {
            'functions': functions, 'lags': np.linspace(-1, 1, 5),
            'peak_lags': np.asarray(peak_lags), 'drift': drift})


class TestFilterPoseQc:
    """filter_sessions(pose_qc=...) drops the sessions failing a threshold."""

    PEAKS = {f'peak_val_{third}': ('>=', 0.3)
             for third in ('early', 'mid', 'late')}

    @staticmethod
    def _filter(group, pose_qc):
        group.filter_sessions(session_types=False, targetnms=False,
                              qc_blockers=set(), min_performance=False,
                              required_contrasts=False, photometry_qc=False,
                              pose_qc=pose_qc)

    def test_session_failing_any_threshold_is_dropped(self, tmp_path):
        """Each threshold is one stored scalar of the paw-wheel check, and a
        session with no stored check has nothing to compare and fails."""
        store_pose_qc(tmp_path, 'eid-1', peak_values=[0.6, 0.7, 0.65])
        store_pose_qc(tmp_path, 'eid-2', peak_values=[0.6, 0.05, 0.6])
        group = qc_group(tmp_path, {'eid-1': ['VTA', 'SNc'], 'eid-2': ['DR'],
                                    'eid-3': ['DR']}, scan_h5=True)

        self._filter(group, self.PEAKS)

        assert list(group.sessions['eid']) == ['eid-1']
        assert list(group.recordings['brain_region']) == ['VTA', 'SNc']

    def test_thresholds_read_columns_of_the_recordings_table(self, tmp_path):
        """The check is on every recording row of its session, summarised
        across the thirds: weakest peak, largest lag of either sign."""
        store_pose_qc(tmp_path, 'eid-1', peak_values=[0.6, 0.7, 0.65],
                      peak_lags=(0.01, -0.02, 0.0), drift=-0.03)
        store_pose_qc(tmp_path, 'eid-2', peak_values=[0.6, 0.7, 0.65],
                      peak_lags=(0.0, -0.9, 0.0))
        group = qc_group(tmp_path, {'eid-1': ['VTA', 'SNc'], 'eid-2': ['DR']},
                         scan_h5=True)

        self._filter(group, {'min_peak_val': ('>=', 0.5),
                             'abs_lag': ('<=', 0.055)})

        recordings = group.recordings
        assert list(recordings['eid']) == ['eid-1', 'eid-1']
        assert list(recordings['min_peak_val']) == [0.6, 0.6]
        assert list(recordings['abs_lag']) == [0.02, 0.02]
        assert list(recordings['abs_drift']) == [0.03, 0.03]



def _write_pose_session(h5_dir, eid, steps, drift, peak_lags, qc_lp,
                        series, baselines=None, trials=None, functions=None,
                        length_discrepancy=np.nan, framerate_from_tpts=np.nan):
    """Write an H5 with metadata + video groups carrying known responses.

    ``steps`` maps movement label -> the post-event level of its own event cell
    (``LABEL2EVENT``); NaN yields an all-NaN cell (expected to collect to a NaN
    scalar). ``baselines`` maps label -> the pre-event level of its stimOn cell
    (default 0). Every other (label, event, window) combination is filled with
    ``DECOY_LEVEL``, so a collected scalar of ``step - baseline`` can only come
    from selecting the right two cells and windows. Pass ``steps=None`` to write
    a video group with `video/times/qc` but no responses (LP-absent case).
    ``trials``, when given, maps ``stimOnTrigger_times`` / ``feedback_times`` to 1D
    arrays written as flat datasets under a ``trials`` group. ``functions``,
    when given, is the (3, n_lags) xcorr array; defaults to zeros.

    The eight Alyx QC labels are not written: they are fetched live and handed
    to ``collect_pose`` as its ``video_qc`` argument.
    """
    from iblnm.config import LABEL2EVENT, MOVEMENT_EVENTS
    from iblnm.data import PhotometrySession
    baselines = baselines or {}
    series = series.copy()
    series['eid'] = eid
    ps = PhotometrySession(series, one=MagicMock(), load_data=False)
    ps.video_manual_qc = {'qc_lp': qc_lp}
    ps.video_times_qc = {'length_discrepancy': length_discrepancy,
                         'framerate_from_tpts': framerate_from_tpts}

    if steps is not None:
        time = np.linspace(-0.5, 0.5, 101)
        n_trial = 3

        def _step_cells(label):
            """(n_event, n_trial, n_time) grid; only the cells the collector is
            meant to read carry the label's levels, the rest carry DECOY_LEVEL."""
            cells = [
                np.where(
                    time < 0,
                    baselines.get(label, 0.0) if event == 'stimOnTrigger_times'
                    else DECOY_LEVEL,
                    steps[label] if event == LABEL2EVENT[label] else DECOY_LEVEL,
                )
                for event in MOVEMENT_EVENTS
            ]
            return np.broadcast_to(np.stack(cells)[:, None, :],
                                   (len(MOVEMENT_EVENTS), n_trial, time.size))

        ps.movement_responses = {
            label: xr.DataArray(
                _step_cells(label), dims=['event', 'trial', 'time'],
                coords={'event': list(MOVEMENT_EVENTS),
                        'trial': np.arange(n_trial), 'time': time},
            )
            for label in steps
        }
        ps.pose_xcorr = {
            'functions': np.zeros((3, 11)) if functions is None else np.asarray(functions),
            'lags': np.linspace(-5, 5, 11),
            'peak_lags': np.asarray(peak_lags),
            'drift': drift,
        }
    ps.save_h5(h5_dir / f'{eid}.h5', groups=['metadata', 'video'])

    if trials is not None:
        import h5py
        with h5py.File(h5_dir / f'{eid}.h5', 'a') as f:
            grp = f.create_group('trials/table')
            for key, values in trials.items():
                grp.create_dataset(key, data=np.asarray(values))


def _write_errors(h5_dir, eid, error_types):
    """Append an ``errors`` group listing ``error_types`` to ``{eid}.h5``.

    Creates the H5 if absent, so the bare-row case (errors but no ``video``
    group) can be exercised.
    """
    import h5py
    with h5py.File(h5_dir / f'{eid}.h5', 'a') as f:
        if 'errors' in f:
            del f['errors']
        grp = f.create_group('errors')
        n = len(error_types)
        grp.create_dataset('eid', data=[eid] * n, dtype=h5py.string_dtype())
        grp.create_dataset('error_type', data=list(error_types),
                           dtype=h5py.string_dtype())
        grp.create_dataset('error_message', data=[''] * n, dtype=h5py.string_dtype())
        grp.create_dataset('traceback', data=[''] * n, dtype=h5py.string_dtype())


class TestGroupCollectPose:
    """collect_pose rolls the filtered sessions' video groups into one table."""

    def _group(self, h5_dir, session_types):
        from iblnm.data import PhotometrySessionGroup
        return PhotometrySessionGroup.from_catalog(
            _collector_catalog(session_types), one=None, h5_dir=h5_dir,
            scan_h5=False)

    def test_rollup_two_sessions(self, tmp_path, mock_session_series):
        steps_a = {'paw': 1.0, 'nose': 2.0, 'tongue_speed': 3.0,
                   'tongue_likelihood': 0.5}
        baselines_a = {'paw': 0.4, 'nose': 0.5, 'tongue_speed': 1.0,
                       'tongue_likelihood': 0.2}
        steps_b = {'paw': -1.0, 'nose': 0.0, 'tongue_speed': np.nan,
                   'tongue_likelihood': 0.8}
        _write_pose_session(tmp_path, 'eid-a', steps_a, drift=0.3,
                            peak_lags=[0.1, 0.2, 0.4], qc_lp='FAIL',
                            series=mock_session_series, baselines=baselines_a)
        _write_pose_session(tmp_path, 'eid-b', steps_b, drift=np.nan,
                            peak_lags=[0.0, np.nan, 0.5], qc_lp='PASS',
                            series=mock_session_series)
        group = self._group(tmp_path, {'eid-a': 'biased', 'eid-b': 'biased'})

        df = group.collect_pose()

        assert set(df['eid']) == {'eid-a', 'eid-b'}
        row_a = df.set_index('eid').loc['eid-a']
        # scalar is the response level minus the stimOn-locked baseline level
        for bodypart, step in steps_a.items():
            np.testing.assert_allclose(
                row_a[bodypart], step - baselines_a[bodypart])
        assert row_a['drift'] == 0.3
        assert row_a['qc_lp'] == 'FAIL'
        np.testing.assert_allclose(
            [row_a['peak_lag_early'], row_a['peak_lag_mid'],
             row_a['peak_lag_late']], [0.1, 0.2, 0.4])

    def test_filtered_out_session_excluded(self, tmp_path, mock_session_series):
        """The behavior change: the directory walk ignored the group's filters."""
        steps = {'paw': 1.0, 'nose': 2.0, 'tongue_speed': 3.0,
                 'tongue_likelihood': 0.5}
        for eid in ('eid-in', 'eid-out'):
            _write_pose_session(tmp_path, eid, steps, drift=0.1,
                                peak_lags=[0.0, 0.0, 0.0], qc_lp='PASS',
                                series=mock_session_series)
        group = self._group(tmp_path, {'eid-in': 'biased', 'eid-out': 'training'})
        group.filter_sessions(session_types=('biased',), targetnms=False,
                              qc_blockers=set(), min_performance=False,
                              required_contrasts=False, photometry_qc=False)

        assert list(group.collect_pose()['eid']) == ['eid-in']

    def test_peak_values_from_xcorr_functions(self, tmp_path, mock_session_series):
        steps = {'paw': 1.0, 'nose': 2.0, 'tongue_speed': 3.0,
                 'tongue_likelihood': 0.5}
        # peak of each third's function = its max: 0.2, 0.7, 0.4
        functions = np.array([
            [0.1, 0.2, -0.3], [0.7, 0.1, 0.0], [0.4, -0.5, 0.2]])
        _write_pose_session(tmp_path, 'eid-pk', steps, drift=0.1,
                            peak_lags=[0.0, 0.0, 0.0], qc_lp='PASS',
                            series=mock_session_series, functions=functions)
        group = self._group(tmp_path, {'eid-pk': 'biased'})

        df = group.collect_pose().set_index('eid')

        np.testing.assert_allclose(
            [df.loc['eid-pk', 'peak_val_early'], df.loc['eid-pk', 'peak_val_mid'],
             df.loc['eid-pk', 'peak_val_late']], [0.2, 0.7, 0.4])

    def test_mean_rt_from_trials_group(self, tmp_path, mock_session_series):
        steps = {'paw': 1.0, 'nose': 2.0, 'tongue_speed': 3.0,
                 'tongue_likelihood': 0.5}
        trials = {'stimOnTrigger_times': [0.0, 0.0, 0.0],
                  'feedback_times': [0.5, 1.0, np.nan]}
        _write_pose_session(tmp_path, 'eid-rt', steps, drift=0.1,
                            peak_lags=[0.0, 0.0, 0.0], qc_lp='PASS',
                            series=mock_session_series, trials=trials)
        group = self._group(tmp_path, {'eid-rt': 'biased'})

        df = group.collect_pose().set_index('eid')

        np.testing.assert_allclose(df.loc['eid-rt', 'mean_rt'], 0.75)

    def test_mean_rt_nan_without_trials_group(self, tmp_path, mock_session_series):
        steps = {'paw': 1.0, 'nose': 2.0, 'tongue_speed': 3.0,
                 'tongue_likelihood': 0.5}
        _write_pose_session(tmp_path, 'eid-nort', steps, drift=0.1,
                            peak_lags=[0.0, 0.0, 0.0], qc_lp='PASS',
                            series=mock_session_series)
        group = self._group(tmp_path, {'eid-nort': 'biased'})

        df = group.collect_pose().set_index('eid')

        assert np.isnan(df.loc['eid-nort', 'mean_rt'])
        assert np.isfinite(df.loc['eid-nort', 'paw'])

    def test_session_type_from_the_catalog(self, tmp_path, mock_session_series):
        """The catalog is the source of truth, not the stored metadata group."""
        steps = {'paw': 1.0, 'nose': 2.0, 'tongue_speed': 3.0,
                 'tongue_likelihood': 0.5}
        for eid in ('eid-bi', 'eid-tr'):
            _write_pose_session(tmp_path, eid, steps, drift=0.1,
                                peak_lags=[0.0, 0.0, 0.0], qc_lp='PASS',
                                series=mock_session_series)
        group = self._group(tmp_path, {'eid-bi': 'biased', 'eid-tr': 'training'})

        df = group.collect_pose().set_index('eid')

        assert df.loc['eid-bi', 'session_type'] == 'biased'
        assert df.loc['eid-tr', 'session_type'] == 'training'

    def test_collects_qc_timing(self, tmp_path, mock_session_series):
        import h5py
        steps = {'paw': 1.0, 'nose': 2.0, 'tongue_speed': 3.0,
                 'tongue_likelihood': 0.5}
        _write_pose_session(tmp_path, 'eid-t', steps, drift=0.1,
                            peak_lags=[0.0, 0.0, 0.0], qc_lp='PASS',
                            series=mock_session_series)
        with h5py.File(tmp_path / 'eid-t.h5', 'a') as f:
            f['video/manual_qc'].attrs['qc_timing'] = 'WARNING'
        group = self._group(tmp_path, {'eid-t': 'biased'})

        df = group.collect_pose().set_index('eid')

        assert df.loc['eid-t', 'qc_timing'] == 'WARNING'

    def test_performance_joined_from_the_stored_product(self, tmp_path,
                                                        mock_session_series):
        from iblnm.data import PhotometrySession
        steps = {'paw': 1.0, 'nose': 2.0, 'tongue_speed': 3.0,
                 'tongue_likelihood': 0.5}
        for eid in ('eid-a', 'eid-b'):
            _write_pose_session(tmp_path, eid, steps, drift=0.1,
                                peak_lags=[0.0, 0.0, 0.0], qc_lp='PASS',
                                series=mock_session_series)
        scored = PhotometrySession(pd.Series({
            'eid': 'eid-a', 'subject': 'mouse_A', 'number': 1,
            'start_time': '2024-01-01T10:00:00', 'session_type': 'biased',
        }), one=None, load_data=False)
        scored.filepath = tmp_path / 'eid-a.h5'
        scored.trials = _percent_contrast_trials([0.0, 100.0],
                                                 fraction_correct=0.8)
        scored.load_performance()
        group = self._group(tmp_path, {'eid-a': 'biased', 'eid-b': 'biased'})

        df = group.collect_pose().set_index('eid')

        assert df.loc['eid-a', 'fraction_correct'] == pytest.approx(0.8)
        assert pd.isna(df.loc['eid-b', 'fraction_correct'])

    def test_all_nan_trace_yields_nan_scalar(self, tmp_path, mock_session_series):
        steps = {'paw': 1.0, 'nose': 2.0, 'tongue_speed': np.nan,
                 'tongue_likelihood': 0.5}
        _write_pose_session(tmp_path, 'eid-c', steps, drift=0.1,
                            peak_lags=[0.0, 0.0, 0.0], qc_lp='NOT_SET',
                            series=mock_session_series)
        group = self._group(tmp_path, {'eid-c': 'biased'})

        df = group.collect_pose().set_index('eid')

        assert np.isnan(df.loc['eid-c', 'tongue_speed'])
        assert np.isfinite(df.loc['eid-c', 'paw'])

    def test_video_qc_score_from_fetched_quality_cols(self, tmp_path,
                                                      mock_session_series):
        """Traces + motion energy + clean QC: lp_exists, finite ME, scored QC."""
        from iblnm.config import QCVAL2NUM, VIDEO_QC_COLS, VIDEO_QC_QUALITY_COLS
        steps = {'paw': 1.0, 'nose': 2.0, 'tongue_speed': 3.0,
                 'tongue_likelihood': 0.5, 'motion_energy': 4.0}
        clean_qc = {col: 'PASS' for col in VIDEO_QC_COLS}
        _write_pose_session(tmp_path, 'eid-q', steps, drift=0.1,
                            peak_lags=[0.0, 0.0, 0.0], qc_lp='PASS',
                            series=mock_session_series)
        group = self._group(tmp_path, {'eid-q': 'biased'})

        df = group.collect_pose(video_qc={'eid-q': clean_qc}).set_index('eid')

        assert df.loc['eid-q', 'lp_exists']
        assert np.isfinite(df.loc['eid-q', 'motion_energy'])
        expected = np.nanmean([QCVAL2NUM['PASS']] * len(VIDEO_QC_QUALITY_COLS))
        np.testing.assert_allclose(df.loc['eid-q', 'video_qc_score'], expected)

    def test_not_set_excluded_from_quality_score(self, tmp_path,
                                                 mock_session_series):
        """NOT_SET means the check never ran, so it must not weigh on the score."""
        from iblnm.config import QCVAL2NUM, VIDEO_QC_COLS
        qc = {col: 'PASS' for col in VIDEO_QC_COLS}
        qc['qc_videoLeft_wheel_alignment'] = 'NOT_SET'
        _write_pose_session(tmp_path, 'eid-ns', steps=None, drift=np.nan,
                            peak_lags=None, qc_lp='NOT_SET',
                            series=mock_session_series)
        group = self._group(tmp_path, {'eid-ns': 'biased'})

        df = group.collect_pose(video_qc={'eid-ns': qc}).set_index('eid')

        np.testing.assert_allclose(df.loc['eid-ns', 'video_qc_score'],
                                   QCVAL2NUM['PASS'])

    def test_all_not_set_quality_scores_nan(self, tmp_path, mock_session_series):
        from iblnm.config import VIDEO_QC_COLS, VIDEO_QC_QUALITY_COLS
        qc = {col: 'NOT_SET' if col in VIDEO_QC_QUALITY_COLS else 'PASS'
              for col in VIDEO_QC_COLS}
        _write_pose_session(tmp_path, 'eid-allns', steps=None, drift=np.nan,
                            peak_lags=None, qc_lp='NOT_SET',
                            series=mock_session_series)
        group = self._group(tmp_path, {'eid-allns': 'biased'})

        df = group.collect_pose(video_qc={'eid-allns': qc}).set_index('eid')

        assert np.isnan(df.loc['eid-allns', 'video_qc_score'])

    def test_lp_absent_row_present_with_nan_traces(self, tmp_path,
                                                   mock_session_series):
        """Video group with measures + QC but no traces: row present, scored."""
        from iblnm.config import QCVAL2NUM, VIDEO_QC_COLS, VIDEO_QC_QUALITY_COLS
        qc = {col: 'PASS' for col in VIDEO_QC_COLS}
        _write_pose_session(tmp_path, 'eid-nolp', steps=None, drift=np.nan,
                            peak_lags=None, qc_lp='NOT_SET',
                            series=mock_session_series,
                            length_discrepancy=12.0, framerate_from_tpts=30.0)
        group = self._group(tmp_path, {'eid-nolp': 'biased'})

        df = group.collect_pose(video_qc={'eid-nolp': qc}).set_index('eid')

        assert not df.loc['eid-nolp', 'lp_exists']
        assert np.isnan(df.loc['eid-nolp', 'paw'])
        assert df.loc['eid-nolp', 'length_discrepancy'] == 12.0
        expected = np.nanmean([QCVAL2NUM['PASS']] * len(VIDEO_QC_QUALITY_COLS))
        np.testing.assert_allclose(df.loc['eid-nolp', 'video_qc_score'], expected)

    def test_disqualifying_error_forces_score_minus_one(self, tmp_path,
                                                        mock_session_series):
        from iblnm.config import VIDEO_QC_COLS
        steps = {'paw': 1.0, 'nose': 2.0, 'tongue_speed': 3.0,
                 'tongue_likelihood': 0.5}
        clean_qc = {col: 'PASS' for col in VIDEO_QC_COLS}
        _write_pose_session(tmp_path, 'eid-err', steps, drift=0.1,
                            peak_lags=[0.0, 0.0, 0.0], qc_lp='PASS',
                            series=mock_session_series)
        _write_errors(tmp_path, 'eid-err', ['VideoLengthError'])
        group = self._group(tmp_path, {'eid-err': 'biased'})

        df = group.collect_pose(video_qc={'eid-err': clean_qc}).set_index('eid')

        assert df.loc['eid-err', 'video_qc_score'] == -1

    def test_failing_problem_label_forces_score_minus_one(self, tmp_path,
                                                          mock_session_series):
        """The three problem flags disqualify from the live labels, not from H5."""
        from iblnm.config import VIDEO_QC_COLS
        steps = {'paw': 1.0, 'nose': 2.0, 'tongue_speed': 3.0,
                 'tongue_likelihood': 0.5}
        qc = {col: 'PASS' for col in VIDEO_QC_COLS}
        qc['qc_videoLeft_pin_state'] = 'FAIL'
        _write_pose_session(tmp_path, 'eid-pin', steps, drift=0.1,
                            peak_lags=[0.0, 0.0, 0.0], qc_lp='PASS',
                            series=mock_session_series)
        group = self._group(tmp_path, {'eid-pin': 'biased'})

        df = group.collect_pose(video_qc={'eid-pin': qc}).set_index('eid')

        assert df.loc['eid-pin', 'video_qc_score'] == -1

    def test_not_set_problem_label_forces_score_minus_one(self, tmp_path,
                                                          mock_session_series):
        """NOT_SET is not PASS: an unrun problem check disqualifies the session."""
        from iblnm.config import VIDEO_QC_COLS
        qc = {col: 'PASS' for col in VIDEO_QC_COLS}
        qc['qc_videoLeft_timestamps'] = 'NOT_SET'
        _write_pose_session(tmp_path, 'eid-tsns', steps=None, drift=np.nan,
                            peak_lags=None, qc_lp='NOT_SET',
                            series=mock_session_series)
        group = self._group(tmp_path, {'eid-tsns': 'biased'})

        df = group.collect_pose(video_qc={'eid-tsns': qc}).set_index('eid')

        assert df.loc['eid-tsns', 'video_qc_score'] == -1

    def test_missing_timestamps_no_video_group_emits_bare_row(
            self, tmp_path, mock_session_series):
        _write_errors(tmp_path, 'eid-bare', ['MissingVideoTimestamps'])
        group = self._group(tmp_path, {'eid-bare': 'habituation'})

        df = group.collect_pose().set_index('eid')

        assert 'eid-bare' in df.index
        assert df.loc['eid-bare', 'session_type'] == 'habituation'
        assert df.loc['eid-bare', 'video_qc_score'] == -1
        assert np.isnan(df.loc['eid-bare', 'paw'])
        assert not df.loc['eid-bare', 'lp_exists']

    def test_session_without_video_or_blocking_error_is_absent(
            self, tmp_path, mock_session_series):
        """Nothing to report: no group, and the clock is not what failed."""
        _write_errors(tmp_path, 'eid-quiet', ['MissingLP'])
        steps = {'paw': 1.0, 'nose': 2.0, 'tongue_speed': 3.0,
                 'tongue_likelihood': 0.5}
        _write_pose_session(tmp_path, 'eid-ok', steps, drift=0.1,
                            peak_lags=[0.0, 0.0, 0.0], qc_lp='PASS',
                            series=mock_session_series)
        group = self._group(tmp_path, {'eid-quiet': 'biased', 'eid-ok': 'biased'})

        assert list(group.collect_pose()['eid']) == ['eid-ok']


def _percent_contrast_trials(contrasts, fraction_correct, n_per_contrast=20):
    """Trials presenting `contrasts` (percent) at a known fraction correct.

    Contrast levels are stored as percent, the units `REQUIRED_CONTRASTS` is
    written in. Sides alternate; the first `fraction_correct` of the trials
    choose the stimulus side and the rest choose against it.
    """
    contrast = np.repeat(np.asarray(contrasts, dtype=float), n_per_contrast)
    n = len(contrast)
    side = np.tile([-1.0, 1.0], n // 2)
    choice = np.where(np.arange(n) < fraction_correct * n, side, -side)
    return pd.DataFrame({
        'contrast': contrast,
        'signed_contrast': contrast * side,
        'contrastLeft': np.where(side < 0, contrast / 100, np.nan),
        'contrastRight': np.where(side > 0, contrast / 100, np.nan),
        'choice': choice,
        'feedbackType': np.where(choice == side, 1.0, -1.0),
        'probabilityLeft': np.full(n, 0.5),
    })


def _store_performance(h5_dir, eid, trials):
    """Write one session's `trials/performance` product into `h5_dir`."""
    from iblnm.data import PhotometrySession
    ps = PhotometrySession(pd.Series({
        'eid': eid, 'subject': f'mouse_{eid}', 'number': 1,
        'start_time': '2024-01-01T10:00:00', 'session_type': 'training',
    }), one=None, load_data=False)
    ps.filepath = h5_dir / f'{eid}.h5'
    ps.trials = trials
    return ps.load_performance()


def _performance_group(h5_dir, **kwargs):
    """Group over one passing and one failing session, products stored."""
    from iblnm.data import PhotometrySessionGroup
    _store_performance(h5_dir, 'eid-pass', _percent_contrast_trials(
        sorted(REQUIRED_CONTRASTS), fraction_correct=0.9))
    _store_performance(h5_dir, 'eid-fail', _percent_contrast_trials(
        [0.0, 100.0], fraction_correct=0.4))
    catalog = pd.DataFrame([
        {'eid': eid, 'subject': f'mouse_{eid}', 'session_type': 'training',
         'start_time': '2024-01-01T10:00:00', 'number': 1,
         'brain_region': ['VTA'], 'hemisphere': ['l'],
         'target_NM': ['VTA-DA'], 'NM': 'DA'}
        for eid in ('eid-pass', 'eid-fail')
    ])
    return PhotometrySessionGroup.from_catalog(
        catalog, one=None, h5_dir=h5_dir, **kwargs)


def _rescan(catalog, h5_dir):
    """Build a group over `catalog`, scanning `h5_dir` again from scratch."""
    from iblnm.data import PhotometrySessionGroup
    return PhotometrySessionGroup.from_catalog(
        catalog.drop(columns=['fraction_correct', 'contrasts']),
        one=None, h5_dir=h5_dir)


class TestGroupLoadPerformance:
    """PhotometrySessionGroup.load_performance reads the stored product."""

    def test_returns_every_metric_per_session(self, tmp_path):
        """The full per-session table, whatever the catalog carries."""
        group = _performance_group(tmp_path)
        performance = group.load_performance().set_index('eid')
        assert performance.loc['eid-pass', 'fraction_correct'] == pytest.approx(0.9)
        assert performance.loc['eid-fail', 'contrasts'] == [0.0, 100.0]


class TestCatalogScan:
    """from_catalog completes the catalog with everything its filters read."""

    def test_performance_columns_land_without_load_performance(self, tmp_path):
        """fraction_correct and contrasts come off the scan, per session."""
        group = _performance_group(tmp_path)
        catalog = group._catalog.set_index('eid')
        assert group.performance is None
        assert catalog.loc['eid-pass', 'fraction_correct'] == pytest.approx(0.9)
        assert catalog.loc['eid-pass', 'contrasts'] == sorted(REQUIRED_CONTRASTS)
        assert catalog.loc['eid-fail', 'contrasts'] == [0.0, 100.0]

    def test_filters_drop_the_hand_computed_sessions(self, tmp_path, capsys):
        """min_performance and required_contrasts both bite, and say so."""
        group = _performance_group(tmp_path)
        group.filter_sessions(session_types=False, targetnms=False,
                              qc_blockers=set(), photometry_qc=False)
        assert set(group.sessions['eid']) == {'eid-pass'}
        printed = capsys.readouterr().out
        assert '-   1 performance' in printed
        assert '-   1 contrasts' in printed

    def test_session_without_the_product_fails_both_filters(self, tmp_path):
        """No stored performance is not a free pass: NaN and [] fail, not skip."""
        group = _performance_group(tmp_path)
        catalog = pd.concat([group._catalog, group._catalog.iloc[[0]].assign(
            eid='eid-unbuilt')], ignore_index=True)
        rescanned = _rescan(catalog, tmp_path)

        row = rescanned._catalog.set_index('eid').loc['eid-unbuilt']
        assert np.isnan(row['fraction_correct'])
        assert row['contrasts'] == []
        rescanned.filter_sessions(session_types=False, targetnms=False,
                                  qc_blockers=set(), required_contrasts=False)
        assert 'eid-unbuilt' not in set(rescanned.sessions['eid'])
        rescanned.filter_sessions(session_types=False, targetnms=False,
                                  qc_blockers=set(), min_performance=False)
        assert 'eid-unbuilt' not in set(rescanned.sessions['eid'])

    def test_reads_each_session_file_once(self, tmp_path, monkeypatch):
        """Errors, performance and QC come off one open per catalogued file."""
        import iblnm.data as data_module
        group = _performance_group(tmp_path)
        catalog = pd.concat([group._catalog, group._catalog.iloc[[0]].assign(
            eid='eid-third')], ignore_index=True)
        _store_performance(tmp_path, 'eid-third', _percent_contrast_trials(
            [0.0, 100.0], fraction_correct=0.5))

        opens = []
        real_file = data_module.h5py.File
        monkeypatch.setattr(data_module.h5py, 'File', lambda path, *a, **kw: (
            opens.append(str(path)), real_file(path, *a, **kw))[1])
        _rescan(catalog, tmp_path)

        assert sorted(Path(p).stem for p in opens) == [
            'eid-fail', 'eid-pass', 'eid-third']


class TestDeduplicate:
    """Tests for PhotometrySessionGroup.deduplicate."""

    def test_keeps_one_per_subject_day(self):
        """Deduplicate keeps one session per (subject, day_n)."""
        from iblnm.data import PhotometrySessionGroup
        df = pd.DataFrame([
            {'eid': 'e1', 'subject': 'A', 'day_n': 0, 'session_type': 'biased',
             'brain_region': ['VTA'], 'hemisphere': ['l'], 'target_NM': ['VTA-DA'],
             'logged_errors': []},
            {'eid': 'e2', 'subject': 'A', 'day_n': 0, 'session_type': 'biased',
             'brain_region': ['VTA'], 'hemisphere': ['l'], 'target_NM': ['VTA-DA'],
             'logged_errors': ['MissingRawData']},
            {'eid': 'e3', 'subject': 'A', 'day_n': 1, 'session_type': 'biased',
             'brain_region': ['VTA'], 'hemisphere': ['l'], 'target_NM': ['VTA-DA'],
             'logged_errors': []},
        ])
        group = PhotometrySessionGroup(df, one=MagicMock())
        group.deduplicate()
        assert set(group.recordings['eid']) == {'e1', 'e3'}

    def test_keeps_multi_region_recordings(self):
        """Deduplicate preserves all recordings for the kept session."""
        from iblnm.data import PhotometrySessionGroup
        df = pd.DataFrame([
            {'eid': 'e1', 'subject': 'A', 'day_n': 0, 'session_type': 'biased',
             'brain_region': ['VTA', 'SNc'], 'hemisphere': ['l', 'r'],
             'target_NM': ['VTA-DA', 'SNc-DA'], 'logged_errors': []},
            {'eid': 'e2', 'subject': 'A', 'day_n': 0, 'session_type': 'biased',
             'brain_region': ['VTA'], 'hemisphere': ['l'], 'target_NM': ['VTA-DA'],
             'logged_errors': ['MissingRawData']},
        ])
        group = PhotometrySessionGroup(df, one=MagicMock())
        group.deduplicate()
        assert len(group.recordings) == 2
        assert set(group.recordings['brain_region']) == {'VTA', 'SNc'}

    def test_returns_self(self):
        """Deduplicate returns self for chaining."""
        from iblnm.data import PhotometrySessionGroup
        df = pd.DataFrame([
            {'eid': 'e1', 'subject': 'A', 'day_n': 0, 'session_type': 'biased',
             'brain_region': ['VTA'], 'hemisphere': ['l'], 'target_NM': ['VTA-DA'],
             'logged_errors': []},
        ])
        group = PhotometrySessionGroup(df, one=MagicMock())
        result = group.deduplicate()
        assert isinstance(result, pd.DataFrame)
        assert list(result.columns) == ['eid', 'error_type', 'error_message', 'traceback']


class TestGroupProcess:
    """Tests for PhotometrySessionGroup.process."""

    def _make_group_with_h5(self, tmp_path):
        """Create a group backed by H5 files with metadata."""
        from iblnm.data import PhotometrySession, PhotometrySessionGroup

        mock_one = MagicMock()
        for i, eid in enumerate(['eid-0', 'eid-1']):
            series = pd.Series({
                'eid': eid, 'subject': f'subj-{i}',
                'start_time': '2024-01-01T10:00:00', 'number': 1,
                'session_type': 'biased', 'task_protocol': 'biased_protocol',
                'brain_region': ['VTA'], 'hemisphere': ['l'],
                'target_NM': ['VTA-DA'],
            })
            ps = PhotometrySession(series, one=mock_one, load_data=False)
            ps.save_h5(tmp_path / f'{eid}.h5', groups=['metadata', 'errors'])

        recs = _make_recordings_df(n_eids=2, regions_per=1)
        group = PhotometrySessionGroup(recs, one=mock_one, h5_dir=tmp_path)
        return group

    def test_process_collects_results(self, tmp_path):
        """process returns results from each session."""
        group = self._make_group_with_h5(tmp_path)
        results = group.process(lambda ps: ps.eid)
        assert set(results) == {'eid-0', 'eid-1'}

    def test_first_build_session_points_at_the_groups_store(self, tmp_path):
        """A session with no H5 yet writes into the group's directory.

        Nothing is written to `tmp_path` beforehand, so both sessions are
        built from their catalog rows rather than read back.
        """
        from iblnm.data import PhotometrySessionGroup

        group = PhotometrySessionGroup(
            _make_recordings_df(n_eids=2, regions_per=1),
            one=MagicMock(), h5_dir=tmp_path)

        paths = group.process(lambda ps: ps.filepath)

        assert paths == [tmp_path / 'eid-0.h5', tmp_path / 'eid-1.h5']

    def test_catalog_metadata_reaches_the_processed_session(self, tmp_path):
        """The catalog row wins over the file, so `fix_catalog`'s repairs land.

        The stored session carries no region — the defect `fix_catalog` exists
        to repair — while the catalog row names one. The session handed to `fn`
        must be the repaired one, still addressing the group's store.
        """
        from iblnm.data import PhotometrySession, _session_for_processing

        h5_path = tmp_path / 'eid-0.h5'
        stored = pd.Series({
            'eid': 'eid-0', 'subject': 'subj-0',
            'start_time': '2024-01-01T10:00:00', 'number': 1,
            'session_type': 'biased', 'task_protocol': 'biased_protocol',
            'brain_region': [], 'hemisphere': [], 'target_NM': [],
        })
        PhotometrySession(stored, one=MagicMock(), load_data=False).save_h5(
            h5_path, groups=['metadata', 'errors'])
        row = stored.copy()
        row['brain_region'] = ['LC']

        ps = _session_for_processing(h5_path, row, MagicMock())

        assert ps.brain_region == ['LC']
        assert ps.filepath == h5_path

    def test_process_catches_fatal_errors(self, tmp_path):
        """Fatal errors are caught and logged; processing continues."""
        group = self._make_group_with_h5(tmp_path)
        call_count = 0

        def failing_fn(ps):
            nonlocal call_count
            call_count += 1
            if ps.eid == 'eid-0':
                raise ValueError("intentional failure")
            return ps.eid

        results = group.process(failing_fn)
        assert call_count == 2  # both sessions processed
        assert 'eid-1' in results  # successful result present
        assert any(r is None for r in results)  # failed result is None

    def test_a_failed_pass_leaves_the_store_unwritten(self, tmp_path):
        """`process` does not persist: only the function it runs writes.

        An analysis pass iterates the store to read it, so a session whose
        function raised carries its error in memory and the file is untouched.
        A build persists by naming `errors` in its own `save_h5`.
        """
        group = self._make_group_with_h5(tmp_path)

        def failing_fn(ps):
            raise ValueError("test failure")

        group.process(failing_fn)

        assert self._logged_error_types(tmp_path) == []

    def test_a_pass_that_saves_persists_what_it_logged(self, tmp_path):
        """The build path: the function names `errors` and its log lands."""
        from iblnm.validation import IncompleteEventTimes
        group = self._make_group_with_h5(tmp_path)

        def fn_that_saves(ps):
            try:
                raise IncompleteEventTimes(['firstMovement_times'])
            except IncompleteEventTimes as e:
                ps.log_error(e)
            ps.save_h5(groups=['errors'])
            return 'ok'

        results = group.process(fn_that_saves)

        assert all(r == 'ok' for r in results)
        assert set(self._logged_error_types(tmp_path)) == {'IncompleteEventTimes'}

    def _logged_error_types(self, tmp_path):
        """Every error type recorded across both sessions' `errors/` trees."""
        import h5py
        from iblnm.data import read_error_tree

        types = []
        for eid in ['eid-0', 'eid-1']:
            with h5py.File(tmp_path / f'{eid}.h5', 'r') as f:
                types += [entry['error_type'] for entry in read_error_tree(f)]
        return types

    def test_lock_collision_is_retried_at_the_end_of_the_pass(self, tmp_path):
        """A session that hit the file lock once succeeds on the retry pass."""
        group = self._make_group_with_h5(tmp_path)
        seen = set()

        def blocks_once(ps):
            if ps.eid not in seen:
                seen.add(ps.eid)
                raise BlockingIOError("file is locked")
            return ps.eid

        results = group.process(blocks_once)

        assert set(results) == {'eid-0', 'eid-1'}
        assert self._logged_error_types(tmp_path) == []

    def test_persistent_lock_collision_fails_without_being_recorded(self, tmp_path):
        """Retried once, not forever — and a lock is never written to errors/."""
        group = self._make_group_with_h5(tmp_path)
        calls = []

        def always_blocks(ps):
            calls.append(ps.eid)
            raise BlockingIOError("file is locked")

        results = group.process(always_blocks)

        assert results == [None, None]
        assert sorted(calls) == ['eid-0', 'eid-0', 'eid-1', 'eid-1']
        assert self._logged_error_types(tmp_path) == []


class TestPhotometrySessionGroup:

    def test_len_matches_recordings(self):
        from iblnm.data import PhotometrySessionGroup
        recs = _make_recordings_df(n_eids=2, regions_per=2)
        group = PhotometrySessionGroup(recs, one=MagicMock())
        assert len(group) == 4

    def test_constructs_without_one(self):
        """A group builds with no ONE connection and still counts recordings."""
        from iblnm.data import PhotometrySessionGroup
        recs = _make_recordings_df(n_eids=2, regions_per=2)
        group = PhotometrySessionGroup(recs)
        assert group.one is None
        assert len(group) == 4

    def test_iter_yields_series_and_session(self):
        from iblnm.data import PhotometrySessionGroup, PhotometrySession
        recs = _make_recordings_df(n_eids=1, regions_per=1)
        group = PhotometrySessionGroup(recs, one=MagicMock())
        for rec, ps in group:
            assert isinstance(rec, pd.Series)
            assert isinstance(ps, PhotometrySession)

    def test_getitem_returns_tuple(self):
        from iblnm.data import PhotometrySessionGroup, PhotometrySession
        recs = _make_recordings_df(n_eids=1, regions_per=2)
        group = PhotometrySessionGroup(recs, one=MagicMock())
        rec, ps = group[0]
        assert isinstance(rec, pd.Series)
        assert isinstance(ps, PhotometrySession)
        assert rec['eid'] == 'eid-0'

    def test_iter_deduplicates_sessions_by_eid(self):
        """Two recordings from the same eid should share one PhotometrySession."""
        from iblnm.data import PhotometrySessionGroup
        recs = _make_recordings_df(n_eids=1, regions_per=2)
        group = PhotometrySessionGroup(recs, one=MagicMock())
        sessions = [ps for _, ps in group]
        assert sessions[0] is sessions[1]

    def test_filter_returns_subset(self):
        from iblnm.data import PhotometrySessionGroup
        recs = _make_recordings_df(n_eids=2, regions_per=2)
        group = PhotometrySessionGroup(recs, one=MagicMock())
        mask = group.recordings['eid'] == 'eid-0'
        subset = group.filter(mask)
        assert len(subset) == 2
        assert all(r['eid'] == 'eid-0' for r, _ in subset)



# =============================================================================
# get_response_vector Tests
# =============================================================================

def _make_session_with_responses(mock_one, n_trials=100, post_event_value=1.0):
    """Create a PhotometrySession with synthetic responses and trials.

    Baseline (t<0) is 0; post-event (t>=0) is post_event_value.
    After baseline subtraction, post-event response = post_event_value.
    """
    import xarray as xr
    from iblnm.data import PhotometrySession

    series = pd.Series({
        'eid': 'test-eid', 'subject': 'mouse1',
        'start_time': '2024-01-01T10:00:00', 'number': 1,
        'task_protocol': 'biased', 'session_type': 'biased',
        'brain_region': ['VTA-r'], 'hemisphere': ['r'],
    })
    ps = PhotometrySession(series, one=mock_one, load_data=False)

    rng = np.random.default_rng(42)
    n_time = 61
    tpts = np.linspace(-1, 1, n_time)
    events = ['stimOnTrigger_times', 'firstMovement_times', 'feedback_times']

    # Baseline = 0, post-event = post_event_value
    data = np.zeros((3, n_trials, n_time))
    post_mask = tpts >= 0
    data[:, :, post_mask] = post_event_value

    ps.photometry_responses = {
        'VTA-r': xr.DataArray(
            data, dims=['event', 'trial', 'time'],
            coords={'event': events,
                    'trial': np.arange(n_trials), 'time': tpts},
        )
    }

    contrasts = np.array([0.0, 0.0625, 0.125, 0.25, 1.0])
    sides = rng.choice(['left', 'right'], n_trials)
    contrast_vals = rng.choice(contrasts, n_trials)
    signed = np.where(sides == 'left', -1, 1) * contrast_vals
    ps.trials = pd.DataFrame({
        'stimOnTrigger_times': np.linspace(10, 10 + n_trials, n_trials),
        'firstMovement_times': np.linspace(10.2, 10.2 + n_trials, n_trials),
        'response_times': np.linspace(11, 11 + n_trials, n_trials),
        'feedback_times': np.linspace(11, 11 + n_trials, n_trials) + 0.0005,
        'signed_contrast': signed,
        'contrast': contrast_vals,
        'stim_side': sides,
        'feedbackType': rng.choice([1, -1], n_trials),
        'choice': rng.choice([-1, 1], n_trials),
        'probabilityLeft': np.full(n_trials, 0.5),
    })
    return ps


class TestGetResponseVector:

    def test_returns_series(self):
        ps = _make_session_with_responses(MagicMock())
        vec = ps.get_response_vector(brain_region='VTA-r', hemisphere='r')
        assert isinstance(vec, pd.Series)

    def test_uses_default_events_only(self):
        """Default events exclude firstMovement."""
        ps = _make_session_with_responses(MagicMock())
        vec = ps.get_response_vector(brain_region='VTA-r', hemisphere='r')
        assert len(vec) > 0
        assert not any('firstMovement' in label for label in vec.index)

    def test_ipsi_contra_labels(self):
        """All contrasts (including zero) have ipsi and contra labels."""
        ps = _make_session_with_responses(MagicMock(), n_trials=200)
        vec = ps.get_response_vector(brain_region='VTA-r', hemisphere='r',
                                     min_trials=1)
        # Non-zero contrasts
        assert 'stimOnTrigger_c0.0625_contra_correct' in vec.index
        assert 'stimOnTrigger_c0.0625_ipsi_correct' in vec.index
        assert 'feedback_c1_contra_incorrect' in vec.index
        assert 'feedback_c1_ipsi_incorrect' in vec.index
        # Zero contrast retains ipsi/contra (side matters for action contingencies)
        assert 'stimOnTrigger_c0_contra_correct' in vec.index
        assert 'stimOnTrigger_c0_ipsi_correct' in vec.index

    def test_custom_events_includes_firstMovement(self):
        """Passing events explicitly can include firstMovement."""
        ps = _make_session_with_responses(MagicMock(), n_trials=200)
        vec = ps.get_response_vector(
            brain_region='VTA-r', hemisphere='r',
            events=['stimOnTrigger_times', 'firstMovement_times', 'feedback_times'],
            min_trials=1,
        )
        assert any('firstMovement' in label for label in vec.index)
        # More features than default (which excludes firstMovement)
        default_vec = ps.get_response_vector(brain_region='VTA-r', hemisphere='r',
                                              min_trials=1)
        assert len(vec) > len(default_vec)

    def test_constant_signal_all_ones(self):
        """Post-event response of 1.0 → all condition means should be 1.0 (ignoring NaN)."""
        ps = _make_session_with_responses(MagicMock(), n_trials=200, post_event_value=1.0)
        vec = ps.get_response_vector(brain_region='VTA-r', hemisphere='r',
                                     min_trials=1)
        finite = vec.dropna()
        assert len(finite) > 0
        np.testing.assert_allclose(finite.values, 1.0, atol=1e-10)

    def test_min_trials_produces_nan(self):
        """Condition with fewer than min_trials should be NaN."""
        # Only 10 trials total → many cells will have < 5 trials
        ps = _make_session_with_responses(MagicMock(), n_trials=10, post_event_value=2.0)
        vec = ps.get_response_vector(brain_region='VTA-r', hemisphere='r',
                                     min_trials=5)
        assert vec.isna().any(), "Some conditions should be NaN with only 10 trials"

    def test_minmax_normalize(self):
        """Min-max normalization should produce values in [0, 1]."""
        import xarray as xr
        from iblnm.data import PhotometrySession

        series = pd.Series({
            'eid': 'test-eid', 'subject': 'mouse1',
            'start_time': '2024-01-01T10:00:00', 'number': 1,
            'task_protocol': 'biased', 'session_type': 'biased',
            'brain_region': ['VTA-r'], 'hemisphere': ['r'],
        })
        ps = PhotometrySession(series, one=MagicMock(), load_data=False)

        n_trials, n_time = 200, 61
        tpts = np.linspace(-1, 1, n_time)
        events = ['stimOnTrigger_times', 'firstMovement_times', 'feedback_times']

        # Baseline (t<0) = 0, post-event varies by event
        rng = np.random.default_rng(0)
        data = np.zeros((3, n_trials, n_time))
        post_mask = tpts >= 0
        data[0, :, :][:, post_mask] = 1.0   # stimOn post-event = 1
        data[1, :, :][:, post_mask] = 2.0   # firstMov post-event = 2
        data[2, :, :][:, post_mask] = 3.0   # feedback post-event = 3

        ps.photometry_responses = {
            'VTA-r': xr.DataArray(
                data, dims=['event', 'trial', 'time'],
                coords={'event': events,
                        'trial': np.arange(n_trials), 'time': tpts},
            )
        }

        contrasts = np.array([0.0, 0.0625, 0.125, 0.25, 1.0])
        sides = rng.choice(['left', 'right'], n_trials)
        contrast_vals = rng.choice(contrasts, n_trials)
        signed = np.where(sides == 'left', -1, 1) * contrast_vals
        ps.trials = pd.DataFrame({
            'stimOnTrigger_times': np.linspace(10, 10 + n_trials, n_trials),
            'firstMovement_times': np.linspace(10.2, 10.2 + n_trials, n_trials),
            'feedback_times': np.linspace(11, 11 + n_trials, n_trials),
            'signed_contrast': signed,
            'contrast': contrast_vals,
            'stim_side': sides,
            'feedbackType': rng.choice([1, -1], n_trials),
            'choice': rng.choice([-1, 1], n_trials),
            'probabilityLeft': np.full(n_trials, 0.5),
        })

        vec = ps.get_response_vector(brain_region='VTA-r', hemisphere='r',
                                     normalize='minmax', min_trials=1)
        finite = vec.dropna()
        assert finite.min() >= -1e-10
        assert finite.max() <= 1.0 + 1e-10
        assert np.isclose(finite.min(), 0.0, atol=1e-10)
        assert np.isclose(finite.max(), 1.0, atol=1e-10)

    def test_invalid_normalize_raises(self):
        ps = _make_session_with_responses(MagicMock())
        with pytest.raises(ValueError, match='normalize'):
            ps.get_response_vector(brain_region='VTA-r', hemisphere='r',
                                   normalize='invalid')

    def test_condition_label_format(self):
        """Labels follow event_cContrast_side_feedback."""
        ps = _make_session_with_responses(MagicMock())
        vec = ps.get_response_vector(brain_region='VTA-r', hemisphere='r')
        assert 'stimOnTrigger_c0_contra_correct' in vec.index
        assert 'stimOnTrigger_c1_ipsi_incorrect' in vec.index
        assert 'feedback_c0.25_contra_correct' in vec.index


# =============================================================================
# PhotometrySessionGroup Analysis Method Tests
# =============================================================================

def _write_h5(path, n_trials=100, regions=('VTA-r',), seed=42,
              all_biased=False, all_nogo=False, fast_response=False):
    """Write a minimal H5 file with trials and responses.

    Parameters
    ----------
    all_biased : bool
        If True, set all probabilityLeft to 0.8 (biased block).
    all_nogo : bool
        If True, set all choice to 0 (no-go).
    fast_response : bool
        If True, set response_times = stimOnTrigger_times + 0.01 (response_time
        < 0.05).
    """
    import h5py

    rng = np.random.default_rng(seed)
    n_time = 61
    tpts = np.linspace(-1, 1, n_time)
    events = ['stimOnTrigger_times', 'firstMovement_times', 'feedback_times']
    contrasts = np.array([0.0, 0.0625, 0.125, 0.25, 1.0])

    # Pre-event = 0, post-event = 1.0
    post_mask = tpts >= 0

    stim_on = np.linspace(10, 10 + n_trials, n_trials)
    response = (stim_on + 0.01 if fast_response
                else np.linspace(11, 11 + n_trials, n_trials))

    with h5py.File(path, 'w') as f:
        grp = f.create_group('trials/table')
        grp.create_dataset('trial', data=np.arange(n_trials))
        grp.create_dataset('stimOnTrigger_times', data=stim_on)
        grp.create_dataset('firstMovement_times',
                           data=stim_on + 0.2)
        grp.create_dataset('response_times', data=response)
        # Feedback delivery lags the choice by the measured correct-trial
        # amount, 0.5 ms.
        grp.create_dataset('feedback_times', data=response + 0.0005)
        sides = rng.choice(['left', 'right'], n_trials)
        contrast_vals = rng.choice(contrasts, n_trials)
        signed = np.where(sides == 'left', -1, 1).astype(float) * contrast_vals
        grp.create_dataset('signed_contrast', data=signed)
        grp.create_dataset('contrast', data=contrast_vals)
        # Store stim_side as fixed-length bytes for HDF5 compatibility
        grp.create_dataset('stim_side', data=np.array(sides, dtype='S5'))
        grp.create_dataset('feedbackType', data=rng.choice([1, -1], n_trials))
        grp.create_dataset('choice', data=np.zeros(n_trials) if all_nogo
                           else rng.choice([-1, 1], n_trials))
        grp.create_dataset('probabilityLeft',
                           data=np.full(n_trials, 0.8) if all_biased
                           else np.full(n_trials, 0.5))

        phot_root = f.create_group('photometry')
        for region in regions:
            region_grp = phot_root.create_group(region)
            resp_grp = region_grp.create_group('responses')
            resp_grp.attrs['fs'] = 30.0
            resp_grp.attrs['response_window'] = (tpts[0], tpts[-1])
            resp_grp.create_dataset('times', data=tpts)
            resp_grp.create_dataset('trials', data=np.arange(n_trials))
            for event in events:
                data = np.zeros((n_trials, n_time))
                data[:, post_mask] = 1.0
                resp_grp.create_dataset(event, data=data)


class TestGetResponseFeatures:

    def test_returns_dataframe_with_correct_index(self, tmp_path):
        from iblnm.data import PhotometrySessionGroup
        recs = _make_recordings_df(n_eids=1, regions_per=1)
        _write_h5(tmp_path / 'eid-0.h5', n_trials=200)
        group = PhotometrySessionGroup(recs, one=MagicMock(), h5_dir=tmp_path)
        df = group.get_response_features(min_trials=1)
        assert isinstance(df, pd.DataFrame)
        assert df.index.names == ['eid', 'target_NM', 'fiber_idx']

    def test_stores_response_features(self, tmp_path):
        from iblnm.data import PhotometrySessionGroup
        recs = _make_recordings_df(n_eids=1, regions_per=1)
        _write_h5(tmp_path / 'eid-0.h5', n_trials=200)
        group = PhotometrySessionGroup(recs, one=MagicMock(), h5_dir=tmp_path)
        group.get_response_features(min_trials=1)
        assert group.response_features is not None
        assert isinstance(group.response_features, pd.DataFrame)

    def test_multiple_recordings(self, tmp_path):
        from iblnm.data import PhotometrySessionGroup
        recs = _make_recordings_df(n_eids=2, regions_per=1)
        _write_h5(tmp_path / 'eid-0.h5', n_trials=200, seed=0)
        _write_h5(tmp_path / 'eid-1.h5', n_trials=200, seed=1)
        group = PhotometrySessionGroup(recs, one=MagicMock(), h5_dir=tmp_path)
        df = group.get_response_features(min_trials=1)
        assert len(df) == 2

    def test_skips_missing_h5(self, tmp_path):
        from iblnm.data import PhotometrySessionGroup
        recs = _make_recordings_df(n_eids=2, regions_per=1)
        # Only create H5 for eid-0
        _write_h5(tmp_path / 'eid-0.h5', n_trials=200)
        group = PhotometrySessionGroup(recs, one=MagicMock(), h5_dir=tmp_path)
        df = group.get_response_features(min_trials=1)
        assert len(df) == 1

    def test_discards_raw_data_after_extraction(self, tmp_path):
        """Raw responses should not persist in memory after extraction."""
        from iblnm.data import PhotometrySessionGroup
        recs = _make_recordings_df(n_eids=1, regions_per=1)
        _write_h5(tmp_path / 'eid-0.h5', n_trials=200)
        group = PhotometrySessionGroup(recs, one=MagicMock(), h5_dir=tmp_path)
        group.get_response_features(min_trials=1)
        _, ps = group[0]
        assert not hasattr(ps, 'photometry_responses')

    def test_default_min_trials_is_one(self, tmp_path):
        """Default min_trials=1 allows sparse conditions through."""
        from iblnm.data import PhotometrySessionGroup
        recs = _make_recordings_df(n_eids=1, regions_per=1)
        # 200 trials: enough to fill most cells, session survives drop_sessions
        _write_h5(tmp_path / 'eid-0.h5', n_trials=200)
        group = PhotometrySessionGroup(recs, one=MagicMock(), h5_dir=tmp_path)
        df = group.get_response_features()
        # Session should survive default drop_sessions with 200 trials
        assert len(df) == 1
        assert df.notna().sum(axis=1).iloc[0] > 0

    def test_drop_sessions_removes_rows_with_nan(self, tmp_path):
        from iblnm.data import PhotometrySessionGroup
        recs = _make_recordings_df(n_eids=2, regions_per=1)
        # eid-0: 20 trials → likely has NaN features
        _write_h5(tmp_path / 'eid-0.h5', n_trials=20, seed=0)
        # eid-1: 500 trials → all features populated
        _write_h5(tmp_path / 'eid-1.h5', n_trials=500, seed=1)
        group = PhotometrySessionGroup(recs, one=MagicMock(), h5_dir=tmp_path)
        df = group.get_response_features(nan_handling='drop_sessions')
        # The sparse session should be dropped
        assert df.isna().sum().sum() == 0
        assert len(df) <= 2

    def test_drop_features_removes_sparse_columns(self, tmp_path):
        from iblnm.data import PhotometrySessionGroup
        recs = _make_recordings_df(n_eids=3, regions_per=1)
        # Use few trials so some features are frequently NaN
        for i in range(3):
            _write_h5(tmp_path / f'eid-{i}.h5', n_trials=30, seed=i)
        group = PhotometrySessionGroup(recs, one=MagicMock(), h5_dir=tmp_path)
        # First pass: keep all columns (threshold=1.0) to count them
        df_all = group.get_response_features(nan_handling='drop_features',
                                              nan_threshold=1.0)
        n_cols_before = df_all.shape[1]
        nan_rates = df_all.isna().mean()

        # Reset and re-extract with stricter threshold
        group.response_features = None
        df_drop = group.get_response_features(nan_handling='drop_features',
                                               nan_threshold=0.3)
        # Should have fewer columns if any had >30% NaN
        n_expected_drop = (nan_rates > 0.3).sum()
        if n_expected_drop > 0:
            assert df_drop.shape[1] < n_cols_before
        # Remaining columns should have NaN rate <= threshold
        assert (df_drop.isna().mean() <= 0.3 + 1e-10).all()

    def test_invalid_nan_handling_raises(self, tmp_path):
        from iblnm.data import PhotometrySessionGroup
        recs = _make_recordings_df(n_eids=1, regions_per=1)
        _write_h5(tmp_path / 'eid-0.h5', n_trials=200)
        group = PhotometrySessionGroup(recs, one=MagicMock(), h5_dir=tmp_path)
        with pytest.raises(ValueError, match='nan_handling'):
            group.get_response_features(nan_handling='invalid')


class TestResponseSimilarityMatrix:

    def test_returns_symmetric_dataframe(self, tmp_path):
        from iblnm.data import PhotometrySessionGroup
        recs = _make_recordings_df(n_eids=2, regions_per=1)
        _write_h5(tmp_path / 'eid-0.h5', n_trials=200, seed=0)
        _write_h5(tmp_path / 'eid-1.h5', n_trials=200, seed=1)
        group = PhotometrySessionGroup(recs, one=MagicMock(), h5_dir=tmp_path)
        sim = group.response_similarity_matrix(min_trials=1)
        assert isinstance(sim, pd.DataFrame)
        np.testing.assert_allclose(sim.values, sim.values.T, atol=1e-10)

    def test_auto_calls_get_response_features(self, tmp_path):
        from iblnm.data import PhotometrySessionGroup
        recs = _make_recordings_df(n_eids=2, regions_per=1)
        _write_h5(tmp_path / 'eid-0.h5', n_trials=200, seed=0)
        _write_h5(tmp_path / 'eid-1.h5', n_trials=200, seed=1)
        group = PhotometrySessionGroup(recs, one=MagicMock(), h5_dir=tmp_path)
        assert group.response_features is None
        group.response_similarity_matrix(min_trials=1)
        assert group.response_features is not None

    def test_stores_similarity_matrix(self, tmp_path):
        from iblnm.data import PhotometrySessionGroup
        recs = _make_recordings_df(n_eids=2, regions_per=1)
        _write_h5(tmp_path / 'eid-0.h5', n_trials=200, seed=0)
        _write_h5(tmp_path / 'eid-1.h5', n_trials=200, seed=1)
        group = PhotometrySessionGroup(recs, one=MagicMock(), h5_dir=tmp_path)
        sim = group.response_similarity_matrix(min_trials=1)
        assert group.similarity_matrix is not None
        pd.testing.assert_frame_equal(sim, group.similarity_matrix)


def _make_decode_recordings(n_per_class=2):
    """Helper: recordings with 2 target_NMs, each with n_per_class subjects."""
    rows = []
    for i in range(n_per_class):
        rows.append({
            'eid': f'eid-A{i}', 'subject': f'subj-A{i}',
            'brain_region': 'VTA-r', 'hemisphere': 'r',
            'target_NM': 'VTA-DA', 'NM': 'DA',
            'session_type': 'biased',
            'start_time': '2024-01-01T10:00:00', 'number': 1,
            'task_protocol': 'biased_protocol',
        })
        rows.append({
            'eid': f'eid-B{i}', 'subject': f'subj-B{i}',
            'brain_region': 'VTA-r', 'hemisphere': 'r',
            'target_NM': 'DR-5HT', 'NM': '5HT',
            'session_type': 'biased',
            'start_time': '2024-01-01T10:00:00', 'number': 1,
            'task_protocol': 'biased_protocol',
        })
    return pd.DataFrame(rows)


class TestDecodeTarget:

    def test_creates_decoder_attribute(self, tmp_path):
        from iblnm.data import PhotometrySessionGroup
        from iblnm.analysis import TargetNMDecoder
        recs = _make_decode_recordings(n_per_class=3)
        for _, rec in recs.iterrows():
            _write_h5(tmp_path / f'{rec["eid"]}.h5', n_trials=200,
                       seed=hash(rec['eid']) % 1000)
        group = PhotometrySessionGroup(recs, one=MagicMock(), h5_dir=tmp_path)
        group.decode_target(min_trials=1)
        assert isinstance(group.decoder, TargetNMDecoder)

    def test_decoder_has_contributions(self, tmp_path):
        from iblnm.data import PhotometrySessionGroup
        recs = _make_decode_recordings(n_per_class=3)
        for _, rec in recs.iterrows():
            _write_h5(tmp_path / f'{rec["eid"]}.h5', n_trials=200,
                       seed=hash(rec['eid']) % 1000)
        group = PhotometrySessionGroup(recs, one=MagicMock(), h5_dir=tmp_path)
        group.decode_target(min_trials=1)
        assert hasattr(group.decoder, 'contributions')
        assert isinstance(group.decoder.contributions, pd.DataFrame)


# =============================================================================
# filter_sessions Tests
# =============================================================================

class TestFilterSessions:

    def test_filters_session_types(self):
        from iblnm.data import PhotometrySessionGroup
        df = _make_sessions_df(n_eids=2, regions_per=1)
        df.loc[0, 'session_type'] = 'habituation'
        group = PhotometrySessionGroup(df, one=MagicMock())
        group.filter_sessions(
            session_types=('biased',), qc_blockers=set(),
            targetnms=False,
            min_performance=False, required_contrasts=False,
        )
        assert 'eid-0' not in group.sessions['eid'].values

    def test_excludes_subjects(self):
        from iblnm.data import PhotometrySessionGroup
        df = _make_sessions_df(n_eids=2, regions_per=1)
        group = PhotometrySessionGroup(df, one=MagicMock())
        group.filter_sessions(
            exclude_subjects=['subj-0'], qc_blockers=set(),
            targetnms=False,
            min_performance=False, required_contrasts=False,
        )
        assert 'subj-0' not in group.sessions['subject'].values

    def test_excludes_eids_to_drop_by_default(self):
        from iblnm.data import PhotometrySessionGroup
        from iblnm.config import EIDS_TO_DROP
        df = _make_sessions_df(n_eids=2, regions_per=1)
        df.loc[0, 'eid'] = EIDS_TO_DROP[0]
        group = PhotometrySessionGroup(df, one=MagicMock())
        group.filter_sessions(
            qc_blockers=set(), targetnms=False,
            min_performance=False, required_contrasts=False,
            photometry_qc=False,
        )
        assert EIDS_TO_DROP[0] not in group.sessions['eid'].values
        assert 'eid-1' in group.sessions['eid'].values

    def test_exclude_eids_false_keeps_dropped(self):
        from iblnm.data import PhotometrySessionGroup
        from iblnm.config import EIDS_TO_DROP
        df = _make_sessions_df(n_eids=2, regions_per=1)
        df.loc[0, 'eid'] = EIDS_TO_DROP[0]
        group = PhotometrySessionGroup(df, one=MagicMock())
        group.filter_sessions(
            exclude_eids=False, qc_blockers=set(), targetnms=False,
            min_performance=False, required_contrasts=False,
            photometry_qc=False,
        )
        assert EIDS_TO_DROP[0] in group.sessions['eid'].values

    def test_filters_qc_blockers(self):
        from iblnm.data import PhotometrySessionGroup
        df = _make_sessions_df(n_eids=2, regions_per=1)
        df['logged_errors'] = [['MissingExtractedData'], []]
        group = PhotometrySessionGroup(df, one=MagicMock())
        group.filter_sessions(
            targetnms=False,
            min_performance=False, required_contrasts=False,
        )
        assert 'eid-0' not in group.sessions['eid'].values

    def test_filters_sessions_without_valid_targets(self):
        from iblnm.data import PhotometrySessionGroup
        df = _make_sessions_df(n_eids=2, regions_per=2)
        # eid-0 has ['target-0', 'target-1'], eid-1 same
        group = PhotometrySessionGroup(df, one=MagicMock())
        group.filter_sessions(
            qc_blockers=set(),
            targetnms=['target-0'],
            min_performance=False, required_contrasts=False,
            photometry_qc=False,
        )
        # Both sessions have target-0, so both survive
        assert len(group.sessions) == 2

    def test_session_lists_name_only_kept_targets(self):
        """A session kept for one target does not carry the other's fiber.

        The DR+MR shape: the session survives on the analysed target, and the
        row `process` hands `PhotometrySession` must not name the excluded one,
        or a per-session pass measures it.
        """
        from iblnm.data import PhotometrySessionGroup
        df = _make_sessions_df(n_eids=1, regions_per=2)
        group = PhotometrySessionGroup(df, one=MagicMock())
        group.filter_sessions(
            qc_blockers=set(),
            targetnms=['target-0'],
            photometry_qc=False,
            min_performance=False, required_contrasts=False,
        )
        session = group.sessions.iloc[0]
        assert session['target_NM'] == ['target-0']
        assert len(session['brain_region']) == 1
        assert len(session['hemisphere']) == 1

    def test_region_less_session_keeps_empty_lists(self):
        """With the recording filters off, `sessions` round-trips the catalog.

        `scripts/download.py` writes `sessions.pqt` from `group.sessions` with
        every recording filter off, and the catalog holds sessions Alyx gave no
        region at all; their empty lists must come back empty.
        """
        from iblnm.data import PhotometrySessionGroup
        df = _make_sessions_df(n_eids=2, regions_per=1)
        for column in ('brain_region', 'hemisphere', 'target_NM'):
            df.at[1, column] = []
        group = PhotometrySessionGroup(df, one=MagicMock())
        group.filter_sessions(
            qc_blockers=set(), targetnms=False, photometry_qc=False,
            min_performance=False, required_contrasts=False,
        )
        sessions = group.sessions.set_index('eid')
        assert sessions.loc['eid-0', 'brain_region'] == ['VTA-r']
        assert sessions.loc['eid-1', 'brain_region'] == []
        assert sessions.loc['eid-1', 'target_NM'] == []

    def test_drops_session_with_no_valid_targets(self):
        from iblnm.data import PhotometrySessionGroup
        df = _make_sessions_df(n_eids=2, regions_per=1)
        # eid-0 has ['target-0'], eid-1 has ['target-0']
        # Change eid-1 to have only invalid target
        df.at[1, 'target_NM'] = ['target-invalid']
        group = PhotometrySessionGroup(df, one=MagicMock())
        group.filter_sessions(
            qc_blockers=set(),
            targetnms=['target-0'],
            min_performance=False, required_contrasts=False,
            photometry_qc=False,
        )
        assert 'eid-1' not in group.sessions['eid'].values
        assert 'eid-0' in group.sessions['eid'].values

    def test_empty_after_filtering(self):
        from iblnm.data import PhotometrySessionGroup
        df = _make_sessions_df(n_eids=2, regions_per=1)
        group = PhotometrySessionGroup(df, one=MagicMock())
        group.filter_sessions(
            session_types=('ephys',),  # none match
            qc_blockers=set(),
            targetnms=False,
            min_performance=False, required_contrasts=False,
        )
        assert len(group.sessions) == 0

    def test_returns_none(self):
        from iblnm.data import PhotometrySessionGroup
        df = _make_sessions_df(n_eids=1, regions_per=1)
        group = PhotometrySessionGroup(df, one=MagicMock())
        result = group.filter_sessions(
            qc_blockers=set(),
            targetnms=False,
            min_performance=False, required_contrasts=False,
        )
        assert result is None

    def test_min_performance_float_applies_to_all(self):
        """Float min_performance filters all session types."""
        from iblnm.data import PhotometrySessionGroup
        df = _make_sessions_df(n_eids=3, regions_per=1)
        df['session_type'] = ['training', 'biased', 'ephys']
        df['fraction_correct'] = [0.6, 0.8, 0.5]
        df['contrasts'] = [[0, 6.25, 12.5, 25, 100]] * 3

        group = PhotometrySessionGroup(df, one=MagicMock())
        group.filter_sessions(
            targetnms=False,
            min_performance=0.7,
            required_contrasts=False,
            photometry_qc=False,
        )

        remaining = set(group.sessions['eid'].values)
        assert 'eid-1' in remaining  # 0.8 >= 0.7
        assert 'eid-0' not in remaining  # 0.6 < 0.7
        assert 'eid-2' not in remaining  # 0.5 < 0.7

    def test_min_performance_dict_applies_per_type(self):
        """Dict min_performance applies thresholds per session type."""
        from iblnm.data import PhotometrySessionGroup
        df = _make_sessions_df(n_eids=3, regions_per=1)
        df['session_type'] = ['training', 'biased', 'biased']
        df['fraction_correct'] = [0.6, 0.7, 0.9]
        df['contrasts'] = [[0, 6.25, 12.5, 25, 100]] * 3

        group = PhotometrySessionGroup(df, one=MagicMock())
        group.filter_sessions(
            session_types=('training', 'biased'),
            targetnms=False,
            min_performance={'training': 0.5, 'biased': 0.8},
            required_contrasts=False,
            photometry_qc=False,
        )

        remaining = set(group.sessions['eid'].values)
        assert 'eid-0' in remaining  # training 0.6 >= 0.5
        assert 'eid-1' not in remaining  # biased 0.7 < 0.8
        assert 'eid-2' in remaining  # biased 0.9 >= 0.8

    def test_required_contrasts_exact_match(self):
        """required_contrasts filters sessions whose contrast set doesn't match exactly."""
        from iblnm.data import PhotometrySessionGroup
        df = _make_sessions_df(n_eids=3, regions_per=1)
        df['fraction_correct'] = [0.9, 0.9, 0.9]
        df['contrasts'] = [
            [0, 6.25, 12.5, 25, 100],
            [0, 6.25, 12.5, 25, 50, 100],
            [0, 6.25, 25, 100],
        ]

        group = PhotometrySessionGroup(df, one=MagicMock())
        group.filter_sessions(
            targetnms=False,
            min_performance=False,
            required_contrasts={0, 6.25, 12.5, 25, 100},
            photometry_qc=False,
        )

        remaining = set(group.sessions['eid'].values)
        assert remaining == {'eid-0'}

    def test_required_contrasts_applies_to_all_session_types(self):
        """Contrast filtering applies to biased and ephys, not just training."""
        from iblnm.data import PhotometrySessionGroup
        df = _make_sessions_df(n_eids=2, regions_per=1)
        df['session_type'] = ['biased', 'ephys']
        df['fraction_correct'] = [0.9, 0.9]
        df['contrasts'] = [
            [0, 6.25, 12.5, 25, 100],
            [0, 6.25, 12.5, 25, 50, 100],
        ]

        group = PhotometrySessionGroup(df, one=MagicMock())
        group.filter_sessions(
            session_types=('biased', 'ephys'),
            targetnms=False,
            min_performance=False,
            required_contrasts={0, 6.25, 12.5, 25, 100},
            photometry_qc=False,
        )

        remaining = set(group.sessions['eid'].values)
        assert remaining == {'eid-0'}

    def test_catalog_unchanged_after_filter(self):
        """_catalog retains all rows after filter_sessions."""
        from iblnm.data import PhotometrySessionGroup
        df = _make_sessions_df(n_eids=4, regions_per=1)
        group = PhotometrySessionGroup(df, one=MagicMock())
        group.filter_sessions(
            session_types=('ephys',),  # none match (all are biased)
            qc_blockers=set(), targetnms=False,
            min_performance=False, required_contrasts=False,
        )
        assert len(group._catalog) == 4

    def test_filter_sessions_returns_different_views(self):
        """Calling filter_sessions again changes the sessions view."""
        from iblnm.data import PhotometrySessionGroup
        df = _make_sessions_df(n_eids=4, regions_per=1)
        df['session_type'] = ['biased', 'biased', 'ephys', 'ephys']
        group = PhotometrySessionGroup(df, one=MagicMock())
        group.filter_sessions(
            session_types=('biased',), qc_blockers=set(),
            targetnms=False, min_performance=False, required_contrasts=False,
            photometry_qc=False,
        )
        assert len(group.sessions) == 2
        group.filter_sessions(
            session_types=('ephys',), qc_blockers=set(),
            targetnms=False, min_performance=False, required_contrasts=False,
            photometry_qc=False,
        )
        assert len(group.sessions) == 2
        assert set(group.sessions['session_type']) == {'ephys'}

    def test_sessions_snapshot_is_independent(self):
        """Snapshot of group.sessions is not affected by subsequent filter calls."""
        from iblnm.data import PhotometrySessionGroup
        df = _make_sessions_df(n_eids=4, regions_per=1)
        df['session_type'] = ['biased', 'biased', 'ephys', 'ephys']
        group = PhotometrySessionGroup(df, one=MagicMock())
        group.filter_sessions(
            session_types=('biased',), qc_blockers=set(),
            targetnms=False, min_performance=False, required_contrasts=False,
            photometry_qc=False,
        )
        snapshot = group.sessions
        group.filter_sessions(
            session_types=('ephys',), qc_blockers=set(),
            targetnms=False, min_performance=False, required_contrasts=False,
            photometry_qc=False,
        )
        assert set(snapshot['session_type']) == {'biased'}

    def test_lab_filter(self):
        """lab parameter keeps only sessions from that lab."""
        from iblnm.data import PhotometrySessionGroup
        df = _make_sessions_df(n_eids=4, regions_per=1)
        df['lab'] = ['mainenlab', 'mainenlab', 'cortexlab', 'cortexlab']
        group = PhotometrySessionGroup(df, one=MagicMock())
        group.filter_sessions(
            lab='mainenlab', qc_blockers=set(),
            session_types=False, targetnms=False,
            min_performance=False, required_contrasts=False,
            photometry_qc=False,
        )
        assert set(group.sessions['lab']) == {'mainenlab'}
        assert len(group.sessions) == 2

    def test_start_time_min_filter(self):
        """start_time_min excludes subjects whose first session is before the cutoff."""
        from iblnm.data import PhotometrySessionGroup
        df = _make_sessions_df(n_eids=4, regions_per=1)
        df['subject'] = ['subj-0', 'subj-0', 'subj-1', 'subj-1']
        df['start_time'] = ['2023-06-01T10:00:00', '2023-07-01T10:00:00',
                            '2024-01-15T10:00:00', '2024-02-01T10:00:00']
        group = PhotometrySessionGroup(df, one=MagicMock())
        group.filter_sessions(
            start_time_min='2024-01-01', qc_blockers=set(),
            session_types=False, targetnms=False,
            min_performance=False, required_contrasts=False,
            photometry_qc=False,
        )
        assert 'subj-0' not in group.sessions['subject'].values
        assert 'subj-1' in group.sessions['subject'].values
        assert len(group.sessions) == 2


# =============================================================================
# fit_lmm Tests
# =============================================================================


def _make_group_with_events():
    """Create a PhotometrySessionGroup with synthetic events for LMM testing.

    3 subjects, 2 target_NMs, 3 events. Events have a known contrast effect.
    """
    from iblnm.data import PhotometrySessionGroup

    rng = np.random.default_rng(0)
    subjects = ['s0', 's1', 's2']
    target_nms = ['VTA-DA', 'DR-5HT']
    events = ['stimOnTrigger_times', 'firstMovement_times', 'feedback_times']
    contrasts = [0.0, 0.0625, 0.125, 0.25, 1.0]
    n_per_cell = 15

    rows = []
    for target_nm in target_nms:
        for subj in subjects:
            subj_intercept = rng.normal(0, 0.3)
            for event in events:
                for side_val in ['left', 'right']:
                    for fb in [1, -1]:
                        for contrast in contrasts:
                            for _ in range(n_per_cell):
                                log_c = contrast_transform(contrast)
                                response = (
                                    1.0 + 0.5 * log_c
                                    + 0.2 * (1 if fb == 1 else 0)
                                    + subj_intercept
                                    + rng.normal(0, 0.5)
                                )
                                rows.append({
                                    'eid': f'eid-{subj}-{target_nm}',
                                    'subject': subj,
                                    'target_NM': target_nm,
                                    'NM': target_nm.split('-')[1],
                                    'brain_region': target_nm.split('-')[0],
                                    'hemisphere': 'r',
                                    'event': event,
                                    'trial': len(rows),
                                    'stim_side': side_val,
                                    'signed_contrast': (
                                        contrast if side_val == 'right'
                                        else -contrast
                                    ),
                                    'contrast': contrast,
                                    'choice': rng.choice([-1, 1]),
                                    'feedbackType': fb,
                                    'probabilityLeft': 0.5,
                                    'reaction_time': 0.2,
                                    'response': response,
                                    'session_type': 'biased',
                                })

    from iblnm.task import add_relative_contrast

    magnitudes = pd.DataFrame(rows)
    magnitudes['movement_time'] = 0.15
    magnitudes['response_time'] = 1.0
    # Per-trial variation so peak_velocity and log_reaction_time are not constant
    # (constants are collinear with the intercept and make the persession design
    # singular). The trial-level values repeat across a trial's events, as the
    # merged frame carries them. Fixed seed keeps the fixture deterministic.
    mvmt_rng = np.random.default_rng(1)
    per_trial = magnitudes.drop_duplicates(subset=['eid', 'trial'])[
        ['eid', 'trial']].copy()
    per_trial['peak_velocity'] = mvmt_rng.uniform(0.5, 2.0, len(per_trial))
    per_trial['reaction_time'] = mvmt_rng.uniform(0.1, 0.5, len(per_trial))
    magnitudes = add_relative_contrast(
        magnitudes.drop(columns='reaction_time').merge(
            per_trial, on=['eid', 'trial'], how='left'))

    # Build minimal recordings DataFrame
    rec_rows = []
    for target_nm in target_nms:
        for subj in subjects:
            rec_rows.append({
                'eid': f'eid-{subj}-{target_nm}',
                'subject': subj,
                'brain_region': target_nm.split('-')[0],
                'hemisphere': 'r',
                'target_NM': target_nm,
                'NM': target_nm.split('-')[1],
                'session_type': 'biased',
                'start_time': '2024-01-01T10:00:00',
                'number': 1,
                'task_protocol': 'biased_protocol',
            })
    recs = pd.DataFrame(rec_rows)

    group = PhotometrySessionGroup(recs, one=MagicMock())
    return group, magnitudes


# The three-factor design of the `feedback` RESPONSES entry, every level kept.
_ANOVA_SPEC = {'contrast': [], 'side': [], 'feedbackType': []}


class TestAnovaResponseMagnitudes:

    def test_returns_dict(self):
        group, magnitudes = _make_group_with_events()
        result = group.response_anovaRM_fit(
            magnitudes, _ANOVA_SPEC, min_trials=5, min_subjects=2)
        assert isinstance(result, dict)

    def test_keys_are_target_event_tuples(self):
        group, magnitudes = _make_group_with_events()
        result = group.response_anovaRM_fit(
            magnitudes, _ANOVA_SPEC, min_trials=5, min_subjects=2)
        for key in result:
            assert len(key) == 2
            target_nm, event_label = key
            assert isinstance(target_nm, str)
            assert isinstance(event_label, str)

    def test_values_are_anova_tables(self):
        group, magnitudes = _make_group_with_events()
        result = group.response_anovaRM_fit(
            magnitudes, _ANOVA_SPEC, min_trials=5, min_subjects=2)
        assert len(result) > 0
        for table in result.values():
            assert isinstance(table, pd.DataFrame)
            for col in ['Source', 'F', 'Pr(>F)', 'n_subjects',
                        'n_subjects_dropped']:
                assert col in table.columns

    def test_seven_terms_per_group(self):
        """3 factors → 7 terms (3 main + 3 two-way + 1 three-way)."""
        group, magnitudes = _make_group_with_events()
        result = group.response_anovaRM_fit(
            magnitudes, _ANOVA_SPEC, min_trials=5, min_subjects=2)
        for table in result.values():
            assert len(table) == 7

    def test_stores_results_on_self(self):
        group, magnitudes = _make_group_with_events()
        group.response_anovaRM_fit(
            magnitudes, _ANOVA_SPEC, min_trials=5, min_subjects=2)
        assert hasattr(group, 'anova_results')
        assert isinstance(group.anova_results, dict)


def _percent_contrast_magnitudes(seed=0):
    """Magnitudes over the percent contrast levels, with one high-only subject.

    Three subjects x one cohort x one event, every cell of
    contrast x side x feedbackType filled with six trials. ``s2`` holds the
    100% level alone, so a spec restricting contrast leaves it with nothing.
    """
    rng = np.random.default_rng(seed)
    rows = [
        {
            'eid': f'eid-{subj}',
            'subject': subj,
            'target_NM': 'VTA-DA',
            'brain_region': 'VTA',
            'hemisphere': 'r',
            'event': 'feedback_times',
            'trial': i,
            'contrast': contrast,
            'side': side,
            'feedbackType': fb,
            'reaction_time': rng.uniform(0.1, 0.5),
            'response': rng.normal(),
        }
        for subj in ['s0', 's1', 's2']
        for contrast in ([100.0] if subj == 's2' else [0.0, 6.25, 100.0])
        for side in ['contra', 'ipsi']
        for fb in [1, -1]
        for i in range(6)
    ]
    return pd.DataFrame(rows)


class TestAnovaFactorSpec:
    """The factors, their levels and the floors all come from the entry."""

    def test_two_way_spec_fits_two_factors(self):
        group, magnitudes = _make_group_with_events()
        result = group.response_anovaRM_fit(
            magnitudes, {'contrast': [], 'side': []},
            min_trials=5, min_subjects=2)
        assert len(result) > 0
        for table in result.values():
            assert set(table['Source']) == {'contrast', 'side',
                                            'contrast:side'}

    def test_level_filter_precedes_aggregation(self):
        """Restricting contrast keeps two levels and drops a high-only mouse."""
        group, _ = _make_group_with_events()
        magnitudes = _percent_contrast_magnitudes()
        result = group.response_anovaRM_fit(
            magnitudes, {'contrast': [0, 6.25], 'side': [], 'feedbackType': []},
            min_trials=5, min_subjects=2)
        table = result[('VTA-DA', 'feedback')]
        # 2 x 2 x 2 cells: one degree of freedom per factor
        assert (table.set_index('Source')['Num DF'] == 1).all()
        # s2 held only the excluded level, so it never reaches the fit and is
        # not counted incomplete either
        assert (table['n_subjects'] == 2).all()
        assert (table['n_subjects_dropped'] == 0).all()

    def test_unknown_factor_raises(self):
        group, magnitudes = _make_group_with_events()
        with pytest.raises(ValueError):
            group.response_anovaRM_fit(
                magnitudes, {'contrast': [], 'block_bias': []},
                min_trials=5, min_subjects=2)

    def test_cohort_without_two_complete_subjects_is_skipped(self):
        """A cohort too sparse to balance drops out of the results rather than
        ending the run: the repeated-measures fit needs two subjects holding
        every cell, and a subject missing one is dropped inside it."""
        group, magnitudes = _make_group_with_events()
        # Leave one subject holding a single contrast, so only it is complete
        # once the other subjects lose their cells to the trial minimum.
        thin = magnitudes[(magnitudes['subject'] == 's1')
                          | (magnitudes['contrast'] == 0)]

        result = group.response_anovaRM_fit(
            thin, {'contrast': [], 'side': []},
            min_trials=5, min_subjects=2)

        assert all(len(table) for table in result.values())


# =============================================================================
# Per-session model frame tests
# =============================================================================


def _session_with_planted_trials(n_regions=1, fast_response=False):
    """Session whose four trials each exercise one modeling filter.

    Trials 0 and 3 pass; trial 1 breaks ``response_time > 0.05`` (false start)
    and trial 2 breaks ``choice != 0`` (no-go). Trial 3 sits in a biased block
    (``probabilityLeft == 0.8``), which the selection keeps. The response is a
    flat 1.0 after every event, so each magnitude is 1.0. ``fast_response``
    moves every choice to 10 ms after stimulus onset, so feedback lands before
    the response window opens and the stimulus-locked window is masked away
    end to end.
    """
    from iblnm.data import PhotometrySession

    regions = ['VTA-r', 'DR-l'][:n_regions]
    series = pd.Series({
        'eid': 'eid-0', 'subject': 's0',
        'start_time': '2024-01-01T10:00:00', 'number': 1,
        'task_protocol': 'biased', 'session_type': 'biased', 'NM': 'DA',
        'brain_region': regions, 'hemisphere': ['r', 'l'][:n_regions],
        'target_NM': ['VTA-DA', 'DR-5HT'][:n_regions],
    })
    ps = PhotometrySession(series, one=MagicMock(), load_data=False)

    n_trials, n_time = 4, 61
    tpts = np.linspace(-1, 1, n_time)
    events = ['stimOnTrigger_times', 'firstMovement_times', 'feedback_times']
    data = np.zeros((len(events), n_trials, n_time))
    data[:, :, tpts >= 0] = 1.0
    ps.photometry_responses = {
        region: xr.DataArray(
            data, dims=['event', 'trial', 'time'],
            coords={'event': events, 'trial': np.arange(n_trials),
                    'time': tpts})
        for region in regions
    }

    stim_on = np.array([10.0, 20.0, 30.0, 40.0])
    # Trial 1 is a false start unless every trial is one.
    response = stim_on + (0.01 if fast_response
                          else np.array([1.0, 0.01, 1.0, 1.0]))
    ps.trials = pd.DataFrame({
        'trial': np.arange(n_trials),
        'stimOnTrigger_times': stim_on,
        'firstMovement_times': stim_on + 0.2,
        'response_times': response,
        'feedback_times': response + 0.0005,
        'signed_contrast': [0.25, 0.25, 0.25, 0.25],
        'contrast': [25.0, 25.0, 25.0, 25.0],
        'stim_side': ['right', 'right', 'right', 'right'],
        'feedbackType': [1, 1, 1, 1],
        'choice': [1, 1, 0, 1],                    # trial 2: no-go
        'probabilityLeft': [0.5, 0.5, 0.5, 0.8],   # trial 3: biased block
    })
    ps.wheel_peak_velocity = np.array([1.0, 2.0, 3.0, 4.0])
    return ps


class TestCodePredictors:

    @staticmethod
    def _code(df, **kwargs):
        from iblnm.data import PhotometrySession
        return PhotometrySession.code_predictors(df, **kwargs)

    def _frame(self):
        # contrast in percent units (compute_trial_contrasts multiplies by 100);
        # log2 coding requires nonzero values >= 1.
        return pd.DataFrame({
            'contrast': [0.0, 6.25, 100.0],
            'side': ['contra', 'ipsi', 'contra'],
            'choice_side': ['contra', 'ipsi', 'ipsi'],
            'feedbackType': [1, -1, 1],
            'reaction_time': [0.03, 0.3, 0.01],
            'peak_velocity': [40.0, 55.0, 90.0],
        })

    def test_side_and_reward_deviation_coded(self):
        coded = self._code(self._frame())
        assert set(coded['side']) <= {-0.5, 0.5}
        assert set(coded['reward']) <= {-0.5, 0.5}
        assert coded['side'].tolist() == [0.5, -0.5, 0.5]
        assert coded['reward'].tolist() == [0.5, -0.5, 0.5]

    def test_choice_side_deviation_coded(self):
        coded = self._code(self._frame())
        # contra = +0.5, ipsi = −0.5, same scheme as stimulus side.
        assert coded['choice_side'].tolist() == [0.5, -0.5, -0.5]

    def test_contrast_log2_coded_and_centered(self):
        coded = self._code(self._frame())
        expected = np.array([0.0, np.log2(6.25), np.log2(100.0)])
        expected = expected - expected.mean()
        assert coded['contrast'].mean() == pytest.approx(0.0, abs=1e-12)
        np.testing.assert_allclose(coded['contrast'].values, expected)

    def test_peak_velocity_centered(self):
        df = self._frame()
        coded = self._code(df)
        assert coded['peak_velocity'].mean() == pytest.approx(0.0, abs=1e-12)
        np.testing.assert_allclose(
            coded['peak_velocity'].values,
            df['peak_velocity'].values - df['peak_velocity'].values.mean())

    def test_absent_continuous_predictor_is_harmless(self):
        df = self._frame().drop(columns=['peak_velocity'])
        coded = self._code(df)
        assert coded['contrast'].mean() == pytest.approx(0.0, abs=1e-12)
        assert coded['log_reaction_time'].mean() == pytest.approx(0.0, abs=1e-12)

    def test_reaction_time_logged_and_centered(self):
        # Raw reaction times are right-skewed, so centering before the log
        # would leave a nonzero mean; the log runs first.
        df = self._frame()
        df['reaction_time'] = [0.2, 2.0, 0.0]
        coded = self._code(df)
        logged = np.array([np.log10(0.2), np.log10(2.0), np.nan])
        np.testing.assert_allclose(
            coded['log_reaction_time'].values, logged - np.nanmean(logged))
        assert coded['log_reaction_time'].mean() == pytest.approx(0.0, abs=1e-12)

    def test_quiescence_zscored(self):
        df = self._frame().assign(quiescencePeriod=[0.4, 0.6, 1.1])
        coded = self._code(df)
        values = df['quiescencePeriod'].values
        np.testing.assert_allclose(
            coded['quiescence'].values,
            (values - values.mean()) / values.std())

    def test_response_time_logged_and_centered(self):
        df = self._frame().assign(response_time=[0.5, 1.0, 2.0])
        coded = self._code(df)
        logged = np.log10([0.5, 1.0, 2.0])
        np.testing.assert_allclose(
            coded['log_response_time'].values, logged - logged.mean())

    def test_input_frame_not_mutated(self):
        df = self._frame()
        before = df.copy(deep=True)
        self._code(df)
        pd.testing.assert_frame_equal(df, before)

    def test_absent_predictor_column_is_skipped(self):
        # A formula that reads none of these codes on a frame that carries
        # none of them; coding is per column, so a missing one is not an error.
        df = self._frame().drop(columns=['choice_side', 'feedbackType'])
        coded = self._code(df)
        assert coded['side'].tolist() == [0.5, -0.5, 0.5]


def _make_group_for_response_lmm():
    """``_make_group_with_events`` with percent-unit contrasts.

    The models code contrast with the default ``log2`` scheme, which requires
    percent units (nonzero values >= 1); the shared events fixture uses
    fractional contrasts. Rescaling the sign-preserving contrast columns leaves
    ``add_relative_contrast``'s side/relative_contrast derivation unchanged.
    """
    group, magnitudes = _make_group_with_events()
    magnitudes['contrast'] *= 100
    magnitudes['signed_contrast'] *= 100
    # The movement control `RESPONSE_MODEL_FORMULA` holds.
    magnitudes['wheel_speed'] = np.random.default_rng(0).uniform(
        0, 3, len(magnitudes))
    return group, magnitudes


class TestFitResponseModel:
    """Tests for PhotometrySession.fit_response_model (single OLS fit)."""

    def _coded_frame(self, n=60, seed=0):
        """Synthetic coded trial frame with a `response` driven by `contrast`."""
        rng = np.random.default_rng(seed)
        contrast = rng.uniform(-1, 1, n)
        response = 2.0 * contrast + rng.normal(0, 0.1, n)
        return pd.DataFrame({'contrast': contrast, 'response': response})

    def test_rsquared_matches_direct_fit_ols(self, mock_photometry_session):
        from iblnm.analysis import fit_ols
        df = self._coded_frame()
        fit = mock_photometry_session.fit_response_model(df, '{response} ~ contrast')
        direct = fit_ols('response ~ contrast', df)
        assert fit.rsquared == direct.rsquared

    def test_response_col_substituted_into_formula(self, mock_photometry_session):
        from iblnm.analysis import fit_ols
        df = self._coded_frame().rename(columns={'response': 'magnitude'})
        fit = mock_photometry_session.fit_response_model(
            df, '{response} ~ contrast', response_col='magnitude')
        direct = fit_ols('magnitude ~ contrast', df)
        assert fit.rsquared == direct.rsquared

    def test_fits_through_the_substitutable_engine_not_fit_ols(
            self, mock_photometry_session, monkeypatch):
        """The real fits and the permutation null must come from one
        implementation, or the test statistic and its null distribution are
        not comparable. `SubstitutableOLS` is the one the null uses, so it is
        the one the real fits use too — `fit_ols` stays for the analyses that
        do not build a null.
        """
        from iblnm import analysis
        from iblnm.analysis import OLSResult
        monkeypatch.setattr(analysis, 'fit_ols', lambda *a, **k: pytest.fail(
            'the response fits went through fit_ols'))

        fit = mock_photometry_session.fit_response_model(
            self._coded_frame(), '{response} ~ contrast')

        assert isinstance(fit, OLSResult)

    def test_returns_none_on_singular_design(self, mock_photometry_session):
        df = self._coded_frame()
        df['contrast'] = 1.0  # constant predictor -> collinear with intercept
        assert mock_photometry_session.fit_response_model(
            df, '{response} ~ contrast') is None

    def test_ols_fits_empty_after_construction(self, minimal_session_series):
        from iblnm.data import PhotometrySession
        ps = PhotometrySession(minimal_session_series, one=MagicMock(),
                               load_data=False)
        assert ps.ols_fits == {}


def _make_session_for_persession(n_trials=120, contrast_gain=2.0, seed=0,
                                 eid='test-eid', subject='mouse1',
                                 region='VTA-r', hemisphere='r',
                                 target_nm='VTA-DA', unusable_trials=False):
    """PhotometrySession with contrast-driven responses for one recording.

    The early-window magnitude of every event is ``contrast_gain * contrast``
    plus small noise, so the ``contrast`` predictor carries real variance.
    Trials are all unbiased-block go trials with a real response. Under
    ``unusable_trials`` the first five carry the defects the predictor criteria
    exist to remove, one each: a zero reaction time (no log), an all-NaN wheel
    cut (no ``peak_velocity``), then a blank ``stim_side``, ``feedbackType``
    and ``contrast``. The last two blanks are the ones no downstream check
    would catch, since ``code_predictors`` codes them through ``np.where`` and
    a blank comes out as the opposite level rather than as a blank. Off by
    default, so the fixtures that record golden fit values keep every trial
    usable.
    The identity arguments (``eid``/``subject``/``region``/``hemisphere``/
    ``target_nm``) let callers build a multi-recording group; ``wheel_fs`` is
    set so the session round-trips through ``save_h5``.
    """
    import xarray as xr
    from iblnm.data import PhotometrySession

    series = pd.Series({
        'eid': eid, 'subject': subject,
        'start_time': '2024-01-01T10:00:00', 'number': 1,
        'task_protocol': 'biased', 'session_type': 'biased',
        'brain_region': [region], 'hemisphere': [hemisphere],
        'target_NM': [target_nm],
    })
    ps = PhotometrySession(series, one=MagicMock(), load_data=False)

    rng = np.random.default_rng(seed)
    n_time = 61
    tpts = np.linspace(-1, 1, n_time)
    events = ['stimOnTrigger_times', 'firstMovement_times', 'feedback_times']

    # Percent units, as the real `contrast` column is stored (log2 coding
    # expects nonzero values >= 1).
    contrasts = np.array([0.0, 6.25, 12.5, 25.0, 100.0])
    contrast_vals = rng.choice(contrasts, n_trials)
    sides = rng.choice(['left', 'right'], n_trials)
    signed = np.where(sides == 'left', -1, 1) * contrast_vals

    # Magnitude per (event, trial) driven by unsigned contrast; broadcast it
    # across the whole post-event window so the window mean recovers it.
    magnitude = contrast_gain * (contrast_vals / 100) + rng.normal(0, 0.05,
                                                                   n_trials)
    data = np.zeros((len(events), n_trials, n_time))
    data[:, :, tpts >= 0] = magnitude[None, :, None]
    ps.photometry_responses = {
        region: xr.DataArray(
            data, dims=['event', 'trial', 'time'],
            coords={'event': events,
                    'trial': np.arange(n_trials), 'time': tpts},
        )
    }

    # Vary the inter-event gaps so reaction/movement times are not constant
    # (a constant log predictor collinear with the intercept fails the fit).
    stim_on = np.linspace(10, 10 + n_trials, n_trials)
    reaction = rng.uniform(0.1, 0.5, n_trials)
    if unusable_trials:
        reaction[0] = 0.0  # no log10
    movement = rng.uniform(0.2, 1.0, n_trials)
    ps.trials = pd.DataFrame({
        'trial': np.arange(n_trials),
        'stimOnTrigger_times': stim_on,
        'firstMovement_times': stim_on + reaction,
        'response_times': stim_on + reaction + movement,
        # Feedback delivery lags the choice by the measured correct-trial
        # amount, 0.5 ms.
        'feedback_times': stim_on + reaction + movement + 0.0005,
        'signed_contrast': signed,
        'contrast': contrast_vals,
        'stim_side': sides,
        'feedbackType': rng.choice([1., -1.], n_trials),
        'choice': rng.choice([-1, 1], n_trials),
        'probabilityLeft': np.full(n_trials, 0.5),
    })
    if unusable_trials:
        # Blanks the np.where coding would otherwise read as the other level.
        ps.trials.loc[2, 'stim_side'] = None
        ps.trials.loc[3, 'feedbackType'] = np.nan
        ps.trials.loc[4, 'contrast'] = np.nan
    # The wheel cut is what `peak_velocity` is built from; the caller writes it
    # to the store alongside the photometry.
    wheel_cut = rng.normal(0, 1, (1, n_trials, 50))
    if unusable_trials:
        wheel_cut[:, 1, :] = np.nan  # no velocity, so no peak_velocity
    ps.wheel_responses = {
        WHEEL_LABEL: xr.DataArray(
            wheel_cut,
            dims=['event', 'trial', 'time'],
            coords={'event': ['stimOnTrigger_times'], 'trial': np.arange(n_trials),
                    'time': np.arange(50) / 100},
        )
    }
    # The stored regressor, reduced from that cut as the download build does.
    ps.extract_peak_velocity()
    # The preprocessed wheel the `wheel_speed` control is cut from, on the
    # `WHEEL_FS` grid; drawn last so the draws above keep their values.
    wheel_times = np.arange(0, stim_on[-1] + 5, 1 / WHEEL_FS)
    ps.wheel_velocity = pd.Series(rng.normal(0, 2, len(wheel_times)),
                                  index=wheel_times)
    return ps


def _persession_recordings(rows):
    """Recordings DataFrame from (eid, subject, region, hemi, target_NM) tuples.

    ``target_NM`` is filled in at query time and is the authoritative source —
    the modelling pass tags its rows from here, not from the H5 ``/metadata``
    (where the field may be missing).
    """
    return pd.DataFrame([
        {'eid': eid, 'subject': subject, 'brain_region': region,
         'hemisphere': hemi, 'target_NM': target_nm, 'NM': target_nm[-2:],
         'session_type': 'biased', 'start_time': '2024-01-01T10:00:00',
         'number': 1, 'task_protocol': 'biased'}
        for eid, subject, region, hemi, target_nm in rows
    ])


def _persession_group(h5_dir, rows, n_trials=120,
                      unusable_trials=False):
    """Group over ``rows`` with its store written and nothing collected yet.

    Each row gets its own H5 (:func:`_make_session_for_persession`, whose
    responses are contrast-driven and whose wheel is stored so
    ``peak_velocity`` survives the complete-case filter). ``n_trials`` is one
    count for every recording or one per row.
    """
    from iblnm.data import PhotometrySessionGroup

    counts = ([n_trials] * len(rows) if isinstance(n_trials, int)
              else list(n_trials))
    for seed, (row, count) in enumerate(zip(rows, counts)):
        eid, subject, region, hemisphere, target_nm = row
        ps = _make_session_for_persession(
            n_trials=count, seed=seed, eid=eid, subject=subject,
            region=region, hemisphere=hemisphere, target_nm=target_nm,
            unusable_trials=unusable_trials)
        ps.save_h5(h5_dir / f'{eid}.h5',
                   groups=['metadata', 'trials', 'photometry', 'wheel'])
    return PhotometrySessionGroup(_persession_recordings(rows),
                                  one=MagicMock(), h5_dir=h5_dir)


def _add_second_recording(ps, n_missing=0, region='DR-l', hemisphere='l',
                          target_nm='DR-5HT'):
    """Give ``ps`` a second recording, optionally one the store lacks a cut for.

    ``n_missing`` leading trials of the new region carry no signal, so that
    region's cells retain fewer trials than the first region's — the case that
    tells per-cell centring apart from per-session centring. Passing
    ``n_missing=None`` adds the region to the catalog columns alone, leaving
    the store without a cut for it.
    """
    ps.brain_region.append(region)
    ps.hemisphere.append(hemisphere)
    ps.target_NM.append(target_nm)
    if n_missing is None:
        return ps
    responses = ps.photometry_responses[ps.brain_region[0]].copy()
    responses[:, :n_missing, :] = np.nan
    ps.photometry_responses[region] = responses
    return ps


def _donorless_session(**kwargs):
    """:func:`_make_session_for_persession` with its photometry taken away.

    A donor contributes a regressor column and a trial order, never a
    response, so the preparation must run on a session that holds no
    ``photometry_responses`` at all.
    """
    ps = _make_session_for_persession(**kwargs)
    del ps.photometry_responses
    return ps


class TestDonorFrames:
    """Donor-scope selection (PhotometrySession).

    The preparation itself is the script's first-pass link function and is
    covered in ``tests/test_responses.py``; the session's part is narrowing a
    prepared pool to the sessions it may swap columns with.
    """

    @staticmethod
    def _donor_pool():
        """Four donors, each frame tagged with the eid that produced it.

        ``mouse1`` contributes the focal session and a second one; ``mouse2``
        shares the focal target NM and ``mouse3`` does not.
        """
        from iblnm.data import DonorFrame
        rows = [('focal-eid', 'mouse1', ('VTA-DA',)),
                ('sibling-eid', 'mouse1', ('VTA-DA',)),
                ('same-target-eid', 'mouse2', ('VTA-DA',)),
                ('other-target-eid', 'mouse3', ('DR-5HT',))]
        return {eid: DonorFrame(eid, subject, target_nm,
                                pd.DataFrame({'eid': [eid]}))
                for eid, subject, target_nm in rows}

    def _selected_eids(self, donor_scope):
        ps = _donorless_session(eid='focal-eid', subject='mouse1',
                                target_nm='VTA-DA')
        frames = ps.select_donors(self._donor_pool(), donor_scope)
        return [frame['eid'].iloc[0] for frame in frames]

    def test_exclude_session_drops_only_the_focal_eid(self):
        assert self._selected_eids('exclude_session') == [
            'sibling-eid', 'same-target-eid', 'other-target-eid']

    def test_exclude_subject_drops_every_session_of_the_focal_subject(self):
        assert self._selected_eids('exclude_subject') == [
            'same-target-eid', 'other-target-eid']

    def test_same_target_keeps_other_subjects_sharing_the_target(self):
        assert self._selected_eids('same_target') == ['same-target-eid']

    def test_unknown_scope_raises_naming_the_known_scopes(self):
        with pytest.raises(ValueError) as excinfo:
            self._selected_eids('exclude_cohort')
        assert 'exclude_cohort' in str(excinfo.value)
        for scope in ('exclude_session', 'exclude_subject', 'same_target'):
            assert scope in str(excinfo.value)

    def test_pool_admitting_nobody_returns_empty(self):
        """Every donor is the focal subject's, so no scope but the loosest
        admits one — and the caller gets an empty pool, not an error."""
        ps = _donorless_session(eid='focal-eid', subject='mouse1')
        pool = {eid: donor for eid, donor in self._donor_pool().items()
                if donor.subject == 'mouse1'}
        assert ps.select_donors(pool, 'exclude_subject') == []


def _donor_pool_for(*sessions):
    """An eid-keyed donor mapping prepared from ``sessions``.

    What the script's first pass hands to ``fit_responses``, built by that
    pass's own link function rather than mirrored here, so the pool these
    fits are scored against cannot drift from the one the pipeline builds.
    """
    from scripts.responses import prepare_donor
    return {ps.eid: prepare_donor(ps) for ps in sessions}


class TestFitResponsesOlsDropone:
    """The drop-one fits `PhotometrySession.fit_responses` runs per cell."""

    def test_a_lone_session_produces_the_whole_column_set(self):
        """No group anywhere: a session, a label table and a donor mapping
        give the output schema, which holds no per-recording significance."""
        from iblnm.config import OLS_PERSESSION_COLUMNS, RESPONSE_EVENTS
        ps = _measured_session(_make_session_for_persession())
        donors = _donor_pool_for(
            _donorless_session(eid='donor-eid', subject='mouse2', seed=1))

        fits = ps.fit_responses(_dropped_terms(), donors)

        assert list(fits.columns) == OLS_PERSESSION_COLUMNS
        assert 'p_value' not in fits.columns
        assert set(fits['event']) == set(RESPONSE_EVENTS)
        # One row per drop-one label per (recording, event); no reference.
        per_event = fits.groupby('event')['predictor'].agg(set)
        assert (per_event == _drop_labels()).all()

    def test_every_dropped_term_carries_its_references_weight(self):
        """Every one of the 12 rows reads a weight: each reference model's
        design names its terms exactly as the drop-one table does, the
        interactions included."""
        ps = _measured_session(_make_session_for_persession())
        fits = ps.fit_responses(_dropped_terms(), {})

        for event in set(fits['event']):
            rows = fits[fits['event'] == event].set_index('predictor')
            assert len(rows) == 12
            assert (rows['n_trials'] == 120).all()
            assert rows['coef'].notna().all()
            assert rows['coef_se'].notna().all()

    def test_rows_carry_each_recordings_own_identity(self):
        """A two-region session stamps each cell with the region it was fitted
        on and that region's entry in the parallel target_NM column."""
        ps = _measured_session(_add_second_recording(
            _make_session_for_persession(eid='eid-0', subject='subj-0')))
        fits = ps.fit_responses(_dropped_terms(), {})

        assert set(fits['eid']) == {'eid-0'}
        assert set(fits['subject']) == {'subj-0'}
        assert dict(fits.groupby('brain_region')['target_NM'].first()) == {
            'VTA-r': 'VTA-DA', 'DR-l': 'DR-5HT'}
        per_cell = fits.groupby(['brain_region', 'event'])['predictor'].agg(set)
        assert (per_cell == _drop_labels()).all()

    def test_no_scorable_cell_yields_an_empty_typed_frame(self):
        """Too few trials to fit anything, so no cell is scorable — the caller
        still gets the named columns rather than a bare empty frame."""
        from iblnm.config import OLS_PERSESSION_COLUMNS
        ps = _measured_session(_make_session_for_persession(n_trials=20))
        fits = ps.fit_responses(_dropped_terms(), {})
        assert list(fits.columns) == OLS_PERSESSION_COLUMNS
        assert fits.empty

    def test_a_degenerate_model_drops_the_whole_cell(self):
        """One unfittable model drops the cell, so it contributes no rows at
        all rather than partial ones. `probabilityLeft` is constant here and
        so collinear with the intercept every model carries."""
        ps = _measured_session(_make_session_for_persession())
        reference = '{response} ~ contrast + probabilityLeft'
        fits = ps.fit_responses(
            {'contrast': (reference, ['contrast']),
             'probabilityLeft': (reference, ['probabilityLeft'])},
            {})
        assert fits.empty


def _measured_session(ps):
    """``ps`` carried to where a fitting method takes over.

    The steps the link function runs before it fits: the trial timings and the
    ``wheel_speed`` control onto the trials table, then every fiber x event
    magnitude measured. No response column is joined on and no mask is
    computed — those belong to the fit, one pair per combination.
    """
    ps.extract_trial_timings()
    _join_wheel_speed(ps)
    ps.extract_response_magnitudes(**_measurement())
    return ps


def _join_wheel_speed(ps, key: str = 'stimulus'):
    """The ``wheel_speed`` control onto the trials table, as `fit_session`
    joins it: the mean absolute wheel velocity over the entry's window."""
    from iblnm.analysis import compute_response_magnitude
    from iblnm.config import RESPONSE_WINDOW, RESPONSES
    entry = RESPONSES[key]
    ps.load_wheel()
    speed = ps.extract_responses(
        {'wheel_speed': ps.wheel_velocity.abs()}, events=[entry['event']],
        window=RESPONSE_WINDOW)['wheel_speed'].sel(event=entry['event'])
    ps.add_trial_columns(pd.Series(
        compute_response_magnitude(speed.values, speed['time'].values,
                                   entry['window']),
        index=speed['trial'].values, name='wheel_speed'))


def _measurement(key: str = 'stimulus') -> dict:
    """The measurement arguments a `config.RESPONSES` entry supplies.

    The three fields `extract_response_magnitudes` takes, spread into the call
    as the script spreads them, so a test names the analysis window rather than
    three loose values.
    """
    from iblnm.config import RESPONSES
    entry = RESPONSES[key]
    return {'window': entry['window'],
            'masking_events': entry['masking_events'],
            'baseline_correct': entry['baseline_correct']}


def _dropped_terms():
    """`config.RESPONSE_DROPPED_TERMS`, the label table every drop-one fit
    takes."""
    from iblnm.config import RESPONSE_DROPPED_TERMS
    return RESPONSE_DROPPED_TERMS


def _drop_labels():
    """The drop-one labels one cell's fit produces a row for."""
    return set(_dropped_terms())


def _coded_cell_frame(ps, region='VTA-r', event='stimOnTrigger_times'):
    """The frame `fit_region_responses` fits one cell on, rebuilt by hand.

    For a test that fits a model independently with statsmodels and compares:
    the trials the mask selects (:func:`_session_for_cell_fit`) coded against
    the fiber's hemisphere, with the cell's magnitudes joined on as
    ``response``.
    """
    from iblnm import task
    hemisphere = dict(zip(ps.brain_region, ps.hemisphere))[region]
    frame = ps.code_predictors(
        task.add_relative_contrast(ps.trials.assign(hemisphere=hemisphere)))
    return frame.join(ps.cell_magnitudes(region, event).rename('response'),
                      on='trial')


def _session_for_cell_fit(region='VTA-r', event='stimOnTrigger_times',
                          **kwargs):
    """A measured session masked to one fiber x event's fittable rows.

    :func:`_measured_session` plus the two steps that name a cell: that
    combination's magnitudes joined on as a column, and the mask computed with
    that column required present. What is left is a session whose ``trials``
    are exactly the rows the cell is fitted on.
    """
    from iblnm.config import MIN_RESPONSE_TIME
    from iblnm.data import response_column

    ps = _measured_session(_make_session_for_persession(**kwargs))
    ps.add_trial_columns(ps.cell_magnitudes(region, event))
    ps.filter_trials(exclude_nogo=True, min_response_time=MIN_RESPONSE_TIME,
                     complete=[response_column(region, event)])
    return ps


def _cell(region='VTA-r', event='stimOnTrigger_times'):
    """The leading `fit_region_responses` arguments naming one fiber x
    event's response model: the fiber, its response column and the event that
    tags the rows, as `fit_responses` passes them."""
    from iblnm.data import response_column
    return region, response_column(region, event), {'event': event}


class TestFitRegionResponses:
    """One fiber x event fitted on the rows the trial mask selects."""

    def test_fit_region_responses_yields_one_row_per_dropped_term_label(self):
        """The cell's whole result and nothing else: the session-level column
        set, one row per drop-one label — the formula's term table, so the
        twelve interaction labels are scored alongside the six mains — and no
        attribute left behind, since the mask rather than a stored frame is
        the state."""
        from iblnm.config import OLS_PERSESSION_COLUMNS
        ps = _session_for_cell_fit()

        rows = ps.fit_region_responses(*_cell(),
                                       _dropped_terms(), {})

        assert list(rows.columns) == OLS_PERSESSION_COLUMNS
        assert set(rows['predictor']) == _drop_labels()
        assert 'contrast:side' in _drop_labels()
        assert set(rows['brain_region']) == {'VTA-r'}
        assert set(rows['event']) == {'stimOnTrigger_times'}
        assert not hasattr(ps, 'response_ols')

    def test_fit_region_responses_fits_every_selected_trial(self):
        """The mask is the whole selection: what it keeps is what is fitted,
        with no complete-case drop of its own inside the fit."""
        ps = _session_for_cell_fit()

        rows = ps.fit_region_responses(*_cell(),
                                       _dropped_terms(), {})

        assert len(ps.trials) == 120
        assert (rows['n_trials'] == len(ps.trials)).all()

    def test_fit_region_responses_fits_the_first_thousand_trials(self):
        """A 1200-trial session is analyzed on its first
        `config.MAX_TRIALS_PERSESSION` trials: the row matches models fitted
        independently on those rows alone."""
        from iblnm.analysis import fit_ols
        from iblnm.config import RESPONSE_MAIN_EFFECTS_FORMULA
        ps = _session_for_cell_fit(n_trials=1200)
        frame = _coded_cell_frame(ps).iloc[:1000]
        mains = RESPONSE_MAIN_EFFECTS_FORMULA.format(response='response')

        row = ps.fit_region_responses(
            *_cell(), _dropped_terms(),
            {}).set_index('predictor').loc['contrast']

        assert len(ps.trials) == 1200
        assert row['n_trials'] == 1000
        assert row['delta_r2'] == pytest.approx(
            fit_ols(mains, frame).rsquared
            - fit_ols(mains.replace('contrast + ', ''), frame).rsquared)

    def test_fit_region_responses_rejects_another_fibers_mask(self):
        """The mask was computed with the first fiber's response required
        present, so the second fiber's trials are not the ones it selects."""
        ps = _add_second_recording(_session_for_cell_fit())

        with pytest.raises(ValueError) as excinfo:
            ps.fit_region_responses(*_cell('DR-l'), _dropped_terms(), {})

        assert 'response_DR-l_stimOnTrigger_times' in str(excinfo.value)

    def test_fit_region_responses_rejects_too_few_selected_trials(self):
        ps = _session_for_cell_fit(n_trials=20)

        with pytest.raises(ValueError) as excinfo:
            ps.fit_region_responses(*_cell(),
                                    _dropped_terms(), {})

        assert '20' in str(excinfo.value)

    def test_fit_region_responses_codes_side_against_its_own_hemisphere(self):
        """Two fibers, same trials and same signal, opposite hemispheres: the
        stimulus that is contralateral to one is ipsilateral to the other, so
        the deviation coding — and the weight it carries — negates."""
        right = _session_for_cell_fit(hemisphere='r')
        left = _session_for_cell_fit(hemisphere='l')

        rows = {
            hemisphere: ps.fit_region_responses(
                *_cell(), _dropped_terms(),
                {}).set_index('predictor')
            for hemisphere, ps in (('r', right), ('l', left))
        }

        assert rows['l'].loc['side', 'coef'] == pytest.approx(
            -rows['r'].loc['side', 'coef'])

    def test_fit_region_responses_scores_against_the_admitted_donors(self):
        """One donor from another subject, so `exclude_subject` admits it and
        every predictor is scored against a null holding that one donor."""
        ps = _session_for_cell_fit(eid='focal-eid', subject='mouse1')
        donors = _donor_pool_for(
            _donorless_session(eid='donor-eid', subject='mouse2', seed=1))

        rows = ps.fit_region_responses(*_cell(),
                                       _dropped_terms(), donors)

        assert (rows['n_donors'] == 1).all()
        assert {len(null) for null in rows['null']} == {1}

    def test_fit_region_responses_counts_only_donors_long_enough(self):
        """Two other-mouse donors, one holding the focal session's 120 trials
        and one holding 80: only the first covers the fitted stretch, so it
        alone is counted and scored against."""
        ps = _session_for_cell_fit(eid='focal-eid', subject='mouse1')
        donors = _donor_pool_for(
            _donorless_session(eid='long-eid', subject='mouse2', seed=1),
            _donorless_session(eid='short-eid', subject='mouse3', seed=2,
                               n_trials=80))

        rows = ps.fit_region_responses(*_cell(),
                                       _dropped_terms(), donors)

        assert (rows['n_donors'] == 1).all()
        assert {len(null) for null in rows['null']} == {1}

    def test_fit_region_responses_keeps_its_fit_with_no_donor_long_enough(
            self):
        ps = _session_for_cell_fit(eid='focal-eid', subject='mouse1')
        donors = _donor_pool_for(
            _donorless_session(eid='short-eid', subject='mouse2', seed=1,
                               n_trials=80))

        rows = ps.fit_region_responses(*_cell(),
                                       _dropped_terms(), donors)

        assert rows['delta_r2'].notna().all()
        assert (rows['n_donors'] == 0).all()
        assert all(null.size == 0 for null in rows['null'])

    def test_fit_region_responses_null_holds_each_donors_swapped_ratio(self):
        """Each `null` entry is the likelihood ratio of the fit with that
        donor's column swapped in, here rebuilt for `contrast` from two
        statsmodels fits per donor: the main-effects model with the donor's
        contrast, over the focal model without contrast."""
        from iblnm.analysis import fit_ols
        from iblnm.config import RESPONSE_MAIN_EFFECTS_FORMULA
        ps = _session_for_cell_fit(eid='focal-eid', subject='mouse1')
        donors = _donor_pool_for(*[
            _donorless_session(eid=f'donor-{i}', subject=f'mouse{i + 2}',
                               seed=i + 1) for i in range(3)])
        frame = _coded_cell_frame(ps)
        mains = RESPONSE_MAIN_EFFECTS_FORMULA.format(response='response')
        rss_reduced = fit_ols(mains.replace('contrast + ', ''), frame).ssr
        expected = [
            len(frame) * np.log(rss_reduced / fit_ols(mains, frame.assign(
                contrast=donor.frame['contrast'].to_numpy()[:len(frame)])).ssr)
            for donor in donors.values()]

        row = ps.fit_region_responses(
            *_cell(), _dropped_terms(),
            donors).set_index('predictor').loc['contrast']

        assert row['null'] == pytest.approx(expected, rel=1e-4)

    def test_fit_region_responses_drops_a_cell_with_a_degenerate_model(self):
        """A rank-deficient main-effects design leaves no rows at all, the
        interaction label's included, though its own two models are fittable.
        `probabilityLeft` is constant here and so collinear with the
        intercept."""
        from iblnm.config import (OLS_PERSESSION_COLUMNS,
                                  RESPONSE_MODEL_FORMULA)
        ps = _session_for_cell_fit()

        rows = ps.fit_region_responses(
            *_cell(),
            {'contrast': ('{response} ~ contrast + probabilityLeft',
                          ['contrast']),
             'contrast:side': (RESPONSE_MODEL_FORMULA, ['contrast:side'])},
            {})

        assert rows.empty
        assert list(rows.columns) == OLS_PERSESSION_COLUMNS

    def test_main_effect_row_is_scored_against_the_main_effects_model(self):
        """`contrast` is the five main effects and the wheel-speed control
        against the same without contrast, each fitted independently here: the
        ΔR², the reference R² and the weight all come from that pair, none from
        the full model."""
        from iblnm.analysis import adjusted_r2, fit_ols
        from iblnm.config import RESPONSE_MAIN_EFFECTS_FORMULA
        ps = _session_for_cell_fit()
        frame = _coded_cell_frame(ps)
        mains = RESPONSE_MAIN_EFFECTS_FORMULA.format(response='response')
        reference = fit_ols(mains, frame)
        reduced = fit_ols(mains.replace('contrast + ', ''), frame)

        row = ps.fit_region_responses(
            *_cell(), _dropped_terms(),
            {}).set_index('predictor').loc['contrast']

        assert row['delta_r2'] == pytest.approx(
            reference.rsquared - reduced.rsquared)
        assert row['r2_reference'] == pytest.approx(reference.rsquared)
        assert row['r2_reference_adj'] == pytest.approx(reference.rsquared_adj)
        assert row['delta_r2_adj'] == pytest.approx(
            adjusted_r2(reference.rsquared, len(frame), 6)
            - adjusted_r2(reduced.rsquared, len(frame), 5))
        assert row['likelihood_ratio'] == pytest.approx(
            len(frame) * np.log(reduced.ssr / reference.ssr))
        assert row['coef'] == pytest.approx(reference.params['contrast'])
        assert row['coef_se'] == pytest.approx(reference.bse['contrast'])

    def test_interaction_row_is_scored_against_the_full_model(self):
        """`contrast:reward` is the 12-term model against the 11 without it."""
        from iblnm.analysis import fit_ols
        from iblnm.config import RESPONSE_MODEL_FORMULA
        ps = _session_for_cell_fit()
        frame = _coded_cell_frame(ps)
        full = RESPONSE_MODEL_FORMULA.format(response='response')
        reference = fit_ols(full, frame)
        reduced = fit_ols(full.replace(' + contrast:reward', ''), frame)

        row = ps.fit_region_responses(
            *_cell(), _dropped_terms(),
            {}).set_index('predictor').loc['contrast:reward']

        assert row['delta_r2'] == pytest.approx(
            reference.rsquared - reduced.rsquared)
        assert row['r2_reference'] == pytest.approx(reference.rsquared)
        assert row['likelihood_ratio'] == pytest.approx(
            len(frame) * np.log(reduced.ssr / reference.ssr))
        assert row['coef'] == pytest.approx(
            reference.params['contrast:reward'])

    def test_likelihood_ratio_ranks_one_references_labels_as_delta_r2(self):
        """Within a session, the labels sharing a reference are ordered the
        same by the likelihood ratio and by ΔR²."""
        from iblnm.config import PERSESSION_REGRESSORS
        ps = _session_for_cell_fit()

        rows = ps.fit_region_responses(*_cell(),
                                       _dropped_terms(), {})

        mains = rows['predictor'].isin(PERSESSION_REGRESSORS)
        for shared in (rows[mains], rows[~mains]):
            assert (shared.sort_values('likelihood_ratio')['predictor'].tolist()
                    == shared.sort_values('delta_r2')['predictor'].tolist())

    def test_each_label_is_scored_against_the_reference_it_names(self):
        """Nothing counts the references: three labels naming three models
        give three rows, each from its own pair."""
        from iblnm.analysis import fit_ols
        ps = _session_for_cell_fit()
        frame = _coded_cell_frame(ps)
        # label -> (reference, reduced), as fitted independently below.
        pairs = {
            'contrast': ('response ~ contrast + reward', 'response ~ reward'),
            'side': ('response ~ contrast + side', 'response ~ contrast'),
            'contrast:side': ('response ~ contrast + side + contrast:side',
                              'response ~ contrast + side'),
        }

        rows = ps.fit_region_responses(
            *_cell(),
            {label: (reference.replace('response', '{response}'), [label])
             for label, (reference, _) in pairs.items()},
            {}).set_index('predictor')

        assert list(rows.index) == list(pairs)
        for label, (reference, reduced) in pairs.items():
            r2_reference = fit_ols(reference, frame).rsquared
            assert rows.loc[label, 'r2_reference'] == pytest.approx(
                r2_reference)
            assert rows.loc[label, 'delta_r2'] == pytest.approx(
                r2_reference - fit_ols(reduced, frame).rsquared)

    def test_each_distinct_formula_is_fitted_once_per_cell(self, monkeypatch):
        """Twelve labels over two references are fourteen models, not
        twenty-four: a reference is fitted once for every label naming it."""
        from iblnm.data import PhotometrySession
        ps = _session_for_cell_fit()
        fitted = []
        real_fit = PhotometrySession.fit_response_model

        def counting_fit(df, formula, *args):
            fitted.append(formula)
            return real_fit(df, formula, *args)

        monkeypatch.setattr(PhotometrySession, 'fit_response_model',
                            staticmethod(counting_fit))
        ps.fit_region_responses(*_cell(),
                                _dropped_terms(), {})

        assert len(fitted) == len(set(fitted)) == 14

    def test_fit_region_responses_fits_any_dependent_with_the_named_engine(
            self):
        """A 0/1 behavioral outcome fitted by the Firth logistic engine, with
        only ``baseline`` taken from two per-recording donors and the rows
        tagged with the caller's identity in place of an event."""
        from iblnm.analysis import SubstitutableLogit
        from iblnm.config import OLS_PERSESSION_COLUMNS
        from iblnm.data import DonorFrame
        ps = _make_session_for_persession(eid='focal-eid', subject='mouse1')
        rng = np.random.default_rng(7)
        n_trials = len(ps.trials)
        ps.add_trial_columns(pd.DataFrame(
            {'accuracy': (ps.trials['feedbackType'] == 1).astype(float).values,
             'baseline': rng.normal(size=n_trials)},
            index=ps.trials['trial'].values))
        ps.filter_trials(complete=['accuracy'])
        donors = {
            (eid, 'VTA-r'): DonorFrame(
                eid, subject, ('VTA-DA',),
                pd.DataFrame({'baseline': rng.normal(size=n_trials)}),
                region='VTA-r')
            for eid, subject in (('donor-a', 'mouse2'), ('donor-b', 'mouse3'))}
        columns = [column for column in OLS_PERSESSION_COLUMNS
                   if column != 'event'] + ['outcome', 'model']

        rows = ps.fit_region_responses(
            'VTA-r', 'accuracy', {'outcome': 'accuracy', 'model': 'baseline'},
            {'baseline': ('{response} ~ C(contrast) + baseline',
                          ['baseline'])},
            donors, engine=SubstitutableLogit, swapped=['baseline'],
            columns=columns)

        assert list(rows.columns) == columns
        row = rows.set_index('predictor').loc['baseline']
        assert (row['outcome'], row['model']) == ('accuracy', 'baseline')
        assert np.isfinite(row['likelihood_ratio'])
        assert len(row['null']) == 2


class TestFitResponses:
    """The loop over this session's fibers and the named events."""

    @property
    def criteria(self):
        from iblnm.config import MIN_RESPONSE_TIME
        return {'exclude_nogo': True, 'min_response_time': MIN_RESPONSE_TIME}

    def test_every_fiber_event_combination_is_fitted_and_tagged(self):
        """Two fibers x two response events, each cell's rows carrying the
        combination they were fitted on."""
        from iblnm.config import RESPONSE_EVENTS
        ps = _measured_session(
            _add_second_recording(_make_session_for_persession()))

        fits = ps.fit_responses(_dropped_terms(), {}, **self.criteria)

        assert set(zip(fits['brain_region'], fits['event'])) == {
            (region, event) for region in ('VTA-r', 'DR-l')
            for event in RESPONSE_EVENTS}

    def test_combination_under_the_trial_floor_is_skipped_silently(self):
        """The second fiber carries no signal on 80 of the 120 trials, so its
        completeness criterion leaves 40 rows — under the floor, so neither of
        its events is fitted and nothing is raised."""
        ps = _measured_session(_add_second_recording(
            _make_session_for_persession(), n_missing=80))

        fits = ps.fit_responses(_dropped_terms(), {}, **self.criteria)

        assert set(fits['brain_region']) == {'VTA-r'}

    def test_the_mask_is_left_where_the_last_combination_put_it(self):
        """Nothing here saves, restores or clears the mask, and nothing is
        stored: the view a caller reads afterwards is the last fiber x event's
        selection — 90 of the 120 trials, the second fiber carrying no signal
        on 30 — which is why the link function re-filters before reading it."""
        from iblnm.config import RESPONSE_EVENTS
        from iblnm.data import response_column
        ps = _measured_session(_add_second_recording(
            _make_session_for_persession(), n_missing=30))

        ps.fit_responses(_dropped_terms(), {}, **self.criteria)

        last = response_column('DR-l', RESPONSE_EVENTS[-1])
        assert len(ps.trials) == 90
        assert ps.trials[last].notna().all()
        assert not hasattr(ps, 'response_ols')


class TestModellingPass:
    """The two sequential passes over the store: donor pool, then fits."""

    def test_passes_only_read_their_own_store_and_share_their_frames(
            self, tmp_path, monkeypatch):
        """Each pass reads each session's own H5 and writes nothing, and within
        a session the frames the fits and the permutation null see are the same
        objects — neither stage re-derives or re-reads what the preparation
        built."""
        from iblnm.data import PhotometrySession
        from scripts.responses import prepare_donor
        group = _persession_group(
            tmp_path, [('eid-0', 'subj-0', 'VTA-r', 'r', 'VTA-DA'),
                       ('eid-1', 'subj-1', 'DR-l', 'l', 'DR-5HT')])

        opened, fitted, permuted = [], [], []
        real_h5_file = h5py.File
        real_fit = PhotometrySession.fit_response_model

        def open_spy(name, mode='r', *args, **kwargs):
            opened.append((str(name), mode))
            return real_h5_file(name, mode, *args, **kwargs)

        def fit_spy(df, *args):
            fitted.append(df)
            return real_fit(df, *args)

        def null_spy(focal_df, donor_dfs, formulas, *args, **kwargs):
            permuted.append(focal_df)
            return {predictor: np.full(len(donor_dfs), 0.01)
                    for predictor in formulas}

        monkeypatch.setattr(PhotometrySession, 'fit_response_model',
                            staticmethod(fit_spy))
        monkeypatch.setattr('iblnm.analysis.permutation_null_likelihood_ratio',
                            null_spy)

        def fit(ps, **kwargs):
            # The measurement sequence the link function runs before it fits;
            # `fit_responses` reads these off the session and loads nothing.
            ps.load_trials()
            ps.extract_trial_timings()
            _join_wheel_speed(ps)
            ps.load_responses('photometry')
            ps.extract_response_magnitudes(**_measurement())
            return ps.fit_responses(**kwargs)

        with patch('iblnm.data.h5py.File', open_spy):
            donors = group.collect_donor_frames(group.process(prepare_donor))
            group.process(fit, dropped_terms=_dropped_terms(), donors=donors)

        assert list(donors) == ['eid-0', 'eid-1']
        # An analysis pass reads the store and leaves it as it found it: every
        # open is read-mode, and no session reaches outside its own file.
        assert {mode for _, mode in opened} == {'r'}
        assert {path for path, _ in opened} == {
            str(tmp_path / 'eid-0.h5'), str(tmp_path / 'eid-1.h5')}
        # Two sessions x two response events, each coded once.
        coded = {id(df) for df in permuted}
        assert len(coded) == 4
        assert coded <= {id(df) for df in fitted}


def _bare_group(rows, h5_dir):
    """Group over ``rows`` with no store behind it.

    For the collection and filtering methods, which read the catalog and the
    per-session returns handed to them and never open a file.
    """
    from iblnm.data import PhotometrySessionGroup
    return PhotometrySessionGroup(_persession_recordings(rows), one=None,
                                  h5_dir=h5_dir)


class TestCollectDonorFrames:
    """The group's assembly of the first pass's returns into a donor pool."""

    _ROWS = [('eid-0', 'subj-0', 'VTA-r', 'r', 'VTA-DA'),
             ('eid-1', 'subj-1', 'DR-l', 'l', 'DR-5HT'),
             ('eid-2', 'subj-2', 'VTA-r', 'r', 'VTA-DA')]

    @staticmethod
    def _returns(rows):
        """One DonorFrame per row, as the first pass's link function returns."""
        from iblnm.data import DonorFrame
        return [DonorFrame(eid, subject, (target_nm,),
                           pd.DataFrame({'eid': [eid]}))
                for eid, subject, _, _, target_nm in rows]

    def test_collect_donor_frames_keys_each_return_by_its_session(
            self, tmp_path):
        group = _bare_group(self._ROWS, tmp_path)

        pool = group.collect_donor_frames(self._returns(self._ROWS))

        assert list(pool) == ['eid-0', 'eid-1', 'eid-2']
        assert [donor.eid for donor in pool.values()] == list(pool)
        assert pool['eid-1'].frame['eid'].iloc[0] == 'eid-1'

    def test_collect_donor_frames_omits_a_session_that_failed(self, tmp_path):
        """`process` converts a raising session to a None return. It is left out
        of the pool rather than stored as a null donor, and the sessions after
        it keep their own eids."""
        group = _bare_group(self._ROWS, tmp_path)
        returns = self._returns(self._ROWS)
        returns[1] = None

        pool = group.collect_donor_frames(returns)

        assert list(pool) == ['eid-0', 'eid-2']
        assert pool['eid-2'].frame['eid'].iloc[0] == 'eid-2'

    def test_collect_donor_frames_keys_per_recording_returns_by_recording(
            self, tmp_path):
        """A session returning a list contributes one donor per recording,
        each keyed by its session and region; a lone frame stays eid-keyed."""
        from iblnm.data import DonorFrame
        rows = [('eid-a', 'subj-0', 'VTA-r', 'r', 'VTA-DA'),
                ('eid-b', 'subj-1', 'DR-l', 'l', 'DR-5HT')]
        group = _bare_group(rows, tmp_path)
        frame = pd.DataFrame({'baseline': [0.0]})
        per_recording = [DonorFrame('eid-a', 'subj-0', ('VTA-DA',), frame,
                                    region='VTA-r'),
                         DonorFrame('eid-a', 'subj-0', ('DR-5HT',), frame,
                                    region='DR-l')]

        pool = group.collect_donor_frames(
            [per_recording, DonorFrame('eid-b', 'subj-1', ('DR-5HT',), frame)])

        assert list(pool) == [('eid-a', 'VTA-r'), ('eid-a', 'DR-l'), 'eid-b']
        assert pool[('eid-a', 'DR-l')].target_NM == ('DR-5HT',)


def _session_fit(eid, subject, deltas, null=None, n_donors=1000,
                 event='feedback_times', target_nm='VTA-DA', region='VTA'):
    """One session's `fit_responses` return: a row per dropped predictor.

    ``deltas`` maps predictor to its observed ΔR², and the likelihood ratio
    is a hundred times that; every row carries the same ``null`` vector of
    swapped likelihood ratios.
    """
    null = np.full(4, 1.0) if null is None else null
    return pd.DataFrame([
        {'eid': eid, 'subject': subject, 'target_NM': target_nm,
         'brain_region': region, 'event': event, 'predictor': predictor,
         'n_trials': 100, 'r2_reference': 0.3, 'r2_reference_adj': 0.28,
         'delta_r2': delta_r2, 'delta_r2_adj': delta_r2 - 0.001,
         'likelihood_ratio': 100 * delta_r2,
         'null': null, 'coef': 0.5, 'coef_se': 0.1, 'n_donors': n_donors}
        for predictor, delta_r2 in deltas.items()
    ])


class TestCollectFits:
    """The group's assembly of the fitting pass's per-session returns."""

    def _fits(self):
        """Two sessions of one mouse and one of another, same cell."""
        return [_session_fit('e1', 'm1', {'contrast': 0.10, 'reward': 0.02}),
                _session_fit('e2', 'm1', {'contrast': 0.06, 'reward': 0.01}),
                _session_fit('e3', 'm2', {'contrast': 0.20, 'reward': 0.03})]

    def test_collect_fits_returns_the_full_persession_schema(self, tmp_path):
        """The concatenated frame carries `config.OLS_PERSESSION_COLUMNS` in
        order, one row per session x predictor, with no per-recording
        significance."""
        from iblnm.config import OLS_PERSESSION_COLUMNS
        group = _bare_group([('e1', 'm1', 'VTA', 'r', 'VTA-DA'),
                             ('e2', 'm1', 'VTA', 'r', 'VTA-DA'),
                             ('e3', 'm2', 'VTA', 'r', 'VTA-DA')], tmp_path)

        ols = group.collect_fits(self._fits())

        assert list(ols.columns) == OLS_PERSESSION_COLUMNS
        assert len(ols) == 6
        assert 'p_value' not in ols.columns

    def test_collect_fits_returns_the_named_columns(self, tmp_path):
        """A causal pass tags its rows by outcome and model rather than by
        event, and names that column set."""
        from iblnm.config import OLS_PERSESSION_COLUMNS
        group = _bare_group([('e1', 'm1', 'VTA', 'r', 'VTA-DA')], tmp_path)
        columns = [column for column in OLS_PERSESSION_COLUMNS
                   if column != 'event'] + ['outcome', 'model']
        fits = [_session_fit('e1', 'm1', {'baseline': 0.1})
                .drop(columns='event').assign(outcome='accuracy',
                                              model='baseline')]

        ols = group.collect_fits(fits, columns=columns)

        assert list(ols.columns) == columns
        assert ols['outcome'].tolist() == ['accuracy']


class TestRecordingFilter:
    """The group's narrowing of a saved frame to its filtered recordings."""

    _ROWS = [('eid-0', 'subj-0', 'VTA', 'r', 'VTA-DA'),
             ('eid-0', 'subj-0', 'DR', 'l', 'DR-5HT'),
             ('eid-1', 'subj-1', 'VTA', 'r', 'VTA-DA')]

    def test_recording_filter_drops_rows_outside_the_recordings(self,
                                                                tmp_path):
        """A frame keyed by eid alone keeps the rows whose session survived the
        group's filters and loses the rest."""
        group = _bare_group(self._ROWS, tmp_path)
        group.filter_sessions(session_types=False, exclude_subjects=False,
                              exclude_eids=('eid-1',), qc_blockers=False,
                              targetnms=False, photometry_qc=False,
                              min_performance=False, required_contrasts=False)
        frame = pd.DataFrame({'eid': ['eid-0', 'eid-1', 'eid-2'],
                              'value': [1.0, 2.0, 3.0]})

        narrowed = group.filter_to_recordings(frame)

        assert list(narrowed['eid']) == ['eid-0']
        assert list(narrowed['value']) == [1.0]

    def test_recording_filter_drops_a_region_its_session_kept(self, tmp_path):
        """A frame keyed by (eid, brain_region) narrows at that grain: the
        target filter cuts recordings rather than sessions, so eid-0's DR row
        goes while its VTA row stays."""
        group = _bare_group(self._ROWS, tmp_path)
        group.filter_sessions(session_types=False, exclude_subjects=False,
                              exclude_eids=False, qc_blockers=False,
                              targetnms=('VTA-DA',), photometry_qc=False,
                              min_performance=False, required_contrasts=False)
        frame = pd.DataFrame({'eid': ['eid-0', 'eid-0', 'eid-1'],
                              'brain_region': ['VTA', 'DR', 'VTA'],
                              'value': [1.0, 2.0, 3.0]})

        narrowed = group.filter_to_recordings(frame)

        assert list(zip(narrowed['eid'], narrowed['brain_region'])) == [
            ('eid-0', 'VTA'), ('eid-1', 'VTA')]

    def test_recording_filter_leaves_an_unkeyed_frame_whole(self, tmp_path):
        """The per-mouse table carries neither identifier. It is returned as it
        came rather than emptied for matching nothing."""
        group = _bare_group(self._ROWS, tmp_path)
        group.filter_sessions(session_types=False, exclude_subjects=False,
                              exclude_eids=('eid-1',), qc_blockers=False,
                              targetnms=False, photometry_qc=False,
                              min_performance=False, required_contrasts=False)
        frame = pd.DataFrame({'subject': ['subj-0', 'subj-1'],
                              'p_value': [0.01, 0.5]})

        narrowed = group.filter_to_recordings(frame)

        pd.testing.assert_frame_equal(narrowed, frame)


# =============================================================================
# CCA Tests
# =============================================================================


def _make_group_with_response_features(n_per_target=5, n_features=8, seed=42):
    """Create a PhotometrySessionGroup with synthetic response_features.

    3 subjects, 2 target_NMs (VTA-DA, DR-5HT), n_per_target recordings each.
    """
    from iblnm.data import PhotometrySessionGroup

    rng = np.random.default_rng(seed)
    target_nms = ['VTA-DA', 'DR-5HT']
    subjects = ['s0', 's1', 's2']

    rec_rows = []
    feature_rows = {}
    for tnm in target_nms:
        for i in range(n_per_target):
            subj = subjects[i % len(subjects)]
            eid = f'eid-{subj}-{tnm}-{i}'
            rec_rows.append({
                'eid': eid,
                'subject': subj,
                'brain_region': tnm.split('-')[0],
                'hemisphere': 'r',
                'target_NM': tnm,
                'NM': tnm.split('-')[1],
                'session_type': 'biased',
                'start_time': '2024-01-01T10:00:00',
                'number': 1,
                'task_protocol': 'biased_protocol',
            })
            feature_rows[(eid, tnm)] = rng.standard_normal(n_features)

    recs = pd.DataFrame(rec_rows)
    group = PhotometrySessionGroup(recs, one=MagicMock())

    index = pd.MultiIndex.from_tuples(feature_rows.keys(),
                                       names=['eid', 'target_NM'])
    cols = [f'feat_{i}' for i in range(n_features)]
    group.response_features = pd.DataFrame(
        list(feature_rows.values()), index=index, columns=cols,
    )
    return group


def _make_mock_performance(group, seed=0):
    """Create a mock performance DataFrame matching the eids in group."""
    rng = np.random.default_rng(seed)
    eids = group.response_features.index.get_level_values('eid').unique()
    return pd.DataFrame({
        'eid': eids,
        'psych_50_threshold': rng.uniform(10, 50, len(eids)),
        'psych_50_bias': rng.uniform(-20, 20, len(eids)),
        'psych_50_lapse_left': rng.uniform(0, 0.2, len(eids)),
        'psych_50_lapse_right': rng.uniform(0, 0.2, len(eids)),
        'bias_shift': rng.uniform(-10, 10, len(eids)),
    })


class TestGetPsychometricFeatures:

    def test_returns_aligned_dataframe(self):
        """Output index should match response_features index."""
        import tempfile
        group = _make_group_with_response_features()
        perf = _make_mock_performance(group)
        with tempfile.NamedTemporaryFile(suffix='.pqt', delete=False) as f:
            perf.to_parquet(f.name)
            result = group.get_psychometric_features(performance_path=f.name)
        assert list(result.index) == list(group.response_features.index)

    def test_default_params(self):
        """Default params should be psych_50 threshold, bias, lapse_left, lapse_right."""
        import tempfile
        group = _make_group_with_response_features()
        perf = _make_mock_performance(group)
        with tempfile.NamedTemporaryFile(suffix='.pqt', delete=False) as f:
            perf.to_parquet(f.name)
            result = group.get_psychometric_features(performance_path=f.name)
        assert set(result.columns) == {
            'psych_50_threshold', 'psych_50_bias',
            'psych_50_lapse_contra', 'psych_50_lapse_ipsi',
        }

    def test_custom_params(self):
        import tempfile
        group = _make_group_with_response_features()
        perf = _make_mock_performance(group)
        with tempfile.NamedTemporaryFile(suffix='.pqt', delete=False) as f:
            perf.to_parquet(f.name)
            result = group.get_psychometric_features(
                performance_path=f.name,
                params=['psych_50_threshold', 'bias_shift'],
            )
        assert set(result.columns) == {'psych_50_threshold', 'bias_shift'}

    def test_stored_as_attribute(self):
        import tempfile
        group = _make_group_with_response_features()
        perf = _make_mock_performance(group)
        with tempfile.NamedTemporaryFile(suffix='.pqt', delete=False) as f:
            perf.to_parquet(f.name)
            group.get_psychometric_features(performance_path=f.name)
        assert group.psychometric_features is not None

    def test_values_match_performance_data(self):
        """Merged values should match the source performance data."""
        import tempfile
        group = _make_group_with_response_features()
        perf = _make_mock_performance(group)
        with tempfile.NamedTemporaryFile(suffix='.pqt', delete=False) as f:
            perf.to_parquet(f.name)
            result = group.get_psychometric_features(performance_path=f.name)
        # Check first recording's threshold matches
        first_eid = result.index.get_level_values('eid')[0]
        expected = perf.loc[perf['eid'] == first_eid, 'psych_50_threshold'].iloc[0]
        actual = result.iloc[0]['psych_50_threshold']
        assert np.isclose(actual, expected)

    def test_uses_preloaded_performance(self):
        """When self.performance is already set, no path is needed."""
        group = _make_group_with_response_features()
        perf = _make_mock_performance(group)
        group.performance = perf
        result = group.get_psychometric_features()
        assert list(result.index) == list(group.response_features.index)
        first_eid = result.index.get_level_values('eid')[0]
        expected = perf.loc[perf['eid'] == first_eid, 'psych_50_threshold'].iloc[0]
        assert np.isclose(result.iloc[0]['psych_50_threshold'], expected)

    def test_lateralizes_bias_and_lapse(self):
        """Bias and lapse terms should be converted to contra/ipsi frame."""
        from iblnm.data import PhotometrySessionGroup

        # Two recordings: one left hemisphere, one right hemisphere
        # with known bias and lapse values
        recs = pd.DataFrame([
            {'eid': 'e0', 'subject': 's0', 'brain_region': 'VTA',
             'hemisphere': 'l', 'target_NM': 'VTA-DA', 'NM': 'DA',
             'session_type': 'biased', 'start_time': '2024-01-01T10:00:00',
             'number': 1, 'task_protocol': 'biased'},
            {'eid': 'e1', 'subject': 's1', 'brain_region': 'DR',
             'hemisphere': 'r', 'target_NM': 'DR-5HT', 'NM': '5HT',
             'session_type': 'biased', 'start_time': '2024-01-01T10:00:00',
             'number': 1, 'task_protocol': 'biased'},
        ])
        group = PhotometrySessionGroup(recs, one=MagicMock())

        index = pd.MultiIndex.from_tuples(
            [('e0', 'VTA-DA'), ('e1', 'DR-5HT')],
            names=['eid', 'target_NM'],
        )
        group.response_features = pd.DataFrame(
            np.ones((2, 3)), index=index, columns=['f0', 'f1', 'f2'])

        perf = pd.DataFrame({
            'eid': ['e0', 'e1'],
            'psych_50_threshold': [20.0, 30.0],
            'psych_50_bias': [10.0, 10.0],
            'psych_50_lapse_left': [0.05, 0.10],
            'psych_50_lapse_right': [0.15, 0.20],
        })
        group.performance = perf
        result = group.get_psychometric_features()

        # Column names should be lateralized
        assert 'psych_50_lapse_contra' in result.columns
        assert 'psych_50_lapse_ipsi' in result.columns
        assert 'psych_50_lapse_left' not in result.columns

        # Threshold unchanged for both
        assert result.loc[('e0', 'VTA-DA'), 'psych_50_threshold'] == 20.0
        assert result.loc[('e1', 'DR-5HT'), 'psych_50_threshold'] == 30.0

        # Bias: left hemi uses hemi_sign=1 (no flip), right hemi uses -1 (flip)
        assert result.loc[('e0', 'VTA-DA'), 'psych_50_bias'] == 10.0   # left hemi, no flip
        assert result.loc[('e1', 'DR-5HT'), 'psych_50_bias'] == -10.0  # right hemi, flipped

        # Lapse: left hemi contra=right, right hemi contra=left
        assert result.loc[('e0', 'VTA-DA'), 'psych_50_lapse_contra'] == 0.15  # was lapse_right
        assert result.loc[('e0', 'VTA-DA'), 'psych_50_lapse_ipsi'] == 0.05    # was lapse_left
        assert result.loc[('e1', 'DR-5HT'), 'psych_50_lapse_contra'] == 0.10  # was lapse_left
        assert result.loc[('e1', 'DR-5HT'), 'psych_50_lapse_ipsi'] == 0.20    # was lapse_right


class TestGroupFitCCA:

    def test_returns_cca_result(self):
        from iblnm.analysis import CCAResult
        import tempfile
        group = _make_group_with_response_features()
        perf = _make_mock_performance(group)
        with tempfile.NamedTemporaryFile(suffix='.pqt', delete=False) as f:
            perf.to_parquet(f.name)
            group.get_psychometric_features(performance_path=f.name)
        result = group.fit_cca(n_permutations=0)
        assert isinstance(result, CCAResult)

    def test_stored_as_attribute(self):
        import tempfile
        group = _make_group_with_response_features()
        perf = _make_mock_performance(group)
        with tempfile.NamedTemporaryFile(suffix='.pqt', delete=False) as f:
            perf.to_parquet(f.name)
            group.get_psychometric_features(performance_path=f.name)
        group.fit_cca(n_permutations=0)
        assert group.cca_result is not None

    def test_session_labels_from_eid(self):
        """fit_cca should pass eid as session_labels for permutation."""
        import tempfile
        group = _make_group_with_response_features()
        perf = _make_mock_performance(group)
        with tempfile.NamedTemporaryFile(suffix='.pqt', delete=False) as f:
            perf.to_parquet(f.name)
            group.get_psychometric_features(performance_path=f.name)
        result = group.fit_cca(n_permutations=50, seed=0)
        assert result.p_values is not None


# =============================================================================
# GLM Response Features Tests
# =============================================================================


class TestGetGLMResponseFeatures:
    # Percent-unit fixture: the persession model codes contrast with log2, which
    # requires nonzero contrasts >= 1 (see ``_make_group_for_response_lmm``).

    @staticmethod
    def _formula():
        from iblnm.config import RESPONSE_MODEL_FORMULA
        return RESPONSE_MODEL_FORMULA

    def test_returns_persession_coefficient_columns(self):
        """Columns are the persession model's coefficient names."""
        group, magnitudes = _make_group_for_response_lmm()
        result = group.get_persession_ols_features(magnitudes, 
            self._formula(), event_name='stimOnTrigger_times')
        assert isinstance(result, pd.DataFrame)
        for col in ('Intercept', 'contrast', 'side', 'reward', 'choice_side',
                    'log_reaction_time', 'contrast:side'):
            assert col in result.columns

    def test_stored_as_attribute(self):
        """Result is stored as self.persession_ols_features."""
        group, magnitudes = _make_group_for_response_lmm()
        group.get_persession_ols_features(magnitudes, self._formula(), event_name='stimOnTrigger_times')
        assert group.persession_ols_features is not None
        assert len(group.persession_ols_features) > 0

    def test_index_structure(self):
        """Index has (eid, target_NM, fiber_idx) levels."""
        group, magnitudes = _make_group_for_response_lmm()
        result = group.get_persession_ols_features(magnitudes, 
            self._formula(), event_name='stimOnTrigger_times')
        assert result.index.names == ['eid', 'target_NM', 'fiber_idx']

    def test_weight_by_se(self):
        """With weight_by_se=True, values are t-statistics (coef / SE)."""
        group, magnitudes = _make_group_for_response_lmm()
        coefs = group.get_persession_ols_features(magnitudes, 
            self._formula(), event_name='stimOnTrigger_times', weight_by_se=False)
        group2, magnitudes2 = _make_group_for_response_lmm()
        tstats = group2.get_persession_ols_features(magnitudes2, 
            self._formula(), event_name='stimOnTrigger_times', weight_by_se=True)
        assert not np.allclose(coefs.values, tstats.values)

    def test_one_row_per_recording(self):
        """Each scorable recording (eid × brain_region) produces one row."""
        group, magnitudes = _make_group_for_response_lmm()
        result = group.get_persession_ols_features(magnitudes, 
            self._formula(), event_name='stimOnTrigger_times')
        # fixture has 6 recordings (3 subjects × 2 targets)
        assert len(result) == 6

    def test_persession_coefficient_count(self):
        """Output has 14 columns (5 mains + the wheel-speed control + 7
        interactions + intercept)."""
        group, magnitudes = _make_group_for_response_lmm()
        result = group.get_persession_ols_features(magnitudes,
            self._formula(), event_name='stimOnTrigger_times')
        assert result.shape[1] == 14


class TestGLMFeaturesCCA:

    def test_cca_with_glm_features(self):
        """fit_cca works with persession_ols_features as X input."""
        import tempfile
        from iblnm.config import RESPONSE_MODEL_FORMULA
        group, magnitudes = _make_group_for_response_lmm()
        group.get_persession_ols_features(magnitudes, 
            RESPONSE_MODEL_FORMULA, event_name='stimOnTrigger_times')
        group.response_features = group.persession_ols_features
        perf = _make_mock_performance(group)
        with tempfile.NamedTemporaryFile(suffix='.pqt', delete=False) as f:
            perf.to_parquet(f.name)
            group.get_psychometric_features(performance_path=f.name)
        result = group.fit_cca(n_permutations=0)
        assert result.x_weights.shape[1] > 0
        assert 'contrast' in result.x_weights.index


# =============================================================================
# Per-Cohort CCA Tests
# =============================================================================


def _make_group_for_cohort_cca(n_per_cohort=None, seed=42):
    """Create a group with pre-populated glm and psychometric features.

    Parameters
    ----------
    n_per_cohort : dict, optional
        Mapping target_NM → number of recordings.
        Default: {'VTA-DA': 50, 'DR-5HT': 50}.
    seed : int
    """
    from iblnm.data import PhotometrySessionGroup

    if n_per_cohort is None:
        n_per_cohort = {'VTA-DA': 50, 'DR-5HT': 50}

    rng = np.random.default_rng(seed)
    subjects = ['s0', 's1', 's2', 's3', 's4']
    glm_cols = [
        'intercept', 'contrast', 'side', 'reward',
        'contrast:side', 'contrast:reward', 'side:reward',
    ]
    psych_cols = [
        'psych_50_threshold', 'psych_50_bias',
        'psych_50_lapse_contra', 'psych_50_lapse_ipsi',
    ]

    rec_rows = []
    glm_rows = {}
    psych_rows = {}

    for tnm, n in n_per_cohort.items():
        for i in range(n):
            subj = subjects[i % len(subjects)]
            eid = f'eid-{subj}-{tnm}-{i}'
            rec_rows.append({
                'eid': eid,
                'subject': subj,
                'brain_region': tnm.split('-')[0],
                'hemisphere': 'r',
                'target_NM': tnm,
                'NM': tnm.split('-')[1],
                'session_type': 'biased',
                'start_time': '2024-01-01T10:00:00',
                'number': 1,
                'task_protocol': 'biased_protocol',
            })
            key = (eid, tnm, 0)
            glm_rows[key] = rng.standard_normal(len(glm_cols))
            psych_rows[key] = rng.uniform(0, 1, len(psych_cols))

    recs = pd.DataFrame(rec_rows)
    group = PhotometrySessionGroup(recs, one=MagicMock())

    glm_index = pd.MultiIndex.from_tuples(
        glm_rows.keys(), names=['eid', 'target_NM', 'fiber_idx'])
    group.persession_ols_features = pd.DataFrame(
        list(glm_rows.values()), index=glm_index, columns=glm_cols)

    psych_index = pd.MultiIndex.from_tuples(
        psych_rows.keys(), names=['eid', 'target_NM', 'fiber_idx'])
    group.psychometric_features = pd.DataFrame(
        list(psych_rows.values()), index=psych_index, columns=psych_cols)

    return group


class TestGroupFitCohortCCA:

    def test_returns_dict_of_cca_results(self):
        from iblnm.analysis import CCAResult
        group = _make_group_for_cohort_cca()
        results = group.fit_cohort_cca(n_permutations=0)
        assert isinstance(results, dict)
        for v in results.values():
            assert isinstance(v, CCAResult)

    def test_one_result_per_target_nm(self):
        group = _make_group_for_cohort_cca()
        results = group.fit_cohort_cca(n_permutations=0)
        assert set(results.keys()) == {'VTA-DA', 'DR-5HT'}

    def test_stores_standardized_data(self):
        group = _make_group_for_cohort_cca()
        group.fit_cohort_cca(n_permutations=0)
        assert group.cohort_cca_data is not None
        for X_z, Y_z in group.cohort_cca_data.values():
            np.testing.assert_allclose(X_z.mean(axis=0), 0, atol=0.01)

    def test_excludes_intercept_by_default(self):
        group = _make_group_for_cohort_cca()
        group.fit_cohort_cca(n_permutations=0)
        for result in group.cohort_cca_results.values():
            assert 'intercept' not in result.x_weights.index

    def test_skips_small_cohort(self):
        group = _make_group_for_cohort_cca(
            n_per_cohort={'VTA-DA': 50, 'DR-5HT': 5})
        results = group.fit_cohort_cca(n_permutations=0, min_recordings=10)
        assert 'VTA-DA' in results
        assert 'DR-5HT' not in results

    def test_feature_cols_subsets_neural_features(self):
        """feature_cols restricts X to the named columns; weights index matches."""
        feature_cols = ['contrast', 'side', 'reward',
                        'contrast:side', 'contrast:reward']
        group = _make_group_for_cohort_cca()
        results = group.fit_cohort_cca(n_permutations=0, feature_cols=feature_cols)
        for result in results.values():
            assert list(result.x_weights.index) == feature_cols


class TestGroupCrossProjectCCA:

    def test_diagonal_matches_within(self):
        group = _make_group_for_cohort_cca()
        group.fit_cohort_cca(n_permutations=0)
        cp = group.cross_project_cca()
        for cohort, result in group.cohort_cca_results.items():
            row = cp[(cp['data_cohort'] == cohort) &
                     (cp['weight_cohort'] == cohort)]
            np.testing.assert_allclose(
                row['correlation'].iloc[0], result.correlations[0], atol=0.05)

    def test_all_pairs(self):
        group = _make_group_for_cohort_cca()
        group.fit_cohort_cca(n_permutations=0)
        cp = group.cross_project_cca()
        n = len(group.cohort_cca_results)
        assert len(cp) == n ** 2

    def test_subset(self):
        group = _make_group_for_cohort_cca()
        group.fit_cohort_cca(n_permutations=0)
        cp = group.cross_project_cca(cohorts=['VTA-DA'])
        assert len(cp) == 1

    def test_stores_result(self):
        group = _make_group_for_cohort_cca()
        group.fit_cohort_cca(n_permutations=0)
        group.cross_project_cca()
        assert group.cohort_cca_cross_projections is not None


class TestGroupCompareCCAWeights:

    def test_self_cosine_one(self):
        group = _make_group_for_cohort_cca()
        group.fit_cohort_cca(n_permutations=0)
        ws = group.compare_cca_weights()
        for cohort in group.cohort_cca_results:
            row = ws[(ws['cohort_a'] == cohort) &
                     (ws['cohort_b'] == cohort)]
            np.testing.assert_allclose(
                abs(row['neural_cosine'].iloc[0]), 1.0, atol=0.01)

    def test_symmetric(self):
        group = _make_group_for_cohort_cca()
        group.fit_cohort_cca(n_permutations=0)
        ws = group.compare_cca_weights()
        ab = ws[(ws['cohort_a'] == 'VTA-DA') &
                (ws['cohort_b'] == 'DR-5HT')]
        ba = ws[(ws['cohort_a'] == 'DR-5HT') &
                (ws['cohort_b'] == 'VTA-DA')]
        np.testing.assert_allclose(
            ab['neural_cosine'].iloc[0], ba['neural_cosine'].iloc[0],
            atol=1e-10)

    def test_stores_result(self):
        group = _make_group_for_cohort_cca()
        group.fit_cohort_cca(n_permutations=0)
        group.compare_cca_weights()
        assert group.cohort_cca_weight_similarities is not None


# =============================================================================
# PhotometrySessionGroup.session_permutation_test Tests
# =============================================================================

def _make_perm_group(trial_data, target_nm='VTA-DA'):
    """Build a synthetic group of single-region recordings, one per eid.

    Parameters
    ----------
    trial_data : dict[str, dict]
        Maps eid -> column dict of synthetic arrays for that unit. The keys
        become PS attribute names when paired with ``_attr_prep``.
    target_nm : str
        Shared ``target_NM`` for all recordings (one donor pool).

    Returns
    -------
    PhotometrySessionGroup
        Built directly from session rows; ``session_permutation_test``
        constructs each unit's PS inline (no H5/network), and ``_attr_prep``
        supplies its data.
    """
    from iblnm.data import PhotometrySessionGroup

    rows = [{
        'eid': eid, 'subject': f'subj-{i}', 'brain_region': 'VTA',
        'hemisphere': 'l', 'target_NM': target_nm, 'NM': 'DA',
        'session_type': 'biased', 'start_time': '2024-01-01T10:00:00',
        'number': 1, 'task_protocol': 'biased_protocol',
    } for i, eid in enumerate(trial_data)]
    return PhotometrySessionGroup(pd.DataFrame(rows), one=MagicMock())


def _attr_prep(trial_data):
    """Build a ``prep_fn`` that attaches each eid's arrays as PS attributes.

    Keys absent from a unit's dict are left unset, so resolving a
    ``fixed_var``/``swapped_var`` naming them raises (the failure path).
    """
    def prep(ps):
        for name, values in trial_data[ps.eid].items():
            setattr(ps, name, np.asarray(values))
        return ps
    return prep


class TestSessionPermutationTest:
    """Tests for PhotometrySessionGroup.session_permutation_test."""

    def test_observed_matches_hand_computation(self):
        rng = np.random.default_rng(0)
        trial_data = {
            f'eid-{i}': {'rt': rng.random(10), 'signal': rng.random(10)}
            for i in range(3)
        }
        group = _make_perm_group(trial_data)
        result = group.session_permutation_test(
            _attr_prep(trial_data),
            lambda a, b: {'corr': np.corrcoef(a, b)[0, 1]},
            fixed_var=['rt'], swapped_var=['signal'],
            statistic_key='corr', n_iter=10,
        )
        row = result[result['eid'] == 'eid-0'].iloc[0]
        expected = np.corrcoef(trial_data['eid-0']['rt'],
                               trial_data['eid-0']['signal'])[0, 1]
        assert row['observed_corr'] == pytest.approx(expected)

    def test_null_uses_common_min_length(self):
        trial_data = {
            'eid-0': {'rt': np.arange(10), 'signal': np.arange(10)},
            'eid-1': {'rt': np.arange(6), 'signal': np.arange(6)},
        }
        group = _make_perm_group(trial_data)
        result = group.session_permutation_test(
            _attr_prep(trial_data),
            lambda *arrays: {'len': len(arrays[0])},
            fixed_var=['rt'], swapped_var=['signal'],
            statistic_key='len', n_iter=20,
        )
        row = result[result['eid'] == 'eid-0'].iloc[0]
        # target has 10 trials, only donor (eid-1) has 6 → min length 6
        assert np.all(row['null_len'] == 6)

    def test_null_has_n_iter_length(self):
        rng = np.random.default_rng(0)
        trial_data = {
            f'eid-{i}': {'rt': rng.random(8), 'signal': rng.random(8)}
            for i in range(3)
        }
        group = _make_perm_group(trial_data)
        result = group.session_permutation_test(
            _attr_prep(trial_data),
            lambda a, b: {'corr': np.corrcoef(a, b)[0, 1]},
            fixed_var=['rt'], swapped_var=['signal'],
            statistic_key='corr', n_iter=37,
        )
        assert all(len(null) == 37 for null in result['null_corr'])

    def test_reproducible_with_seed(self):
        # each unit's signal is a constant marker = its index, so the null
        # sequence is the sequence of drawn donor markers
        trial_data = {
            f'eid-{i}': {'rt': np.zeros(5), 'signal': np.full(5, i)}
            for i in range(3)
        }
        kwargs = dict(fixed_var=['rt'], swapped_var=['signal'],
                      statistic_key='marker', n_iter=50)
        group = _make_perm_group(trial_data)
        prep, stat = _attr_prep(trial_data), lambda a, b: {'marker': b[0]}
        def target_null(result):
            return result[result['eid'] == 'eid-0'].iloc[0]['null_marker']

        null_a = group.session_permutation_test(prep, stat, seed=42, **kwargs)
        null_b = group.session_permutation_test(prep, stat, seed=42, **kwargs)
        null_c = group.session_permutation_test(prep, stat, seed=7, **kwargs)
        assert np.array_equal(target_null(null_a), target_null(null_b))
        assert not np.array_equal(target_null(null_a), target_null(null_c))

    def test_donor_never_self(self):
        # 2-unit pool: the only valid donor for eid-0 is eid-1
        trial_data = {
            'eid-0': {'rt': np.zeros(5), 'signal': np.zeros(5)},
            'eid-1': {'rt': np.zeros(5), 'signal': np.ones(5)},
        }
        group = _make_perm_group(trial_data)
        result = group.session_permutation_test(
            _attr_prep(trial_data),
            lambda a, b: {'marker': b[0]},
            fixed_var=['rt'], swapped_var=['signal'],
            statistic_key='marker', n_iter=30,
        )
        row = result[result['eid'] == 'eid-0'].iloc[0]
        # self (eid-0) marker is 0; donor (eid-1) marker is 1
        assert np.all(row['null_marker'] == 1)

    def test_p_value_matches_helper(self):
        from iblnm.analysis import permutation_pvalue
        rng = np.random.default_rng(0)
        trial_data = {
            f'eid-{i}': {'rt': rng.random(8), 'signal': rng.random(8)}
            for i in range(3)
        }
        group = _make_perm_group(trial_data)
        result = group.session_permutation_test(
            _attr_prep(trial_data),
            lambda a, b: {'corr': np.corrcoef(a, b)[0, 1]},
            fixed_var=['rt'], swapped_var=['signal'],
            statistic_key='corr', n_iter=40, alternative='greater',
        )
        row = result[result['eid'] == 'eid-0'].iloc[0]
        assert row['p_value'] == pytest.approx(
            permutation_pvalue(row['observed_corr'], row['null_corr'], 'greater'))

    def test_extractor_error_yields_nan_row(self):
        trial_data = {
            'eid-0': {'rt': np.arange(6), 'signal': np.arange(6)},
            'eid-1': {'rt': np.arange(6), 'signal': np.arange(6)},
            'eid-2': {'signal': np.arange(6)},  # no 'rt' → fixed resolve fails
        }
        group = _make_perm_group(trial_data)
        result = group.session_permutation_test(
            _attr_prep(trial_data),
            lambda a, b: {'corr': np.corrcoef(a, b)[0, 1]},
            fixed_var=['rt'], swapped_var=['signal'],
            statistic_key='corr', n_iter=10,
        )
        assert len(result) == 3
        bad = result[result['eid'] == 'eid-2'].iloc[0]
        # failed unit: p_value NaN and the observed/null columns filled NaN
        assert np.isnan(bad['p_value'])
        assert pd.isna(bad['observed_corr']) and pd.isna(bad['null_corr'])
        good = result[result['eid'] == 'eid-0'].iloc[0]
        assert not np.isnan(good['observed_corr'])

    def test_error_column_reports_failing_stage(self):
        trial_data = {
            f'eid-{i}': {'rt': np.arange(6), 'signal': np.arange(6)}
            for i in range(3)
        }
        group = _make_perm_group(trial_data)

        def prep(ps):
            if ps.eid == 'eid-2':
                raise RuntimeError("boom")
            for name, values in trial_data[ps.eid].items():
                setattr(ps, name, np.asarray(values))
            return ps

        result = group.session_permutation_test(
            prep,
            lambda a, b: {'corr': np.corrcoef(a, b)[0, 1]},
            fixed_var=['rt'], swapped_var=['signal'],
            statistic_key='corr', n_iter=5,
        )
        bad = result[result['eid'] == 'eid-2'].iloc[0]
        good = result[result['eid'] == 'eid-0'].iloc[0]
        assert 'prep' in bad['error']
        assert good['error'] is None

    def test_error_column_reports_stat_stage(self):
        trial_data = {
            f'eid-{i}': {'rt': np.arange(6), 'signal': np.arange(6)}
            for i in range(3)
        }
        group = _make_perm_group(trial_data)

        def stat(a, b):
            raise ValueError("nope")

        result = group.session_permutation_test(
            _attr_prep(trial_data), stat,
            fixed_var=['rt'], swapped_var=['signal'],
            statistic_key='corr', n_iter=5,
        )
        assert all('stat' in err for err in result['error'])

    def test_output_columns_for_recordings(self):
        rng = np.random.default_rng(0)
        trial_data = {
            f'eid-{i}': {'rt': rng.random(8), 'signal': rng.random(8)}
            for i in range(3)
        }
        group = _make_perm_group(trial_data)
        result = group.session_permutation_test(
            _attr_prep(trial_data),
            lambda a, b: {'corr': np.corrcoef(a, b)[0, 1]},
            fixed_var=['rt'], swapped_var=['signal'],
            statistic_key='corr', n_iter=5,
        )
        expected = list(group.recordings.columns) + [
            'error', 'p_value', 'observed_corr', 'null_corr']
        assert list(result.columns) == expected
        assert len(result) == 3

    def test_multi_output_records_every_key(self):
        rng = np.random.default_rng(0)
        trial_data = {
            f'eid-{i}': {'rt': rng.random(8), 'signal': rng.random(8)}
            for i in range(3)
        }
        group = _make_perm_group(trial_data)
        result = group.session_permutation_test(
            _attr_prep(trial_data),
            lambda a, b: {'corr': np.corrcoef(a, b)[0, 1], 'n': len(a)},
            fixed_var=['rt'], swapped_var=['signal'],
            statistic_key='corr', n_iter=5,
        )
        row = result[result['eid'] == 'eid-0'].iloc[0]
        expected = np.corrcoef(trial_data['eid-0']['rt'],
                               trial_data['eid-0']['signal'])[0, 1]
        # both returned keys carry observed + null; only 'corr' gets a p_value
        assert row['observed_corr'] == pytest.approx(expected)
        assert row['observed_n'] == 8
        assert len(row['null_corr']) == 5 and len(row['null_n']) == 5
        assert 'p_value' in result.columns
        assert {'observed_corr', 'null_corr',
                'observed_n', 'null_n'} <= set(result.columns)

    def test_missing_statistic_key_raises(self):
        rng = np.random.default_rng(0)
        trial_data = {
            f'eid-{i}': {'rt': rng.random(8), 'signal': rng.random(8)}
            for i in range(3)
        }
        group = _make_perm_group(trial_data)
        with pytest.raises(KeyError):
            group.session_permutation_test(
                _attr_prep(trial_data),
                lambda a, b: {'corr': np.corrcoef(a, b)[0, 1]},
                fixed_var=['rt'], swapped_var=['signal'],
                statistic_key='slope', n_iter=5,
            )


def _two_block_encoding_fit():
    """An EncodingFit on synthetic data: a 'signal' block carries all the
    variance, a 'noise' block is pure noise uncorrelated with the target."""
    from iblnm import analysis

    rng = np.random.default_rng(0)
    n = 600
    tvec = np.linspace(0, 60, n)
    signal = rng.standard_normal((n, 3))
    noise = rng.standard_normal((n, 2))
    weights = np.array([2.0, -1.5, 1.0])
    y = signal @ weights + 0.05 * rng.standard_normal(n)
    design = np.hstack([signal, noise])
    slices = {'signal': slice(0, 3), 'noise': slice(3, 5)}
    target = pd.Series(y, index=tvec)
    return analysis.fit_encoding_model(design, target, slices,
                                       alphas=[1.0], cv=3)


class TestDeltaRSquared:
    """PhotometrySession.delta_r_squared — leave-one-regressor-out ΔR²."""

    def _session(self, mock_session_series):
        from iblnm.data import PhotometrySession
        return PhotometrySession(mock_session_series, one=MagicMock(),
                                 load_data=False)

    def test_signal_block_dominates_noise_block(self, mock_session_series):
        """In-sample: the signal block has the largest ΔR², the noise block ~0."""
        fit = _two_block_encoding_fit()
        deltas = self._session(mock_session_series).delta_r_squared(fit)

        assert list(deltas.index) == ['signal', 'noise']  # sorted descending
        assert deltas['signal'] > 0.5
        assert deltas['noise'] == pytest.approx(0.0, abs=1e-3)

    def test_insample_full_reference_is_fit_r2(self, mock_session_series):
        """cv=None uses fit.r2 as the full reference: ΔR² of a block equals
        fit.r2 minus the independently refit reduced R²."""
        from sklearn.linear_model import Ridge
        from sklearn.metrics import r2_score

        fit = _two_block_encoding_fit()
        deltas = self._session(mock_session_series).delta_r_squared(fit)

        span = fit.slices['noise']
        keep = np.ones(fit.design.shape[1], dtype=bool)
        keep[span] = False
        reduced = fit.design[:, keep]
        model = Ridge(alpha=fit.alpha).fit(reduced, fit.target)
        reduced_r2 = r2_score(fit.target, reduced @ model.coef_.T + model.intercept_)

        assert deltas['noise'] == pytest.approx(fit.r2 - reduced_r2)

    def test_cv_returns_series_over_all_blocks(self, mock_session_series):
        """cv=2 runs and returns a Series indexed by every block name."""
        fit = _two_block_encoding_fit()
        deltas = self._session(mock_session_series).delta_r_squared(fit, cv=2)

        assert set(deltas.index) == set(fit.slices)


class TestAssemblePvalueTable:
    """assemble_pvalue_table — one swap test per target × event × term."""

    @staticmethod
    def _observed(rows):
        """Per-recording fits from (eid, subject, target_NM, predictor,
        likelihood_ratio, null) rows, as ``PhotometrySession.fit_responses``
        writes them. An empty ``null`` is how an unscorable recording reaches
        the pooling."""
        return pd.DataFrame(
            [{'eid': eid, 'subject': subject, 'target_NM': target_NM,
              'brain_region': target_NM.split('-')[0], 'event': 'feedback',
              'predictor': predictor, 'r2': 0.3, 'delta_r2': lr / 100,
              'likelihood_ratio': lr, 'n_trials': 100,
              'null': np.asarray(null), 'n_donors': len(null)}
             for eid, subject, target_NM, predictor, lr, null in rows])

    def test_pools_likelihood_ratio_by_random_effects(self):
        """Two mice, 50 and 3 recordings, effect only in the 50-recording
        mouse: the cell's pooled likelihood ratio is the random-effects pooled
        value of its recordings' likelihood ratios grouped by subject; every
        observed value is above its whole null, so p is at its floor."""
        from iblnm.analysis import random_effects_pooled_value
        from iblnm.data import assemble_pvalue_table
        rng = np.random.default_rng(0)
        lrs = np.concatenate([50 + rng.random(50), 10 + rng.random(3)])
        subjects = ['big'] * 50 + ['small'] * 3
        observed = self._observed(
            [(f'e{i}', subject, 'VTA-DA', 'reward', lr, rng.random(5))
             for i, (subject, lr) in enumerate(zip(subjects, lrs))])

        table = assemble_pvalue_table(observed, n_bootstrap=99,
                                      random_state=0)

        row = table.iloc[0]
        assert row['likelihood_ratio'] == pytest.approx(
            random_effects_pooled_value(lrs, subjects))
        assert row['p_value'] == pytest.approx(1 / 100)
        assert (row['n_mice'], row['n_recordings']) == (2, 53)

    def test_one_row_per_target_with_term_class(self):
        """One row per target × event × predictor, no subject axis, in
        RESPONSE_OLS_PVAL_COLUMNS order; ``term_class`` is 'main' for a
        PERSESSION_REGRESSORS label and 'interaction' otherwise; q_value is
        left NaN for the caller's correction."""
        from iblnm.data import RESPONSE_OLS_PVAL_COLUMNS, assemble_pvalue_table
        observed = self._observed([
            (eid, subject, target, predictor, 5.0, [1.0, 2.0])
            for eid, subject, target in (('e1', 'm1', 'VTA-DA'),
                                         ('e2', 'm2', 'VTA-DA'),
                                         ('e3', 'm3', 'LC-NE'))
            for predictor in ('reward', 'contrast:side')])

        table = assemble_pvalue_table(observed, n_bootstrap=20)

        assert list(table.columns) == RESPONSE_OLS_PVAL_COLUMNS
        classes = table.set_index(['target_NM', 'predictor'])['term_class']
        assert classes.to_dict() == {
            ('LC-NE', 'contrast:side'): 'interaction',
            ('LC-NE', 'reward'): 'main',
            ('VTA-DA', 'contrast:side'): 'interaction',
            ('VTA-DA', 'reward'): 'main'}
        assert table.set_index(['target_NM', 'predictor']).loc[
            ('VTA-DA', 'reward'), 'n_recordings'] == 2
        assert table['q_value'].isna().all()

    def test_recordings_with_empty_null_are_dropped(self):
        """A recording with no null is dropped from its cell; a cell left with
        none produces no row."""
        from iblnm.data import assemble_pvalue_table
        observed = self._observed([
            ('e1', 'm1', 'VTA-DA', 'reward', 5.0, []),
            ('e2', 'm2', 'VTA-DA', 'reward', 5.0, [1.0]),
            ('e3', 'm3', 'LC-NE', 'reward', 5.0, [])])

        table = assemble_pvalue_table(observed, n_bootstrap=20)

        assert list(table['target_NM']) == ['VTA-DA']
        assert table.iloc[0]['n_recordings'] == 1

    def test_pooled_delta_r2_and_its_bootstrap_interval(self):
        """Three mice with 4, 3 and 2 recordings: ``delta_r2`` is the
        random-effects pooled value of the recordings' unadjusted ΔR² grouped
        by subject, unresampled, and the hierarchical-bootstrap bounds bracket
        it."""
        from iblnm.analysis import random_effects_pooled_value
        from iblnm.data import assemble_pvalue_table
        lrs = np.array([10., 12., 11., 13., 20., 22., 21., 5., 6.])
        subjects = ['a'] * 4 + ['b'] * 3 + ['c'] * 2
        observed = self._observed(
            [(f'e{i}', subject, 'VTA-DA', 'reward', lr, [1.0, 2.0])
             for i, (subject, lr) in enumerate(zip(subjects, lrs))])

        row = assemble_pvalue_table(observed, n_bootstrap=200,
                                    random_state=0).iloc[0]

        assert row['delta_r2'] == pytest.approx(
            random_effects_pooled_value(lrs / 100, subjects))
        assert row['delta_r2_low'] < row['delta_r2'] < row['delta_r2_high']

    def test_single_mouse_interval_resamples_its_recordings(self):
        """One mouse: the interval comes from resampling its recordings alone,
        finite and of positive width."""
        from iblnm.data import assemble_pvalue_table
        observed = self._observed(
            [(f'e{i}', 'm1', 'VTA-DA', 'reward', lr, [1.0])
             for i, lr in enumerate([4., 8., 6., 10.])])

        row = assemble_pvalue_table(observed, n_bootstrap=200,
                                    random_state=0).iloc[0]

        assert np.isfinite([row['delta_r2_low'], row['delta_r2_high']]).all()
        assert row['delta_r2_low'] < row['delta_r2_high']

    def test_caller_named_cell_keys_and_term_class(self):
        """A frame keyed by outcome and model, with no ``event``: one row per
        target × outcome × model × label, columns starting with those keys,
        ``term_class`` read from the caller's map."""
        from iblnm.data import assemble_pvalue_table
        cell_keys = ['target_NM', 'outcome', 'model', 'predictor']
        cells = [('accuracy', 'baseline', 'baseline'),
                 ('accuracy', 'baseline', 'baseline:contrast'),
                 ('accuracy', 'joint', 'baseline'),
                 ('choice', 'joint', 'stimulus_slope')]
        observed = self._observed([
            (eid, subject, 'VTA-DA', predictor, 5.0, [1.0, 2.0])
            for eid, subject in (('e1', 'm1'), ('e2', 'm2'))
            for _, _, predictor in cells]).drop(columns='event')
        observed['outcome'] = [o for _ in range(2) for o, _, _ in cells]
        observed['model'] = [m for _ in range(2) for _, m, _ in cells]
        classes = {'baseline': 'activity', 'baseline:contrast': 'interaction',
                   'stimulus_slope': 'activity'}

        table = assemble_pvalue_table(observed, cell_keys=cell_keys,
                                      term_class=classes.__getitem__,
                                      n_bootstrap=20)

        assert list(table.columns[:5]) == [*cell_keys, 'term_class']
        assert sorted(map(tuple, table[cell_keys[1:]].to_numpy())) == sorted(
            cells)
        assert (table['n_recordings'] == 2).all()
        assert table.set_index('predictor')['term_class'].to_dict() == classes


class TestFitResponsesPermutation:
    """The swap null `PhotometrySession.fit_responses` scores its fits against."""

    @staticmethod
    def _focal():
        """The session being fitted: mouse1, one VTA-DA recording, measured."""
        return _measured_session(
            _make_session_for_persession(eid='e1', subject='m1'))

    @staticmethod
    def _pool(n_donors=3):
        """``n_donors`` prepared donors, none of them the focal subject's."""
        return _donor_pool_for(*[
            _donorless_session(eid=f'd{i}', subject=f'm{i + 2}', seed=i + 1)
            for i in range(n_donors)
        ])

    @staticmethod
    def _patch_null(monkeypatch, delta=-1.0, n_entries=None):
        """Stub the null primitive so statsmodels is never invoked.

        Every null entry is ``delta``. The vector is one entry per donor unless ``n_entries`` names a length,
        which decouples it from the pool size the row reports. Returns the
        list each call records: ``(n_donor_frames, predictors)``.
        """
        calls = []

        def fake_null(focal_df, donor_dfs, formulas,
                      response_col='response', *, rng, **_):
            calls.append((len(donor_dfs), tuple(formulas)))
            length = len(donor_dfs) if n_entries is None else n_entries
            return {predictor: np.full(length, delta)
                    for predictor in formulas}

        monkeypatch.setattr('iblnm.analysis.permutation_null_likelihood_ratio',
                            fake_null)
        return calls

    def test_n_donors_is_the_admitted_pool_not_the_null_length(
            self, monkeypatch):
        """The row records the pool it was built from, whatever length the
        null the primitive returned has: three admitted donors, ten entries."""
        self._patch_null(monkeypatch, n_entries=10)
        fits = self._focal().fit_responses(_dropped_terms(), self._pool(3))

        assert (fits['n_donors'] == 3).all()
        assert {len(vector) for vector in fits['null']} == {10}

    def test_every_predictor_of_a_cell_is_scored_in_one_call(self,
                                                             monkeypatch):
        """The donor loop sits inside the primitive, so one call per cell
        serves every drop-one label rather than one call each."""
        from iblnm.config import RESPONSE_EVENTS
        calls = self._patch_null(monkeypatch)
        self._focal().fit_responses(_dropped_terms(), self._pool(3))

        assert len(calls) == len(RESPONSE_EVENTS)
        for n_donor_frames, predictors in calls:
            assert n_donor_frames == 3
            assert set(predictors) == _drop_labels()

    def test_interaction_labels_are_scored_against_a_real_donor_pool(self):
        """The whole term table, interaction labels included, is scored through
        the real null primitive: every label gets a null holding the two
        donors, none of them raising for want of a donor column."""
        fits = self._focal().fit_responses(_dropped_terms(), self._pool(2))

        assert set(fits['predictor']) == _drop_labels()
        assert {len(null) for null in fits['null']} == {2}

    def test_empty_donor_pool_keeps_the_fit_with_an_empty_null(self):
        """A cell no donor was admitted for is still fitted; only its null
        is empty."""
        fits = self._focal().fit_responses(_dropped_terms(), {})

        assert not fits.empty
        assert fits['delta_r2'].notna().all()
        assert (fits['n_donors'] == 0).all()
        assert all(vector.size == 0 for vector in fits['null'])

    def test_null_vectors_are_float32_of_the_donor_pool_length(self):
        fits = self._focal().fit_responses(_dropped_terms(), self._pool(2))
        for vector in fits['null']:
            assert vector.dtype == np.float32
            assert len(vector) == 2

    def test_null_round_trips_through_parquet(self, tmp_path):
        """The vector is written and read back as an array, so the per-mouse
        pooling can be recomputed without refitting."""
        fits = self._focal().fit_responses(_dropped_terms(), self._pool(2))
        fpath = tmp_path / 'ols_persession.parquet'
        fits.to_parquet(fpath)
        restored = pd.read_parquet(fpath)

        for original, vector in zip(fits['null'], restored['null']):
            assert isinstance(vector, np.ndarray)
            assert vector.dtype == np.float32
            assert len(vector) == 2
            np.testing.assert_array_equal(vector, original)

    def test_rng_created_once_and_reproducible(self, monkeypatch):
        """A single rng is threaded through every primitive call — so a stub
        drawing from it sees a different draw per cell — and reruns with the
        same seed reproduce the frame."""
        draws = []

        def fake_null(focal_df, donor_dfs, formulas,
                      response_col='response', *, rng, **_):
            nulls = {predictor: rng.random(len(donor_dfs))
                     for predictor in formulas}
            draws.append(next(iter(nulls.values())))
            return nulls

        monkeypatch.setattr('iblnm.analysis.permutation_null_likelihood_ratio',
                            fake_null)

        first = self._focal().fit_responses(
            _dropped_terms(), self._pool(2), random_state=7)
        first_draws = list(draws)
        draws.clear()
        second = self._focal().fit_responses(
            _dropped_terms(), self._pool(2), random_state=7)

        # One advancing rng: the per-cell draws are all distinct.
        assert len({tuple(draw) for draw in first_draws}) == len(first_draws)
        pd.testing.assert_frame_equal(first, second)


class TestExtractResponseMagnitudes:
    """The measurement view: one row per fiber x event x trial, no trials."""

    def test_response_magnitudes_carry_identity_and_measurements_alone(self):
        """Two fibers x two response events x four trials, uncoded.

        The frame carries what the response cut and the recording's identity
        supply and nothing else: the trial-level regressors live on the trials
        table and are joined by the fit, not merged in here.
        """
        from iblnm.config import RESPONSE_EVENTS
        from iblnm.data import _RECORDING_MAGNITUDE_COLUMNS
        ps = _session_with_planted_trials(n_regions=2)

        magnitudes = ps.extract_response_magnitudes(**_measurement())

        assert list(magnitudes.columns) == _RECORDING_MAGNITUDE_COLUMNS
        assert len(magnitudes) == 2 * len(RESPONSE_EVENTS) * 4
        counts = magnitudes.groupby(['brain_region', 'event']).size()
        assert set(counts) == {4}
        assert magnitudes is ps.response_magnitudes

    def test_response_magnitudes_change_when_baseline_subtraction_is_off(self):
        """Pre-event level is 0.5 and post-event 1.0, so the switch is visible.

        Left in, the magnitude is the evoked step alone; switched off it is the
        raw window mean, baseline included.
        """
        ps = _session_with_planted_trials()
        ps.photometry_responses = {
            region: responses.where(responses.coords['time'] >= 0, 0.5)
            for region, responses in ps.photometry_responses.items()}

        # Trial 1's false start masks its stimulus window away, so its
        # magnitude is NaN either way and carries no level to compare.
        subtracted = ps.extract_response_magnitudes(
            **_measurement())['response'].dropna()
        raw = ps.extract_response_magnitudes(
            **_measurement() | {'baseline_correct': False})['response'].dropna()

        np.testing.assert_allclose(subtracted.values, 0.5, atol=1e-9)
        np.testing.assert_allclose(raw.values, 1.0, atol=1e-9)

    def test_response_magnitudes_mask_nothing_when_no_event_is_named(self):
        """Every choice lands 10 ms after stimulus onset, so feedback masking
        blanks the stimulus-locked window end to end; naming no masking event,
        as the `baseline` entry does, loses no sample."""
        ps = _session_with_planted_trials(fast_response=True)

        masked = ps.extract_response_magnitudes(**_measurement())
        unmasked = ps.extract_response_magnitudes(
            **_measurement() | {'masking_events': []})

        assert masked['masked_fraction'].max() == 1.0
        np.testing.assert_allclose(unmasked['masked_fraction'].values, 0.0)
        assert unmasked['response'].notna().all()

    def test_baseline_entry_measures_the_raw_pre_stimulus_window(self):
        """The `baseline` entry subtracts nothing and masks nothing.

        The signal is its own sample time, so the magnitude is the mean of the
        seven samples the (-0.35, -0.1) window covers on the 30 Hz cut:
        -1/3 s to -2/15 s in 1/30 s steps, i.e. -7/30 s.
        """
        from iblnm.config import RESPONSES
        ps = _session_with_planted_trials()
        ps.photometry_responses = {
            region: responses * 0 + responses.coords['time']
            for region, responses in ps.photometry_responses.items()}

        magnitudes = ps.extract_response_magnitudes(
            **_measurement('baseline'))

        assert RESPONSES['baseline']['window'] == (-0.35, -0.1)
        np.testing.assert_allclose(magnitudes['response'].values, -7 / 30,
                                   atol=1e-9)
        np.testing.assert_allclose(magnitudes['masked_fraction'].values, 0.0)

    def test_response_magnitudes_narrow_under_the_trial_mask(self):
        """The mask is one entry per trial and the frame many rows per trial.

        `masking_diagnostics` counts the trials whose window was masked away,
        which are the ones a filtered view has already dropped — so it reads
        the stored frame rather than the property.
        """
        ps = _session_with_planted_trials()
        ps.extract_response_magnitudes(**_measurement())

        ps.filter_trials(exclude_nogo=True)

        assert sorted(ps.response_magnitudes['trial'].unique()) == [0, 1, 3]
        assert sorted(ps.masking_diagnostics()['trial'].unique()) == [0, 1, 2, 3]

    def test_response_magnitudes_skip_a_region_with_no_stored_cut(self):
        """A catalogued region the store holds nothing for drops out silently."""
        ps = _session_with_planted_trials(n_regions=2)
        del ps.photometry_responses[ps.brain_region[0]]

        magnitudes = ps.extract_response_magnitudes(**_measurement())

        assert set(magnitudes['brain_region']) == {ps.brain_region[1]}

    def test_slope_reduction_measures_the_rate_of_change(self):
        """The signal is three times its sample time, so the slope over any
        window is 3.0 where the mean would be the window's mean level."""
        from iblnm.analysis import compute_response_slope
        ps = _session_with_planted_trials()
        ps.photometry_responses = {
            region: responses * 0 + 3 * responses.coords['time']
            for region, responses in ps.photometry_responses.items()}

        magnitudes = ps.extract_response_magnitudes(
            window=(0.01, 0.2), masking_events=[], baseline_correct=False,
            reduction=compute_response_slope)

        np.testing.assert_allclose(magnitudes['response'].values, 3.0)
        np.testing.assert_allclose(magnitudes['masked_fraction'].values, 0.0)
