"""Tests for the export archive and the standalone reader it ships."""
import importlib.util
import inspect
import shutil
from pathlib import Path

import h5py
import pytest
import yaml

import scripts.export_archive as export
from iblnm import config
from iblnm.data import PhotometrySessionGroup

H5_LOADERS_FPATH = Path(__file__).parent.parent / 'iblnm' / 'h5_loaders.py'


def test_reader_finds_sessions_beside_itself(tmp_path):
    copy = shutil.copy(H5_LOADERS_FPATH, tmp_path)
    (tmp_path / 'sessions').mkdir()
    with h5py.File(tmp_path / 'sessions' / 'e1.h5', 'w') as h5:
        metadata = h5.create_group('metadata')
        metadata.attrs['subject'] = 'm1'
        metadata.create_dataset('brain_region', data=[b'DR'])
    spec = importlib.util.spec_from_file_location('h5_loaders', copy)
    h5_loaders = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(h5_loaders)

    assert h5_loaders.load_metadata('e1') == {
        'subject': 'm1', 'brain_region': ['DR']}


def test_reader_does_not_import_iblnm():
    source = H5_LOADERS_FPATH.read_text()
    assert 'import iblnm' not in source
    assert 'from iblnm' not in source


@pytest.fixture
def template(tmp_path):
    fpath = tmp_path / 't.yaml'
    export.main(['--write-template', str(fpath)])
    return fpath


def test_template_lists_every_filter_in_signature_order(template):
    loaded = yaml.safe_load(template.read_text())

    parameters = inspect.signature(
        PhotometrySessionGroup.filter_sessions).parameters
    assert list(loaded['filters']) == [p for p in parameters if p != 'self']


def test_template_writes_filter_defaults_as_yaml_native_values(template):
    filters = yaml.safe_load(template.read_text())['filters']

    assert filters['session_types'] == list(config.SESSION_TYPES_TO_ANALYZE)
    assert filters['qc_blockers'] == sorted(config.ANALYSIS_QC_BLOCKERS)
    assert filters['photometry_qc']['n_unique_samples_GCaMP'] == ['>=', 0.005]


def test_template_writes_a_switched_off_filter_as_a_key_with_no_value(template):
    text = template.read_text()

    assert yaml.safe_load(text)['filters']['lab'] is None
    assert 'null' not in text


def test_template_lists_every_product_path(template):
    assert yaml.safe_load(template.read_text())['paths'] == export.PRODUCT_PATHS


def test_main_rejects_a_call_naming_neither_mode():
    with pytest.raises(SystemExit):
        export.main([])
