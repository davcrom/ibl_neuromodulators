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


def write_config(tmp_path, text):
    fpath = tmp_path / 'export.yaml'
    fpath.write_text(text)
    return fpath


def test_read_config_switches_off_every_filter_the_config_omits(tmp_path):
    fpath = write_config(
        tmp_path, 'filters:\n  session_types: [biased]\npaths: [errors]\n')

    filters, paths = export.read_config(fpath)

    assert filters.pop('session_types') == ('biased',)
    assert len(filters) == 9
    assert all(value is False for value in filters.values())
    assert paths == ['errors']


def test_read_config_switches_off_a_filter_left_empty(tmp_path):
    fpath = write_config(tmp_path, 'filters:\n  targetnms:\npaths: []\n')

    filters, _ = export.read_config(fpath)

    assert filters['targetnms'] is False


def test_read_config_rejects_a_filter_that_is_not_an_argument(tmp_path):
    fpath = write_config(
        tmp_path, 'filters:\n  sesion_types: [biased]\npaths: []\n')

    with pytest.raises(ValueError, match='sesion_types'):
        export.read_config(fpath)


def test_read_config_passes_a_value_set_on_a_default_off_filter(tmp_path):
    fpath = write_config(tmp_path, 'filters:\n  lab: cortexlab\npaths: []\n')

    filters, _ = export.read_config(fpath)

    assert filters['lab'] == 'cortexlab'


def test_read_config_restores_the_defaults_the_template_wrote(template):
    filters, paths = export.read_config(template)

    parameters = inspect.signature(
        PhotometrySessionGroup.filter_sessions).parameters
    assert list(filters) == [p for p in parameters if p != 'self']
    for name, value in filters.items():
        default = parameters[name].default
        assert value == default, name
        assert type(value) is type(default), name
    assert all(type(entry) is tuple
               for entry in filters['photometry_qc'].values())
    assert paths == export.PRODUCT_PATHS


def test_main_rejects_a_call_naming_neither_mode():
    with pytest.raises(SystemExit):
        export.main([])
