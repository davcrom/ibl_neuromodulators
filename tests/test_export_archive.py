"""Tests for the export archive and the standalone reader it ships."""
import importlib.util
import shutil
from pathlib import Path

import h5py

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
