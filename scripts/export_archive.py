"""Export a filtered subset of the session store as one shareable archive.

An export is driven by a YAML config naming the `filter_sessions` arguments
that choose the sessions and the H5 paths to copy out of each one. Start from
the generated template, which lists every filter at its default and every
product path, and delete or edit what the export should not carry.

A session lacking a listed path is exported without it. Set
`drop_incomplete: true` to leave such a session out instead, which suits a
short path list: few sessions hold every product the template names.

The archive is `exports/{stem}.zip`, named for the config, and unzips to one
folder holding the session files, `recordings.csv`, the standalone reader
`h5_loaders.py` and the config itself.

Usage:
    python scripts/export_archive.py --write-template my_export.yaml
    python scripts/export_archive.py my_export.yaml
"""
import argparse
import inspect
import shutil
import tempfile
from collections.abc import Iterator
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import yaml

from iblnm import h5_loaders
from iblnm.config import EXPORTS_DIR, SESSIONS_FPATH, SESSIONS_H5_DIR
from iblnm.data import PhotometrySessionGroup

# H5 paths of every product a session file can hold, relative to the file
# root. `*` stands for one path level: a brain region under `photometry/`, a
# movement channel under `video/`. Written out here because the code holds no
# registry of product paths.
PRODUCT_PATHS = [
    'errors',
    'trials/table',
    'trials/performance',
    'photometry/*/preprocessed',
    'photometry/*/responses',
    'photometry/*/raw/qc',
    'photometry/neurophotometrics/qc',
    'wheel/velocity/preprocessed',
    'wheel/velocity/responses',
    'wheel/velocity/peak_velocity',
    'video/times/qc',
    'video/pose/qc',
    'video/*/preprocessed',
    'video/*/responses',
    'photometry/*/manual_qc',
    'video/manual_qc',
    'hmm',
]


class _TemplateDumper(yaml.SafeDumper):
    """Writes `None` as a key with no value rather than as `null`."""


_TemplateDumper.add_representer(
    type(None),
    lambda dumper, _: dumper.represent_scalar('tag:yaml.org,2002:null', ''))


def _to_yaml_native(value):
    """Convert a filter default to types `yaml.safe_dump` writes plainly.

    Sets and frozensets become sorted lists and tuples become lists, at any
    depth, so the `(comparison, cutoff)` pairs inside `photometry_qc` are
    two-item lists. `False`, the default of a filter that is off, becomes
    `None`.
    """
    if value is False:
        return None
    if isinstance(value, dict):
        return {key: _to_yaml_native(item) for key, item in value.items()}
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    if isinstance(value, (tuple, list)):
        return [_to_yaml_native(item) for item in value]
    return value


def _filter_defaults() -> dict:
    """The keyword arguments of `filter_sessions` and their defaults.

    Read off the signature, in its order, so neither the template nor the
    config reader can drift from the method.
    """
    parameters = inspect.signature(
        PhotometrySessionGroup.filter_sessions).parameters
    return {name: parameter.default
            for name, parameter in parameters.items() if name != 'self'}


def write_template(path: Path) -> None:
    """Write an export config listing every filter and every product path.

    The filters are the keyword arguments of
    `PhotometrySessionGroup.filter_sessions` at their defaults.
    `drop_incomplete` is written off, so a session lacking a listed path is
    exported without it.
    """
    filters = {name: _to_yaml_native(default)
               for name, default in _filter_defaults().items()}
    template = {'filters': filters, 'paths': PRODUCT_PATHS,
                'drop_incomplete': False}
    with open(path, 'w') as file:
        yaml.dump(template, file, Dumper=_TemplateDumper, sort_keys=False)


def _from_yaml_native(value, default):
    """Convert a loaded filter value back to the type `filter_sessions` takes.

    The inverse of `_to_yaml_native`, with the filter's default naming the
    target type: a list becomes a tuple, set or frozenset where the default
    is one, and a list inside a mapping takes the type of the default
    mapping's values, which restores the `(comparison, cutoff)` pairs of
    `photometry_qc` and the error-type sets of `qc_blockers`; a tuple where
    the default holds no mapping. `None`, a key left empty, becomes `False`.
    Anything else passes through.
    """
    if value is None:
        return False
    if isinstance(default, (tuple, set, frozenset)):
        return type(default)(value)
    if isinstance(value, dict):
        item_type = (type(next(iter(default.values())))
                     if isinstance(default, dict) and default else tuple)
        return {key: item_type(item) if isinstance(item, list) else item
                for key, item in value.items()}
    return value


def read_config(path: Path) -> tuple[dict, list[str], bool]:
    """Read an export config: filter arguments, H5 paths, `drop_incomplete`.

    The returned filters name every `filter_sessions` argument, so calling
    the method with them never falls back to one of its defaults: a filter
    the config omits or leaves empty is passed as `False`, which switches it
    off. `drop_incomplete` is likewise off unless the config sets it.
    """
    with open(path) as file:
        loaded = yaml.safe_load(file)
    defaults = _filter_defaults()
    unknown = sorted(set(loaded['filters']) - set(defaults))
    if unknown:
        raise ValueError(
            f'Not a filter_sessions argument: {", ".join(unknown)}')
    filters = {
        name: _from_yaml_native(loaded['filters'].get(name), default)
        for name, default in defaults.items()}
    return filters, loaded['paths'], bool(loaded.get('drop_incomplete'))


def _expand(group: h5py.Group, levels: list[str]) -> list[str]:
    """Paths under `group` matching a pattern split into its levels.

    `*` stands for every name present at its level. A pattern reaching past
    a dataset, or naming something the file lacks, matches nothing.
    """
    if not levels:
        return ['']
    if not isinstance(group, h5py.Group):
        return []
    head, *rest = levels
    names = list(group) if head == '*' else [head] if head in group else []
    return [f'{name}/{tail}'.rstrip('/')
            for name in names for tail in _expand(group[name], rest)]


def _members_to_copy(source: h5py.File, paths: list[str],
                     regions: set[str]) -> Iterator[str]:
    """Every group or dataset `paths` selects, less the unnamed regions.

    The `photometry` group is never yielded whole. It is taken one subgroup
    at a time, so a bare `photometry` path is held to `regions` like any
    other.
    """
    photometry_groups = regions | {'neurophotometrics'}
    for pattern in paths:
        for match in _expand(source, pattern.split('/')):
            members = ([f'photometry/{name}' for name in source['photometry']]
                       if match == 'photometry' else [match])
            for member in members:
                levels = member.split('/')
                if (levels[0] != 'photometry'
                        or levels[1] in photometry_groups):
                    yield member


def copy_h5_paths(src: Path, dst: Path, paths: list[str],
                  regions: set[str]) -> None:
    """Write a new H5 file holding part of a store file.

    Parameters
    ----------
    src : Path
        Store file to read.
    dst : Path
        File to write, replaced if it exists. It always holds the source's
        `metadata` group, whatever `paths` names.
    paths : list of str
        H5 paths relative to the file root, `*` matching exactly one level.
        Each match is copied with everything under it and its attrs. A path
        matching nothing is skipped.
    regions : set of str
        Brain regions whose groups under `photometry/` may be copied. Every
        other subgroup of `photometry/` is a region and is left out, except
        `neurophotometrics`.
    """
    with h5py.File(src, 'r') as source, h5py.File(dst, 'w') as target:
        source.copy('metadata', target)
        for member in _members_to_copy(source, paths, regions):
            # Overlapping paths name the same member twice.
            if member not in target:
                source.copy(member, target, name=member)


def drop_incomplete_sessions(recordings: pd.DataFrame, paths: list[str],
                             h5_dir: Path) -> pd.DataFrame:
    """Narrow a recordings table to the sessions holding every path.

    A path is held when it selects at least one group or dataset of the
    session's file, as `copy_h5_paths` would copy it: under `photometry/`
    only the session's own regions count, so `photometry/*/responses` is held
    by a session with responses for any one of its recorded fibers. Prints,
    per path, how many sessions lack it.

    Parameters
    ----------
    recordings : pd.DataFrame
        One row per fiber, with `eid` and `brain_region`.
    paths : list of str
        H5 paths, as `copy_h5_paths` takes them.
    h5_dir : Path
        Store holding one `{eid}.h5` per session. Read only.

    Returns
    -------
    pd.DataFrame
        The rows of the sessions lacking none of `paths`.
    """
    lacking = {path: set() for path in paths}
    for eid, regions in recordings.groupby('eid')['brain_region']:
        with h5py.File(h5_dir / f'{eid}.h5', 'r') as source:
            for path in paths:
                if not any(_members_to_copy(source, [path],
                                            set(regions.dropna()))):
                    lacking[path].add(eid)
    n_sessions = recordings['eid'].nunique()
    for path, eids in lacking.items():
        if eids:
            print(f'{len(eids)} of {n_sessions} sessions lack {path}')
    incomplete = set().union(*lacking.values())
    return recordings[~recordings['eid'].isin(incomplete)]


def _plain_columns(table: pd.DataFrame) -> pd.DataFrame:
    """`table` without the columns holding a list or array in any cell."""
    nested = table.apply(lambda column: column.map(
        lambda cell: isinstance(cell, (list, np.ndarray))).any())
    return table.loc[:, ~nested]


def build_archive(config_path: Path, recordings: pd.DataFrame,
                  paths: list[str], h5_dir: Path, exports_dir: Path) -> Path:
    """Zip the sessions of a recordings table with what is needed to read them.

    Parameters
    ----------
    config_path : Path
        Export config. Its stem names the archive and the single folder the
        archive unzips to, and the file is shipped unchanged as
        `{stem}.yaml`.
    recordings : pd.DataFrame
        One row per exported fiber, with `eid` and `brain_region`. Its
        distinct eids are the exported sessions, and a session's regions
        are the only ones copied out of its `photometry/` group. Shipped as
        `recordings.csv`, less the columns whose cells are lists or arrays.
    paths : list of str
        H5 paths copied out of each session file, as `copy_h5_paths` takes
        them.
    h5_dir : Path
        Store holding one `{eid}.h5` per session. Read only.
    exports_dir : Path
        Where `{stem}.zip` is written, created if missing. An archive
        already there is replaced.

    Returns
    -------
    Path
        The archive, which also holds `h5_loaders.py`, the standalone
        reader.
    """
    if recordings.empty:
        raise ValueError(f'No recordings pass the filters of {config_path}')
    stem = config_path.stem
    with tempfile.TemporaryDirectory() as tmp_dir:
        folder = Path(tmp_dir) / stem
        (folder / 'sessions').mkdir(parents=True)
        for eid, regions in recordings.groupby('eid')['brain_region']:
            copy_h5_paths(h5_dir / f'{eid}.h5',
                          folder / 'sessions' / f'{eid}.h5',
                          paths, set(regions.dropna()))
        _plain_columns(recordings).to_csv(
            folder / 'recordings.csv', index=False)
        shutil.copyfile(h5_loaders.__file__, folder / 'h5_loaders.py')
        shutil.copyfile(config_path, folder / f'{stem}.yaml')
        exports_dir.mkdir(parents=True, exist_ok=True)
        return Path(shutil.make_archive(
            str(exports_dir / stem), 'zip', root_dir=tmp_dir, base_dir=stem))


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Export a filtered subset of the session store')
    parser.add_argument('config', nargs='?', type=Path, default=None,
                        help='Export config to build an archive from')
    parser.add_argument('--write-template', metavar='PATH', type=Path,
                        default=None,
                        help='Write a config template to PATH and exit')
    args = parser.parse_args(argv)
    if (args.config is None) == (args.write_template is None):
        parser.error('give either CONFIG or --write-template PATH')
    return args


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.write_template is not None:
        write_template(args.write_template)
        return
    filters, paths, drop_incomplete = read_config(args.config)
    group = PhotometrySessionGroup.from_catalog(
        pd.read_parquet(SESSIONS_FPATH), h5_dir=SESSIONS_H5_DIR)
    group.filter_sessions(**filters)
    group.deduplicate()
    recordings = group.recordings
    if drop_incomplete:
        recordings = drop_incomplete_sessions(
            recordings, paths, SESSIONS_H5_DIR)
    archive = build_archive(
        args.config, recordings, paths, SESSIONS_H5_DIR, EXPORTS_DIR)
    print(f'Exported {recordings["eid"].nunique()} sessions, '
          f'{len(recordings)} recordings to {archive}')


if __name__ == '__main__':
    main()
