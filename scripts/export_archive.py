"""Export a filtered subset of the session store as one shareable archive.

An export is driven by a YAML config naming the `filter_sessions` arguments
that choose the sessions and the H5 paths to copy out of each one. Start from
the generated template, which lists every filter at its default and every
product path, and delete or edit what the export should not carry.

Usage:
    python scripts/export_archive.py --write-template my_export.yaml
"""
import argparse
import inspect
from pathlib import Path

import yaml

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


def write_template(path: Path) -> None:
    """Write an export config listing every filter and every product path.

    The filters are the keyword arguments of
    `PhotometrySessionGroup.filter_sessions` at their defaults, read off the
    signature so the template cannot drift from the method.
    """
    parameters = inspect.signature(
        PhotometrySessionGroup.filter_sessions).parameters
    filters = {name: _to_yaml_native(parameter.default)
               for name, parameter in parameters.items() if name != 'self'}
    with open(path, 'w') as file:
        yaml.dump({'filters': filters, 'paths': PRODUCT_PATHS}, file,
                  Dumper=_TemplateDumper, sort_keys=False)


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


if __name__ == '__main__':
    main()
