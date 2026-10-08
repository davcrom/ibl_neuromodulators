"""
Standalone reader for IBL neuromodulators session files (`{eid}.h5`).

A way to analyse the stored H5s without the IBL suite or the `iblnm` package,
e.g. for collaborators handed an exported archive. Loads what each file stores,
nothing recomputed, into pandas/xarray objects in the shapes the repo's
`PhotometrySession` holds them (github.com/davcrom/ibl_neuromodulators,
`iblnm/data.py`). Needs only numpy, pandas, xarray and h5py.

The loaders reimplement the read side of `iblnm/data.py`'s H5 handlers rather
than importing them, so a change to the on-disk layout must be mirrored here by
hand.

Every `load_*` takes a session eid and reads `{eid}.h5` from `DATA_DIR`, the
`sessions/` folder beside this file (`data_dir=` overrides it per call). An
archive holds `recordings.csv` next to it: one row per fiber, naming its
session (`eid`) and its `brain_region`. Pick recordings from that table, then
load what you need:

    import pandas as pd
    import h5_loaders
    recordings = pd.read_csv('recordings.csv')
    recording = recordings.iloc[0]
    eid, region = recording['eid'], recording['brain_region']
    responses = h5_loaders.load_responses(eid)[region]  # (event, trial, time)
    stim = responses.sel(event='stimOnTrigger_times')
    trials = h5_loaders.load_trials(eid).set_index('trial').loc[stim['trial'].values]

`recordings.csv` is the record of which fibers the archive holds. A file's
`metadata` group is copied as stored and can name a fiber whose signals were
left out, so take regions from the table, not from `load_metadata`.

Photometry responses are the preprocessed (z-scored) GCaMP signal cut from -1
to +1 s around each event, not baseline-subtracted. The repo's figures subtract
each trial's mean over -0.1 to 0 s. The `trial` coordinate matches the `trial`
column of the trials table, not its row position.

Event-triggered average over a subset of recordings and trials: stimulus-
aligned, rewarded 100%-contrast trials, all recordings. A session with two
fibers has two rows in `recordings.csv`, so loop over the distinct eids and
open each file once.

    import numpy as np
    import pandas as pd
    import h5_loaders

    # Recording subset: narrow with pandas, e.g. .query("session_type == 'ephys'")
    recordings = pd.read_csv('recordings.csv')

    traces, subjects = [], []  # one trial-averaged trace per recording
    for eid in recordings['eid'].unique():
        session = recordings[recordings['eid'] == eid]
        responses = h5_loaders.load_responses(eid)
        trials = h5_loaders.load_trials(eid).set_index('trial')

        for region in session['brain_region']:
            # Stimulus-aligned responses of this fiber, (trial, time)
            stim = responses[region].sel(event='stimOnTrigger_times')
            time = stim['time'].values
            # Trials table rows in the same order as the response rows
            rows = trials.loc[stim['trial'].values]

            # Trial subset: rewarded, 100% contrast
            keep = ((rows['feedbackType'] == 1) & (rows['contrast'] == 100)).values
            x = stim.values[keep]

            # Blank each trial from its feedback onward, leaving only the stimulus response
            feedback = (rows['feedback_times'] - rows['stimOnTrigger_times']).values[keep]
            x[time >= feedback[:, None]] = np.nan

            # Subtract each trial's baseline, its mean over -0.1 to 0 s
            baseline = (time >= -0.1) & (time <= 0)
            x -= x[:, baseline].mean(axis=1, keepdims=True)

            traces.append(np.nanmean(x, axis=0))
            subjects.append(session['subject'].iloc[0])

    # Average recordings within each mouse, then mean and SEM across mice
    mice = pd.DataFrame(traces).groupby(subjects).mean()
    eta, sem = mice.mean().values, mice.sem().values

The repo's figures average differently: every session counts equally, not every
mouse, and the SEM is taken after removing each mouse's overall offset. Their
curves will not match this one exactly.

A product the file does not hold raises KeyError: some sessions have no video
products, and many were never fitted by the DDM-HMM. `load_errors` says why a
product failed to build.
"""
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import xarray as xr

# The folder holding the {eid}.h5 files.
DATA_DIR = Path(__file__).parent / 'sessions'

# Datasets in a responses group that are coordinates, not events.
_RESPONSE_COORDS = {'times', 'trials'}


# Stored in place of None, which H5 attrs cannot hold.
_NONE_SENTINEL = '__none__'


def _decode(value):
    """H5 bytes -> str, numpy scalars -> Python scalars, the None sentinel ->
    None; bytes arrays -> str arrays; anything else unchanged."""
    if isinstance(value, np.ndarray):
        return (np.char.decode(value.astype('S'), 'utf-8')
                if value.dtype.kind in 'SO' else value)
    if isinstance(value, bytes):
        value = value.decode()
    elif isinstance(value, np.generic):
        value = value.item()
    return None if value == _NONE_SENTINEL else value


def _dataframe(group: h5py.Group) -> pd.DataFrame:
    """One column per dataset in `group` (subgroups skipped), bytes -> str."""
    return pd.DataFrame({name: _decode(group[name][:]) for name in group
                         if isinstance(group[name], h5py.Dataset)})


def _scalars(group: h5py.Group) -> dict:
    """A group's attrs as a flat dict."""
    return {key: _decode(value) for key, value in group.attrs.items()}


def _time_series(group: h5py.Group) -> pd.Series:
    """The `signal` dataset indexed by the `times` dataset (seconds)."""
    return pd.Series(group['signal'][:], index=group['times'][:])


def _peri_event_matrix(group: h5py.Group) -> xr.DataArray:
    """One (trial, time) dataset per event, stacked to dims (event, trial, time)."""
    events = [name for name in group if name not in _RESPONSE_COORDS]
    return xr.DataArray(
        np.stack([group[name][:] for name in events]),
        dims=['event', 'trial', 'time'],
        coords={'event': events, 'trial': group['trials'][:],
                'time': group['times'][:]},
    )


def _open(eid: str, data_dir: Path | None) -> h5py.File:
    return h5py.File(Path(data_dir or DATA_DIR) / f'{eid}.h5', 'r')


def load_metadata(eid: str, data_dir: Path | None = None) -> dict:
    """Session metadata: eid, subject, dates, session type, and the parallel
    lists `brain_region`, `hemisphere`, `target_NM` (one entry per fiber)."""
    with _open(eid, data_dir) as h5:
        group = h5['metadata']
        return _scalars(group) | {name: _decode(group[name][:]).tolist()
                                  for name in group}


def load_errors(eid: str, data_dir: Path | None = None) -> pd.DataFrame:
    """Every logged processing error, one row each, with the product it hit."""
    frames = []
    with _open(eid, data_dir) as h5:
        errors = h5['errors']
        if 'eid' in errors:
            frames.append(_dataframe(errors))
        errors.visititems(lambda name, obj: frames.append(_dataframe(obj))
                          if isinstance(obj, h5py.Group) and 'eid' in obj
                          else None)
    return (pd.concat(frames, ignore_index=True) if frames else
            pd.DataFrame(columns=['eid', 'error_type', 'error_message',
                                  'traceback', 'product']))


def load_trials(eid: str, data_dir: Path | None = None) -> pd.DataFrame:
    """The trials table, one row per trial; identity in the `trial` column."""
    with _open(eid, data_dir) as h5:
        return _dataframe(h5['trials/table'])


def load_performance(eid: str, data_dir: Path | None = None) -> dict:
    """Behavioral scores (fraction correct, bias, ...) and the contrasts shown."""
    with _open(eid, data_dir) as h5:
        group = h5['trials/performance']
        return _scalars(group) | {'contrasts': group['contrasts'][:].tolist()}


def load_photometry(eid: str, data_dir: Path | None = None) -> pd.DataFrame:
    """Preprocessed GCaMP signal, one column per brain region, time in seconds.

    Bleach-corrected, isosbestic-subtracted, resampled and z-scored. The raw
    GCaMP and isosbestic bands are not stored in these files.
    """
    with _open(eid, data_dir) as h5:
        photometry = h5['photometry']
        return pd.DataFrame({
            region: _time_series(photometry[f'{region}/preprocessed'])
            for region in photometry if 'preprocessed' in photometry[region]})


def load_photometry_qc(eid: str, data_dir: Path | None = None) -> dict:
    """Per region: raw-signal QC metrics, band suffixed on each metric name,
    plus the preprocessing diagnostics `bleaching_tau` and `iso_correlation`."""
    with _open(eid, data_dir) as h5:
        photometry = h5['photometry']
        return {region: _scalars(photometry[f'{region}/raw/qc'])
                | (_scalars(photometry[f'{region}/preprocessed'])
                   if 'preprocessed' in photometry[region] else {})
                for region in photometry if 'raw/qc' in photometry[region]}


def load_responses(eid: str, modality: str = 'photometry',
                   data_dir: Path | None = None) -> dict:
    """Peri-event matrices, label -> DataArray with dims (event, trial, time).

    `modality='photometry'` keys by brain region; `'wheel'` gives the single
    `velocity` label, cut from stimulus onset to each trial's response time and
    NaN-padded after it.
    """
    with _open(eid, data_dir) as h5:
        group = h5[modality]
        return {label: _peri_event_matrix(group[f'{label}/responses'])
                for label in group if 'responses' in group[label]}


def load_wheel(eid: str, data_dir: Path | None = None) -> pd.Series:
    """Wheel velocity, resampled to a regular grid, indexed by time (s)."""
    with _open(eid, data_dir) as h5:
        return _time_series(h5['wheel/velocity/preprocessed'])


def load_peak_velocity(eid: str, data_dir: Path | None = None) -> np.ndarray:
    """Peak absolute wheel speed (rad/s) per trial, stimulus onset to response,
    in the order of the wheel responses' `trial` coordinate."""
    with _open(eid, data_dir) as h5:
        return h5['wheel/velocity/peak_velocity/values'][:]


def load_video_qc(eid: str, data_dir: Path | None = None) -> dict:
    """Camera-clock QC (`times`) and paw-wheel cross-correlation QC (`pose`)."""
    with _open(eid, data_dir) as h5:
        video = h5['video']
        return {name: _scalars(video[f'{name}/qc'])
                | {field: video[f'{name}/qc/{field}'][:]
                   for field in video[f'{name}/qc']}
                for name in ('times', 'pose') if f'{name}/qc' in video}


def load_hmm(eid: str, k: int, data_dir: Path | None = None) -> dict:
    """One DDM-HMM fit with `k` states: {'trials': per-trial state
    probabilities and Viterbi state, 'attrs': run summary and parameters}."""
    with _open(eid, data_dir) as h5:
        group = h5[f'hmm/ddm-k{k}']
        return {'trials': _dataframe(group), 'attrs': _scalars(group)}
