# IBL Neuromodulators

Fiber photometry analysis pipeline for the IBL neuromodulators project. Ingests session metadata and raw signals from Alyx/ONE, applies QC, preprocesses photometry signals, and extracts peri-event neural responses. The signals are genetically encoded calcium indicators (GCaMP), expressed in neuromodulatory populations by crossing a Cre-dependent reporter line to DAT-Cre, DbH-Cre, ChAT-Cre, or SERT-Cre, so each recording measures calcium activity in a genetically defined cell population.

## Setup

This project requires the [IBL unified environment](https://docs.internationalbrainlab.org/02_installation.html#uv-pip-instructions)
with specific development branches of `ibllib` and `ibl-photometry`.

### Fresh install

```bash
# 1. Create and activate a virtual environment
uv venv .venv --prompt ibl --python 3.13
source .venv/bin/activate

# 2. Install IBL packages from the required branches
uv pip install git+https://github.com/int-brain-lab/ibllib@photometry-integration
uv pip install git+https://github.com/int-brain-lab/ibl-photometry@develop

# 3. Install iblnm (editable) with dev tools
uv pip install -e ".[dev]"
```

### Existing IBL environment

If you already have the IBL environment with the correct `ibllib` and
`ibl-photometry` branches:

```bash
uv pip install -e ".[dev]"
```

This installs `iblnm` plus any missing core dependencies (`xarray`,
`statsmodels`, etc.) and dev tools (`pytest`, `ruff`).

### Verify

```bash
pytest                     # run tests
ruff check .               # lint
```

**Docs**: [IBL](https://docs.internationalbrainlab.org/) · [ONE API](https://int-brain-lab.github.io/ONE/)

---

## Pipeline

One script fetches and builds everything. Each session's errors are written
into its H5 `/errors` group, one group per product; the script prints an error
summary rather than writing a separate log file. Only a pass that builds a
product writes that product's errors — an analysis script iterating the store
reads it and leaves it as it found it.

```
download.py → data/sessions/{eid}.h5  (every product, rebuilt every run)
     ↓
metadata/sessions.pqt  (the catalog)
```

```bash
python scripts/download.py                          # build the whole store
python scripts/download.py --workers 4              # in parallel
python scripts/download.py --session-type biased    # one session type
python scripts/download.py --target-NM VTA-DA SNc-DA # one target neuromodulator
```

**Phase one — catalog.** Queries the `ibl_fibrephotometry` project on Alyx
and fetches every session's metadata (subject info, brain regions, hemisphere,
dataset availability), on every run, so the catalog and each session's error
log describe the database as of that run. It then runs the fixups that need
every session at once: filling empty brain regions from the subject's other sessions
and from `metadata/fibers.csv`, normalizing region names, deriving `target_NM`,
and ranking each session within its subject (`day_n`, `session_n`).

**Phase two — products.** Walks each session one modality at a time —
`trials`, `photometry`, `wheel`, `video` — fetching that modality's raw
datasets once, computing every product made from them while they are still in
memory, and rewriting the session's H5 file whole at the end. Every product is
built on every run: nothing is read back from the file, skipped, or compared
against what is already stored. Re-running the script re-downloads all 5525
sessions from Alyx, which is the price of never having to reason about which
stored product was derived from which version of the code.

The order inside a block is the dependency order, and a failure abandons the
rest of its block, so nothing is ever cut from a signal that was never built.
The order *between* blocks matters for the same reason: the response cuts read
the trials table the first block fetched, and the video block's pose QC reads
the wheel velocity the block above it computed.

A failure logs one error against its modality and the next block still runs,
with one exception: a session whose trials table could not be fetched has
nothing else built. Inside the video block, whose three datasets are fetched
independently, a QC step is skipped when a dataset it reads is missing — the
pose check also when the wheel velocity is — and the missing dataset's own
error is the only one logged.
Some checks are non-fatal by design: a corrupted block structure is logged and
then repaired, and a session missing some event times still has its responses
cut on the events that remain.

The three flags all narrow which sessions run, never what is built within one.
`--workers` sets the number of parallel worker processes; `--session-type` and
`--target-NM` restrict the pass to the named `config.SESSION_TYPES` and
`config.VALID_TARGETNMS`.

### Importing DDM-HMM fits

`scripts/import_ddm_hmm.py` writes a collaborator's per-mouse DDM-HMM fits from
`data/ddm-hmm/` into each session's `hmm/ddm-k{K}`. The directory holds the
collaborator's archive unpacked as delivered: `fit_summary.csv` (one run
summary per mouse) and `subjects/{subject}/posteriors.csv` and `params.csv`.
K is the number of `ddm` states in `params.csv`. Run it after every
`download.py`, whose whole-file rewrite erases `hmm`, and whenever new fits
arrive. Each session's `hmm` group is replaced whole, so a session its mouse's
fit no longer holds ends with none. A session with no stored trials, or whose
fit rows disagree with its trials (count, `trial`, contrast, sign-flipped
choice on trials the fit does not call omissions), raises and is skipped with
its file untouched; nothing is logged to the store.

```bash
python scripts/import_ddm_hmm.py                        # every fitted mouse
python scripts/import_ddm_hmm.py --subject ZFM-04019
```

**Analysis scripts build nothing in bulk.** A session missing a product builds
it through that session's `load_*` when the analysis reaches it. With the
download all-or-nothing, that should not happen: an analysis running over a
freshly built store has its data or has an error explaining why not.

## Exporting a subset of the store

`scripts/export_archive.py` packs a filtered part of the store into one zip a
collaborator can read without `iblnm` or the IBL suite. A YAML config names the
sessions and the products:

```bash
python scripts/export_archive.py --write-template dr.yaml   # 1. write a template
# 2. edit dr.yaml
python scripts/export_archive.py dr.yaml                    # 3. writes exports/dr.zip
```

The template lists every `filter_sessions` argument at its default under
`filters`, and every product path under `paths`. Edit the filter values, and
delete the paths the export should not carry. In a path, `*` stands for one
level: a brain region under `photometry/`, a movement channel under `video/`.

**An absent or empty filter is off.** It does not fall back to the default
`filter_sessions` would use, so deleting `qc_blockers` from the config exports
sessions carrying blocking errors. The template is the record of the defaults.

**A session lacking a listed path is exported without it.** To leave such
sessions out, set `drop_incomplete: true`, the config's third key. A session
is then exported only if every listed path finds something in its file, and
the script prints how many sessions each path cost. Use it with a short path
list: few sessions hold every product the template names. It is the one
selection made outside `filter_sessions`, and `recordings.csv` is narrowed to
match.

The archive takes its name from the config and unzips to a single folder:

```
dr/
  sessions/{eid}.h5   # metadata plus the selected paths, one file per session
  recordings.csv      # one row per exported fiber
  h5_loaders.py       # standalone reader, finds sessions/ beside itself
  dr.yaml             # the config that produced the archive
```

`recordings.csv` is `group.recordings` after the filters, deduplication the
last of them, without its list-valued columns. It is the record of which fibers the archive
holds: a session's `metadata` group is copied as stored, and can name a fiber
whose signals a filter left out. Under `photometry/`, only the regions listed
for that session in `recordings.csv` are copied. The reader's docstring shows
how to loop over the table and load each product.

Running the script reads `metadata/sessions.pqt` and the store, and needs no
Alyx connection. An export matching no recording raises and writes nothing.

## Rollups

The store is the source for every analysis. A flat view of it — one row per
session or per recording — is a rollup, and each script that wants one writes
its own from the group methods that build them: `collect_errors`, `collect_qc`
and `collect_pose` on `PhotometrySessionGroup`. There is no shared rollup
script, so a script's flat table is written where it is read and answers to the
filters that script set.

`scripts/download.py` writes `metadata/sessions.pqt`, the session catalog, as
part of its catalog phase.

Every rollup reads through `PhotometrySessionGroup`, so what lands in a file is
what the group's filters admit. The pose table is the slow one: the eight
leftCamera QC labels live only on Alyx and nothing here stores them, so they
cost one REST call per session.

### `dataset_overview.py` — Recording attrition flow

Follows every catalogued recording through one `filter_sessions` call and draws
where each one leaves. It reads `sessions.pqt` through
`PhotometrySessionGroup.from_catalog`, whose store scan supplies the logged
errors, the raw photometry QC and the paw-wheel check, and filters with the
analysis defaults except: every valid target, `EIDS_TO_DROP` kept, and no
performance or contrast filter.

Excluded subjects, invalid targets and histology sessions are counted out before
the starting band. The steps after it, in order: invalid session type,
habituation, passive, other task (advanced, neuromodulator), then the five
`config.QC_BLOCKER_STEPS` entries (missing raw data, not extracted,
insufficient trials, bad trial data, band inversion), photometry QC, and
duplicate session. A recording is counted at the first step that removes it.
The survivors split by session group and then by pose quality: good pose clears
`config.POSE_QC_THRESHOLDS` (`min_peak_val > 0.5`), and a recording with no
stored check counts as no pose.

**Output**: `figures/dataset_overview/`

| File | Content |
|---|---|
| `0_attrition.svg` | Sankey of recordings through each step, with the session-group and pose split at the end |
| `{n}_{stage}.svg` | One session matrix per stage, one row per fiber (`subject region-hemisphere`), colored by session group: the starting band faded, that stage's survivors solid. A (fiber, session) cell holding two sessions shows the earliest |
| `target_overview.svg` | Surviving recordings per target, over `TARGETNMS_TO_ANALYZE` |
| `mouse_overview.svg` | Mice per target, over the same recordings |
| `valid_sessions.svg` | The same recordings, one row per fiber grouped by target, each fiber's sessions packed left in date order with no gaps |

The barplots and `valid_sessions.svg` take each target's `TARGETNM_COLORS`
hue, training sessions faded and proficient ones opaque. The script takes no
arguments: `python -m scripts.dataset_overview`.

It also writes the unified `metadata/errors.pqt`: the scanned error logs plus
the `TrueDuplicateSession` entries deduplication logged.

Every figure is colored by **session group**. `config.SESSION_GROUPS` is an
ordered `{label: {'criteria': ..., 'color': ...}}` dict; `criteria` is
`{column: (operator, value)}` over session-level columns — the `SESSION_SCHEMA`
keys plus `fraction_correct`, `contrasts`, `day_n` and `session_n` — ANDed, with
operators `in`, `>=`, `<=`, `==` and `superset`. `util.label_session_groups`
writes a `session_group` column, giving each session the **last** group it
satisfies, so overlapping criteria still yield one label per session and
`other` where none match. The shipped default is two groups: `training`, and
`proficient` (biased and ephys).

That single label carries four roles at once: the Sankey splits the survivors
by it, the matrix draws one color layer per group, both barplots stack their
segments in `SESSION_GROUPS` order, and `mouse_overview_barplot` counts each
mouse once, in the furthest group where it reaches `min_sessions` sessions.
Grouping only labels the sessions — `SESSION_TYPES_TO_ANALYZE` still decides
which ones survive.

### Analysis scripts

| Script | Purpose |
|---|---|
| `response_encoding.py` | Encoding models, activity ~ task: trial-level response magnitudes, per-recording drop-one OLS with a cross-session swap null, repeated-measures ANOVA on fiber means, and the condition-averaged traces (fibers as units, centered within fiber) — one `config.RESPONSES` window per run (see "The per-session encoding models") |
| `response_behavior.py` | Behavior models, behavior ~ activity: whether pre-stimulus baseline and early stimulus slope predict response time, accuracy and choice on the same trial, per recording with a same-target swap null, pooled per target — one outcome per run (see "The behavior models") |
| `ddm_hmm_cca.py` | DDM-HMM state CCA: per fiber and DDM-HMM state, an OLS fit of the baseline, stimulus and feedback responses, related per target to the states' DDM parameters by canonical correlation (see "The DDM-HMM state CCA") |
| `task_performance.py` | Behavioral characterization: per-session psychometric and response-time features, mixed-model cohort tests, and leave-one-mouse-out cohort decoding (see "The behavioral characterization") |
| `qc_overview.py` | QC metric distributions (histograms, violins, PCA, temporal trends) |
| `video.py` | Video QC pipeline (timestamps, dropped frames, pin state) |
| `session_viewer.py` | Interactive single-session viewer (raw + preprocessed + PSTHs) |
| `example_session.py` | Annotated example of loading and plotting a session |

---

## PhotometrySession

`PhotometrySession` wraps a row from `sessions.pqt` and provides methods for loading, validating, preprocessing, and extracting responses. It extends `PhotometrySessionLoader` from `brainbox.io.one`.

Data attributes are lazy-loaded: `trials`, `photometry`, `photometry_responses`,
`wheel_position`, `wheel_velocity` and the rest do not exist on a freshly
constructed session, and are created by the explicit method call that fills
them. Reading one before then raises `AttributeError` rather than handing back
an empty value that looks like data.

### Loading from ONE

```python
import pandas as pd
from one.api import ONE
from iblnm.config import SESSIONS_FPATH
from iblnm.data import PhotometrySession

one = ONE()
df_sessions = pd.read_parquet(SESSIONS_FPATH)
session_row = df_sessions.iloc[0]

ps = PhotometrySession(session_row, one=one)
ps.load_trials()          # → ps.trials (adds trial, stim_side, contrast, signed_contrast)
ps.load_performance()     # → ps.performance, behavioral scalars from the trials
ps.load_photometry()      # → ps.photometry['GCaMP_preprocessed']
ps.load_raw_photometry()  # → ps.photometry: {'GCaMP': ..., 'Isosbestic': ...}
```

`load_photometry` returns the *preprocessed* signal and `load_raw_photometry`
the raw bands. They are separate methods on purpose: one method returning
either would let an analysis run on raw data without saying so.

### Loading from HDF5

If the pipeline has already run, load preprocessed data from disk:

```python
from iblnm.config import SESSIONS_H5_DIR

ps = PhotometrySession(session_row, one=one)
ps.load_h5(SESSIONS_H5_DIR / f'{ps.eid}.h5')
# → ps.photometry['GCaMP_preprocessed'], ps.trials, ps.photometry_responses,
#   ps.movement_responses, ps.wheel_position, ps.wheel_velocity,
#   ps.wheel_responses
```

### Validation

Each method raises a typed exception on failure. In scripts, pass an `exlog` list to log errors instead of raising (see Error Handling below).

```python
ps.validate_trials_in_photometry_time()  # raises TrialsNotInPhotometryTime
ps.validate_n_trials()                   # raises InsufficientTrials
ps.validate_event_completeness()         # raises IncompleteEventTimes
ps.validate_block_structure()            # raises BlockStructureBug
```

### QC

```python
ps.load_neurophotometrics_qc()  # → ps.neurophotometrics_qc, a flat
                                #   {metric: value} for the source table
ps.validate_qc()                # raises QCValidationError on a non-zero
                                #   n_band_inversions or n_early_samples
ps.load_photometry_qc()         # → ps.photometry_qc, sliding-window signal
                                #   quality per region
```

QC is a product like any other: each load method reads the stored group when
there is one and scores the signal when there is not, writing the result.
`run_neurophotometrics_qc` and `run_photometry_qc` are the scoring half,
callable directly when the raw is already on the session and a rescore is what
you want.

`ps.photometry_qc` maps a brain region to a flat `{metric: value}` dict. QC is
split per region but not per band, so the band is suffixed into the metric name:
`n_unique_samples_GCaMP`, `n_unique_samples_Isosbestic`.

`run_photometry_qc` scores each metric over 120 s windows and reduces them with
`config.QC_SLIDING_AGG` — the 10th percentile for `n_unique_samples`, so a
recording is judged by its worst windows rather than its average, and the mean
for the rest. The metrics in `config.QC_UNDETRENDED_METRICS` are scored in their
own pass with detrending off; detrending leaves every sample of a window a
distinct float, which would pin `n_unique_samples` at 1.0 on any signal.

### Preprocessing and response extraction

```python
from iblnm.config import RESPONSE_EVENTS

ps.load_photometry()  # bleach → isosbestic → resample to 30 Hz → zscore
                      # → ps.photometry['GCaMP_preprocessed'], written into
                      #   photometry/{region}/preprocessed

ps.load_responses('photometry', events=RESPONSE_EVENTS)
# → ps.photometry_responses: dict[str, xr.DataArray] keyed by brain region,
#   each DataArray has dims (event, trial, time). Read from H5 when stored,
#   cut and written when not.

ps.save_h5()  # saves all available data groups
```

The load methods are not pure readers. Each reads in order — the attribute the
session already holds, else the stored product, else fetch and build — and
writes what it built, so `load_photometry` on a session with nothing cached
fetches from Alyx, preprocesses, and leaves the result on disk. A second call
costs nothing and never reads back what the first one wrote.

Underneath each `load_*` sit a `fetch_*` that only queries Alyx and an
`extract_*` or `run_*_qc` that only computes — `extract_preprocessed_photometry`
here, `extract_wheel_velocity` for the wheel, `extract_movement_signals` for the
video channels. `scripts/download.py` calls that pair directly and never calls a
`load_*` at all: the build fetches its raw materials, holds them on the session,
and processes them, rather than reading the store halfway through writing it. A
session at a prompt is better served by `load_*`.

The video modality follows the same shape, with three raw products instead of
one because its three datasets are fetched — and fail — independently:

```python
ps.load_camera_times()   # video/times, the per-frame clock; required
ps.load_pose()           # video/pose, the LightningPose keypoints
ps.load_motion_energy()  # video/motion_energy, the per-frame ROI scalar

ps.load_responses('video')
# → dict keyed by movement channel ('paw', 'nose', 'tongue_speed',
#   'tongue_likelihood', 'motion_energy'), same (event, trial, time) dims
```

A missing pose or motion energy is logged against its own product and leaves
the other channels intact; only missing camera times blocks the modality.
Underneath, `extract_responses` is the cutting engine that `load_responses`
calls, and it takes any `label -> pd.Series` mapping — for video that mapping
is the `video/{label}/preprocessed` channels, resampled to `POSE_FS`.

The window end may instead name a trials column, giving each trial its own
endpoint — the cut the wheel needs, from stimulus onset to that trial's
choice:

```python
ps.load_responses('wheel')   # events=['stimOn_times'],
                             # window=(0.0, 'response_times')
# → {'velocity': DataArray}; trials share one time axis spanning to the
#   longest trial, each NaN-padded from its own choice onward
```

Every channel carries the full event axis. A channel's own response event is
`config.LABEL2EVENT[label]`; its baseline is the `stimOn_times` cell over
`BASELINE_WINDOW`. Both are read-time selections, not separate stored arrays.

### Working with responses

Response transforms operate on a single region's DataArray at a time:

```python
region_responses = ps.photometry_responses['VTA']  # dims: (event, trial, time)

# Baseline subtraction (mean of [-0.1, 0] window)
responses = ps.subtract_baseline(region_responses)

# Blank each event's samples from every named following event onward. A plane
# is never masked at its own event, so the feedback-locked cut stays whole.
responses = ps.mask_subsequent_events(region_responses, ['feedback_times'])
```

### Task performance

```python
perf = ps.extract_performance()
# {'n_trials': 642, 'contrasts': [0.0, 6.25, ...], 'fraction_correct': 0.81,
#  'fraction_correct_easy': 0.94, 'nogo_fraction': 0.02,
#  'median_response_time': 0.42}
# biased/ephys sessions also carry zero_contrast_bias_shift
```

---

## PhotometrySessionGroup

`PhotometrySessionGroup` is the central class for all multi-session analyses. It manages session-level filtering and recording-level explosion internally.

### Design principles

- **Constructor takes session-level DataFrames.** List columns (`brain_region`, `hemisphere`, `target_NM`) are kept intact. Explosion to one-row-per-recording happens via `explode_recordings()`.
- **`filter_sessions` filters at the session level** by session type, excluded subjects, QC error types, and target-NM values. Sessions where none of their target_NM entries match are dropped. The target-NM and `photometry_qc` filters additionally cut individual recordings, leaving the rest of their session in scope.
- **`explode_recordings` produces recording-level rows** from the filtered sessions, trimming to only valid target_NM entries and adding `fiber_idx`.
- **`from_catalog` handles the full pipeline**: load parquet, validate parallel lists, filter sessions, explode recordings.
- **Lazy analysis attributes.** `events`, `response_features`, `similarity_matrix`, and `decoder` start as `None` and are populated by explicit method calls.
- **Iterable.** `for rec, ps in group` yields `(recording_row, PhotometrySession)` pairs. Sessions are cached by eid so loading an H5 once serves all regions.

### Usage

```python
from iblnm.config import SESSIONS_FPATH
from iblnm.data import PhotometrySessionGroup
from iblnm.io import _get_default_connection

one = _get_default_connection()

# Load, filter, and explode in one step
group = PhotometrySessionGroup.from_catalog(
    SESSIONS_FPATH, one=one,
    session_types=('biased', 'ephys'),
)
```

### Analysis methods

```python
# Trial-level response magnitudes (one row per recording × event × trial)
group.get_response_magnitudes()
# → group.response_magnitudes (DataFrame)

# Response feature vectors (one row per recording, columns = condition labels)
group.get_response_features(nan_handling='drop_features')
# → group.response_features (DataFrame indexed by (eid, target_NM))

# Pairwise cosine similarity between recordings
group.response_similarity_matrix()
# → group.similarity_matrix (DataFrame)

# Decode target-NM from response vectors (logistic regression with LOSO CV)
group.decode_target()
# → group.decoder (Decoder with .accuracy, .confusion, .coefficients, .contributions)
```

### Filtering and subsetting

```python
# fraction_correct and contrasts come from each session's trials/performance
# product; without this call min_performance and required_contrasts have no
# column to read and skip themselves, keeping sessions they should drop.
group.load_performance()

# Standard filters (all parameters optional, default to config values)
group.filter_sessions(
    session_types=('biased', 'ephys'),
    exclude_subjects=['excluded_mouse'],
    qc_blockers={'MissingRawData', 'QCValidationError'},
    targetnms=['VTA-DA', 'DR-5HT'],
    # Recording-level: each recording's stored raw QC must clear every
    # threshold, so a session keeps its passing regions and loses the rest.
    # A recording with no stored QC has nothing to compare and fails.
    photometry_qc={'n_unique_samples_GCaMP': ('>=', 0.005),
                   'n_unique_samples_Isosbestic': ('>=', 0.005)},
    # Session-level, off by default: thresholds on the paw-wheel timing check,
    # columns of `group.recordings`. `min_peak_val` is the weakest third's
    # peak correlation and `abs_lag` the largest lag of the three, in seconds.
    # A session with no stored check fails.
    pose_qc={'min_peak_val': ('>=', 0.5), 'abs_lag': ('<=', 0.055)},
    # Last step, on by default: one session per (subject, day_n) among those
    # every other filter kept, the earliest start_time winning.
    deduplicate=True,
)
# Per-step masks in flow order, and the recordings left after any one step
group.filter_masks
group.recordings_after('photometry_qc')

# Boolean mask
group.filter(group.recordings['NM'] == 'DA')

# Indexing
rec, ps = group[0]  # first recording
```

### Iteration

```python
for rec, ps in group:
    # rec: pd.Series (recording metadata)
    # ps: PhotometrySession (cached by eid, loads H5 on first access)
    ps.load_h5(h5_path)
    ...
```

---

## Error Handling

The `@exception_logger` decorator is the central pattern for batch processing. Functions decorated with it accept an optional `exlog` parameter:

- **Without `exlog`**: exceptions propagate normally (used in tests)
- **With `exlog=[]`**: exceptions are caught, logged as dicts, and the original row is returned so the pipeline continues

```python
from iblnm.validation import exception_logger, InvalidBrainRegion

@exception_logger
def validate_brain_region(session):
    ...
    raise InvalidBrainRegion(...)

# In scripts — errors logged, pipeline continues:
error_log = []
df = df.apply(validate_brain_region, axis='columns', exlog=error_log)

# In tests — errors raised:
with pytest.raises(InvalidBrainRegion):
    validate_brain_region(bad_session)
```

Error log entries follow the schema: `['eid', 'error_type', 'error_message',
'traceback', 'product']`. `product` names the stored product whose
build raised — `ps.log_error(e, product='video/pose')` — and decides which
`errors/{product}` group the entry is saved under. It is None for failures not
attributable to a single product, which land in the `errors/` root.

Downstream scripts read each session's errors from its H5 `/errors` group —
`from_catalog(..., h5_dir=...)` scans them into a `logged_errors` column (via
`group.collect_session_errors()`) — and filter sessions based on which error
types are present, rather than re-validating.

---

## Data Files

### `metadata/sessions.pqt` — one row per session

| Column | Type | Description |
|---|---|---|
| `eid` | str | Alyx session UUID |
| `subject` | str | Mouse name |
| `start_time` | str | ISO 8601 session start |
| `session_type` | str | training / biased / ephys / habituation / histology |
| `NM` | str | Neuromodulator: DA, 5HT, NE, ACh |
| `brain_region` | list[str] | Recording targets, e.g. `['VTA', 'SNc']` |
| `hemisphere` | list[str] | Hemisphere per region, e.g. `['l', 'r']` |
| `target_NM` | list[str] | Combined labels, e.g. `['VTA-DA', 'SNc-DA']` |
| `lab` | str | Recording lab |
| `day_n` | int | Days since subject's first session |
| `session_n` | float | Session index (dense rank within subject) |
| `session_length` | float | Duration in seconds |
| `strain`, `line`, `genotype` | str | Mouse genetics |
| `datasets` | list[str] | ALF dataset paths available on ONE |

`brain_region`, `hemisphere`, and `target_NM` are parallel lists that must always have matching lengths. To get one row per recording, explode all three together: `df.explode(['brain_region', 'hemisphere', 'target_NM'])`.

### `results/response_encoding/{window}/` — one directory per analysis window

`scripts/response_encoding.py` takes a mandatory `config.RESPONSES` key —
`baseline`, `stimulus` or `feedback` — and analyses that window alone:

```bash
python -m scripts.response_encoding stimulus --process  # fit and write every table, draw nothing
python -m scripts.response_encoding stimulus --plot     # draw from what --process wrote
python -m scripts.response_encoding stimulus            # process, then plot
```

The analysis scripts follow one rule: a script draws only figures of its own
results. `--process` computes and saves every result table and draws nothing;
`--plot` reads the saved tables and draws, computing no table and opening no
session file; no flag does both. The two flags together are an error. Figures
that combine several analyses are outside the rule.

The entry supplies the event, the measured window, whether the pre-event
baseline is subtracted, the events past which samples are masked, the
ANOVA design (one factor, unsigned contrast at 0, 6.25, 12.5, 25 and 100%) and
the trials it runs on (`ANOVA_trials`, correct trials only — a row filter, not
a factor). Its tables, its `anova_subject_means.csv`, the per-target
drop-one test `ols_models_target.csv`, the event-triggered averages'
per-recording condition means `trace_cells.parquet` and a `config.json`
holding the entry itself go to `results/response_encoding/{window}/`; its
figures to `figures/response_encoding/{window}/`. Nothing compares windows, so a run leaves every
other window's outputs untouched.

### `results/response_encoding/{window}/response_magnitudes.parquet` — one row per (recording x event x trial)

Recording keys and the response magnitude, with the trial-level task and
movement columns beside them: there is no second trial-level table and no join
at read time. Written uncoded, carrying the trials the models were fitted on —
the session's own trial mask, set by `PhotometrySession.filter_trials` — so a
reader takes the rows as given rather than re-deriving a selection. Trial-level
values repeat across a session's recordings and events.

| Column | Type | Description |
|---|---|---|
| `eid` | str | Session UUID |
| `subject` | str | Mouse name |
| `session_type` | str | biased / ephys |
| `NM` | str | Neuromodulator |
| `target_NM` | str | Target-NM label |
| `brain_region` | str | Recording target |
| `hemisphere` | str | l / r |
| `event` | str | stimOnTrigger_times / feedback_times |
| `trial` | int | Trial index |
| `response` | float | Mean signal over the run's window, as `{window}/config.json` records it |
| `masked_fraction` | float | Fraction of that window masked at the next event |
| `contrast` | float | Unsigned stimulus contrast |
| `stim_side` | str | left / right |
| `side` | str | Stimulus side relative to the fiber: contra / ipsi |
| `feedbackType` | float | 1 reward / -1 punishment |
| `choice` | float | -1 left / 0 no-go / 1 right |
| `choice_side` | str | Chosen side relative to the fiber: contra / ipsi |
| `response_time` | float | choice (`response_times`) - stimOn (seconds) |
| `reaction_time` | float | firstMovement - stimOn (seconds) |
| `probabilityLeft` | float | Block probability |

### `results/response_encoding/{window}/masking_diagnostics.parquet` — one row per (target_NM x event x contrast x feedbackType)

How much of the response window each trial type kept. Masking removes the
samples after the next event, so it takes more of the window on fast trials,
and fast trials are more common at high contrast — read this beside any
contrast-dependent result. Counted over the modeling trials, including the
ones whose window was masked end to end and whose magnitude is therefore NaN.

| Column | Type | Description |
|---|---|---|
| `target_NM` | str | Target-NM label |
| `event` | str | stimOnTrigger_times / feedback_times |
| `contrast` | float | Unsigned stimulus contrast |
| `feedbackType` | float | 1 reward / -1 punishment |
| `n_trials` | int | Trials in the cell |
| `masked_fraction_mean` | float | Mean proportion of the window masked |
| `pct_any_masked` | float | % of trials with any masked sample |
| `pct_fully_masked` | float | % of trials with every sample masked |
| `pct_move_in_window` | float | % of trials whose `reaction_time` is inside the window |

### The per-session encoding models

`scripts/response_encoding.py` fits one OLS model per recording in the run's
window: the window mean of the GCaMP response against the task variables
defined by then, one interaction, and controls. The formulas are in
`config.py`, keyed by window, and the rules deciding what enters each are
written once, in the comment above them (see also "Statistical design
decisions"):

| Window | Full model | Tested mains | Tested interaction | Controls |
|---|---|---|---|---|
| `baseline` | `config.BASELINE_ENCODING_FORMULA` | `log_iti` | none | `trial_number` |
| `stimulus` | `config.STIMULUS_ENCODING_FORMULA` | `log_iti`, `contrast`, `side` | `contrast:side` | `mean_speed`, `choice_side`, `log_response_time`, `trial_number` |
| `feedback` | `config.FEEDBACK_ENCODING_FORMULA` | `log_iti`, `contrast_correct`, `contrast_error`, `side`, `reward` | `side:reward` | `trial_number` |

The `baseline` and `stimulus` windows are both aligned to stimulus onset,
which is why the tables are keyed by window rather than by event. Accuracy
enters only as `reward`, at feedback. Behavior (the wheel, the choice, the
response time) and trial history are never tested; reaction time,
`previous_outcome`, the block side and the quiescence period enter no model.
Trials are go trials with a response time above `config.MIN_RESPONSE_TIME`
and a complete contrast, side, outcome, choice and `iti`
(`MODEL_TRIAL_CRITERIA`), and, where a formula holds it, a complete
`mean_speed`.

Coding comes from `config.PREDICTOR_TRANSFORMS`, through
`PhotometrySession.code_predictors`, with the two lateralized columns derived
by `iblnm.task.add_relative_contrast` relative to the recording fiber's
hemisphere. `iti` and `previous_outcome` are added to the trials by
`PhotometrySession.extract_trial_timings`.

| Regressor | Coding |
|---|---|
| `contrast` | log2 of percent contrast, 0% clamped to 0, then mean-centered |
| `side` | stimulus side: contra +0.5, ipsi -0.5 |
| `reward` | `feedbackType`: correct +0.5, error -0.5 |
| `contrast_correct`, `contrast_error` | the centered `contrast` on correct (error) trials, 0 on the others; both share the frame's mean contrast as zero, so `reward` is the correct - error difference at that contrast |
| `log_iti` | log10(stimOn - previous trial's `feedback_times`), mean-centered |
| `choice_side` | control: chosen side, contra +0.5, ipsi -0.5 |
| `log_response_time` | control: log10(`response_times` - stimOn), mean-centered |
| `mean_speed` | control: mean absolute wheel velocity over the run's `config.RESPONSES` window, masked at its `masking_events` as the photometry measure is, from the stored wheel cut at fit time (`PhotometrySession.window_mean_speed`), mean-centered |
| `trial_number` | control: the within-session `trial` index, mean-centered |

Centering is within the frame handed to `code_predictors`, one recording for
these fits, so every main effect is read at that recording's own mean rather
than at a raw zero no trial reaches. The deviation coding of the binary
regressors means a main effect is the average over its two levels and an
interaction is a difference of slopes between them, with no reference level.

At feedback the contrast slope is split by outcome rather than tested as
`contrast` plus `contrast:reward`. The two parametrizations span the same
design, but the split reads directly as the question asked of a feedback
response: how activity scales with contrast after a reward, and after an
error.

#### Drop-one labels

`config.RESPONSE_DROPPED_TERMS` holds one label table per window, and each
table maps a label to a pair of models: a reference
formula and the terms removed from it to build the label's reduced model. The
label's unique contribution is the R2 of its reference minus the R2 of its
reduced model, and the label is the unit of identity downstream: the
`predictor` value in the OLS output table, the figure filename and the plot
label. Nothing derives a label's reference or term list from its name, and the
code loops over labels without knowing how many distinct references there are;
each distinct formula is fitted once per recording.

- A **main-effect label** (`contrast`) names its window's main-effects model
  (`config.STIMULUS_MAIN_EFFECTS_ENCODING_FORMULA` or
  `config.FEEDBACK_MAIN_EFFECTS_ENCODING_FORMULA`: the regressors, the
  controls and no interaction; at baseline the one model) and drops itself. Its delta-R2 is what that regressor adds to
  the others and the controls.
- An **interaction label** is spelled exactly as the term (`contrast:side`),
  names its window's full model and drops that one
  term, leaving both of its mains standing. Its delta-R2 is therefore the
  variance that no additive combination of the two predictors can explain.

Every quantity on a row of the OLS output table comes from that row's own pair
of models. `r2_reference` and `r2_reference_adj` are the R2 of the label's
reference, so they hold the main-effects model's R2 on a main-effect row and
the full model's on an interaction row; `coef` and `coef_se` are the label's
weight in its reference.

The table is `results/response_encoding/{window}/ols_models.parquet`, one row
per recording x label, with the columns of `config.OLS_PERSESSION_COLUMNS`:

| Column | Holds |
|---|---|
| `eid`, `subject`, `target_NM`, `brain_region`, `event`, `predictor` | the row's identity; `predictor` is the drop-one label |
| `n_trials` | trials fitted |
| `r2_reference`, `r2_reference_adj` | R2 of the label's reference model |
| `delta_r2`, `delta_r2_adj` | reference less reduced, raw and adjusted |
| `likelihood_ratio` | the tested statistic, n · log(RSS reduced / RSS reference) |
| `null` | the swapped likelihood ratio from every scorable donor, a list column |
| `null_delta_r2` | the same swapped fits' ΔR², parallel to `null`, a list column |
| `coef`, `coef_se` | the label's weight in its reference |
| `n_donors` | donors admitted, by scope and by length |

It holds no `p_value` and no `q_value`: nothing is tested per recording.

The key and the value do different jobs, which is why a label cannot be renamed
to something biological. The value names the reference and lists the terms
deleted from it, so it defines the two fits. The key names the column swapped
out in the permutation test: `analysis.permutation_null_likelihood_ratio` splits it on
`':'` and reads the donor session's columns of those names, so it must be an
exact regressor name. A biological name belongs in a display lookup, not in this
dict.

#### Statistical design decisions

Each entry is a settled choice and the source it rests on.

- **A window tests every task variable defined by that point in the trial,
  and nothing later.** The inter-trial interval is set before stimulus onset;
  contrast and side once the stimulus is up; the outcome once feedback is
  delivered. So the baseline tests `log_iti` alone, stimulus onset adds
  `contrast`, `side` and `contrast:side`, and feedback adds the outcome and
  `side:reward`.
  Behavior (the wheel, the choice, the response time) and trial history are
  never tested: they are things the activity may cause, or share a cause
  with, rather than task variables it encodes. Accuracy is not a control
  before feedback either: outcome-related variability before then is part of
  the contrast response. The overlap of `log_iti` with the previous outcome
  (an error adds a timeout) is accepted; `previous_outcome` is in no encoding
  model.
- **A variable is a control only where it may affect the activity and
  correlates with a tested term.** Controls are main effects held in every
  model, reference and reduced alike, never dropped, swapped, scored or put in
  an interaction. They are fitted together with the task terms rather than
  regressed out of the signal first, because regressing them out first would
  credit them with all the variance they share with the task terms, and the
  drop-one values would then understate those terms by the overlap.
  `trial_number` absorbs residual photobleaching drift in every window, and
  it is the only control at baseline and at feedback, where the movement is
  over. `choice_side` is no feedback control: there it equals `side` times
  the outcome. At stimulus onset the movement is underway on fast trials and
  shapes the calcium signal, so three more controls keep it off the task
  terms: `mean_speed`,
  how fast the wheel turned during the fitted window, unsigned so
  turns in opposite directions do not cancel; `choice_side`, the direction of
  the turn, without which activity tied to it would be credited to `side`,
  which matches the turn on every correct trial; and `log_response_time`,
  without which faster responses at high contrast would be credited to
  `contrast`. `mean_speed` is measured over the samples the photometry measure
  averages — the run's window, masked at the same events — not from first
  movement to the choice, so it controls the movement inside the window only.
  Response time, not reaction time, is the one timing, matching the DDM-HMM
  fits.
- **ΔR² is a unique contribution.** A label's drop-one ΔR² is the variance no
  other term in the model can explain, what Darlington (1968) called a
  regressor's "usefulness" (Grömping 2007, section 1). Variance two correlated
  regressors could each explain appears in neither drop, so the values do not
  sum to the model's R². Significance is compared across regressors; relative
  magnitude is not, because regressors differ in how much of their variation is
  shared.
  Grömping U (2007). Estimators of relative importance in linear regression
  based on variance decomposition. *The American Statistician* 61:139-147.
  doi:10.1198/000313007X188252
- **Main effects are scored against a main-effects-only model.** A main
  effect is assessed in models that carry none of its interactions, and an
  interaction in models that carry both of its parent main effects: the
  marginality principle.
  Nelder JA (1977). A reformulation of linear models. *Journal of the Royal
  Statistical Society, Series A* 140:48-77. doi:10.2307/2344517
- **The stimulus and feedback windows test one interaction each.**
  `contrast:side` is tested at
  stimulus onset only. At feedback the contrast-by-outcome product is carried
  by the split slopes, and `side:reward` tests whether the outcome response
  differs between contra and ipsi stimuli. Controls enter without
  interactions.
- **The p-value comes from the cross-session swap null, never from a
  formula.** The F and likelihood-ratio tests read a p-value off a reference
  distribution that assumes independent trials. Trials within a session are
  not independent: the calcium signal and the behavior both drift slowly, and
  two slowly drifting series correlate by chance far more often than the
  formula allows, so its p-values run small. The swap null replaces a
  regressor with the same regressor from another session, which keeps its
  trial-to-trial structure and removes only its relation to this session's
  signal. Harris evaluates ten candidate remedies on simulated data and finds
  two that hold the false-positive rate, both built on whole sessions as the
  exchanged unit.
  Donors are sessions of other mice only, never the focal session's own mouse
  (`donor_scope='exclude_subject'`). Chance then means the same thing for
  every session: a pattern common to other mice's sessions. Allowing a mouse's
  own sessions would define chance partly by its own habits for a mouse with a
  hundred sessions and hardly at all for one with three. Same-mouse donors
  alone would be the stricter control, but a three-session mouse has two. The
  limit is that a session pattern particular to one mouse, shared by its
  behavior and its signal, is not removed and can count as an effect.
  The observed fit and every swapped fit use the same trials of the focal
  session. A session is analyzed on its first 1000 trials at most
  (`config.MAX_TRIALS_PERSESSION`), and its donors are the other-mouse
  sessions holding at least as many trials as that analyzed stretch, each
  contributing its first trials of the same count. Cutting the focal session
  to a shorter donor's length for the swapped fit alone would measure chance
  on fewer trials, and on an earlier part of the session, than the observed
  value. The cap shortens about 8% of sessions and removes about
  1% of trials, and leaves every session roughly 40 donors or more. That is
  enough because a session's donors supply only its chance level and the
  values the system-level resampling picks from; the test's resolution is set
  by the number of resamples, not by the donor count.
  Harris KD (2020). Nonsense correlations in neuroscience. *bioRxiv*.
  doi:10.1101/2020.11.29.402719
- **The tested statistic is the likelihood ratio; ΔR² is the reported effect
  size.** For least squares the likelihood ratio
  of the full model over the reduced one is n · log(RSS reduced / RSS full),
  with n the trial count and RSS the residual sum of squares. Within one
  recording it ranks the null draws exactly as ΔR² and F do, so a recording's
  p-value does not depend on the choice. Across recordings it does: under no
  effect ΔR² is larger and more scattered in a short or noisy session, while
  the likelihood ratio has about the same distribution in every session.
  Adjusted R² removes the first of those, the raised chance level, and not the
  second. A statistic whose null distribution does not depend on such
  session-specific quantities is called pivotal, and Winkler et al. recommend
  one for permutation tests. Likelihood ratios from independent sessions also
  add, the sum being the likelihood ratio for the term across those sessions
  with a separate coefficient in each. ΔR² stays the plotted quantity because
  it states how much variance a term explains, which the likelihood ratio does
  not.
  Winkler AM, Ridgway GR, Webster MA, Smith SM, Nichols TE (2014). Permutation
  inference for the general linear model. *NeuroImage* 92:381-397.
  doi:10.1016/j.neuroimage.2014.01.060
- **One formal test per system, and an interval beside it** (see
  "Significance grains" below). No
  single-session and no single-mouse significance is computed. A session
  supplies a likelihood ratio and its swapped values, and is otherwise only
  the unit the model is fitted on.

  Both parts describe one number per target x window x term: the sessions'
  values pooled across mice by random-effects meta-analysis, with a mouse in
  the place of a study. Each mouse's mean over its sessions is weighted by
  1 / (v + tau2), where v is the variance of that mean and tau2 the variance
  between mice. A mouse with more sessions has a smaller v and so counts for
  more, but never for more than 1 / tau2, so no mouse dominates once mice
  differ. With tau2 at zero the weights follow session count; with tau2 large
  every mouse counts the same. tau2 is estimated by the Paule-Mandel method,
  one of
  the two that the Cochrane Handbook and Veroniki et al. recommend over the
  original DerSimonian-Laird formula. The other, restricted maximum
  likelihood, gave the same pooled values on simulated data shaped like these
  cohorts but failed to converge in up to 0.8% of datasets with five or six
  mice, and it assumes normally distributed mouse values. Only
  the pooled value is taken from the method; its formula-based p-value and
  interval are not used, which is where its documented weakness with few
  studies lies. What remains of that weakness is that tau2, and so the
  weights, are imprecise with five to nine mice.

  v departs from the textbook in one respect. Meta-analysis takes each study's
  variance from that study's own data. Here v is the session variance pooled
  over all of a target's mice, each session measured from its own mouse's
  mean, divided by that mouse's session count. The assumption is that sessions
  vary by about the same amount within every mouse of a target. The reason is
  that mice enter with as few as three sessions, and a variance from three
  values is not an estimate: three sessions that happen to agree would make
  that mouse look more certain than one with fifty, and a bootstrap resample
  that draws one session three times gives a variance of zero and an infinite
  weight. With the pooled variance a mouse's certainty depends on its session
  count alone.

  | | Test | Interval |
  |---|---|---|
  | Says | the mice carry the term beyond chance, whichever of them are drawn | how far the effect size moves under another draw of mice and sessions |
  | Pooled over | the likelihood ratios | delta-R2 less the mean of the session's swapped delta-R2, as plotted |
  | Resampled | mice with replacement, then each drawn mouse's sessions with replacement; for each drawn session, its observed value and one swapped value | the same draw of mice and sessions, observed values only |
  | Read off | p-value: fraction of resamples in which the pooled swapped value reaches the pooled observed value | the middle 95% of the resampled pooled values |

  The pooling, weights included, is recomputed in every resample of either
  kind. Both resample mice, because the random-effects weights already treat
  the mice as a sample from a population: tau2 is the variance between them.
  A test that held the mice fixed and drew only the swapped values would ask
  whether these sessions, taken together, beat their swaps. One mouse with a
  large effect, or a small effect over a hundred sessions, passes that, so
  terms with an interval spanning zero came out significant. Resampling the
  mice in the test makes an effect held by a few mice fail in the resamples
  that leave them out. With five to nine mice the resamples are few in
  kind, so p-values and intervals both run somewhat small.

  The effect size is measured above the swap null rather than above zero.
  A swapped-in task sequence of the same structure, unrelated to the
  session's signal, still explains some variance: about 0.002 ΔR² for every
  response label, and more for the Firth-penalized logistic fits, whose
  penalty grows with each column added. Raw ΔR² carries that share, so every
  label sat above zero whether it was encoded or not. Subtracting each
  session's mean swapped value puts zero where the test's null is.

  The figure for one target x window x term is a violin over sessions, one dot
  per mouse, a marker at the pooled value colored by the test, and the
  interval.
  DerSimonian R, Laird N (1986). Meta-analysis in clinical trials. *Controlled
  Clinical Trials* 7:177-188.
  Veroniki AA, Jackson D, Viechtbauer W, et al. (2016). Methods to estimate the
  between-study variance and its uncertainty in meta-analysis. *Research
  Synthesis Methods* 7:55-79. doi:10.1002/jrsm.1164
  Saravanan V, Berman GJ, Sober SJ (2020). Application of the hierarchical
  bootstrap to multi-level data in neuroscience. *Neurons, Behavior, Data
  Analysis, and Theory* 3(5):1-25. arXiv:2007.07797
- **Correction is light and reporting is complete**
  (`config.PERSESSION_FDR_GROUP_COLS`). The test's p-values
  are corrected by the Benjamini-Hochberg false discovery rate within each
  target x window, the main effects as one family and the interactions as
  another (one main at baseline; three and one at stimulus onset; five and
  one at feedback). A family is what one figure shows and what one conclusion
  rests on: which main effects, or which interactions, matter for one system
  in one window. A family of one test is uncorrected. Targets are
  not corrected against each other because they are different mice answering
  different questions, as separate experiments are. Windows are not corrected
  against each other either. Across the 25 families of the five analysed
  targets a few false positives are therefore expected among the 55 tests,
  and nothing here controls their number. What makes that acceptable is that every test is reported, passed or
  not, with its exact p-value, its corrected value and its effect size, so a
  small effect at p = 0.03 is visible as such. The family was fixed before any
  result was seen. The smallest reportable p-value is 1 / (resamples + 1).
  Benjamini Y, Hochberg Y (1995). Controlling the false discovery rate: a
  practical and powerful approach to multiple testing. *Journal of the Royal
  Statistical Society, Series B* 57:289-300.
- **Single-term models are a check held in reserve, not run.** A term that is
  not significant may contribute nothing, or its contribution may be shared
  with a correlated term and so appear in neither drop. The two are told apart
  by fitting the term without its competitors: for a main effect, the R² of a
  model holding that regressor alone; for an interaction, the R² gained by
  adding that one interaction to the main-effects-only model. A term that
  explains variance there but not in its drop is shared, not absent. Run it
  for a term whose absence is itself a claim, `side` first, since it
  overlaps the `choice_side` control most. The value is not a strict upper bound, and it
  credits the term with whatever its correlates explain, which is why it is
  not the reported measure. Grömping (2007, section 3.1) gives the algebra: a
  regressor alone in the model captures its unique variance and the whole of
  the variance it shares.

#### Significance grains

Each recording stores its likelihood ratio beside its own cross-session swap
null of it, and is not tested on its own. Significance is computed at one
grain, the target: one row per `(target_NM, window, event, predictor)`
(`data.assemble_pvalue_table`, through `scripts/response_encoding.py →
target_pvalue_table`; the event rides along for the figure layout). The cell's observed value is
`analysis.random_effects_pooled_value` over its recordings' likelihood ratios,
grouped by mouse. One resample (`analysis.bootstrap_pooled_pvalue`) draws
mice with replacement, then each drawn mouse's recordings with replacement,
and pools two things over that draw the same way, weights recomputed: the
drawn recordings' observed likelihood ratios, and one swapped likelihood
ratio per drawn recording from its stored null. The p-value is the share of
resamples in which the swapped pool reaches the observed pool, over
`config.PERSESSION_N_RESAMPLES` resamples seeded by
`config.PERSESSION_PVAL_SEED`. A recording with an empty
null drops out of its cell. No refit is needed, so the test runs on every run
of the script, from either branch.

Beside the test, the cell's effect size is the same pooling over its
recordings' `delta_r2_above_null` (unadjusted `delta_r2` less the mean of
its `null_delta_r2`), unresampled, with an interval from
`analysis.hierarchical_bootstrap`: one resample draws mice with replacement,
then each drawn mouse's recordings with replacement, and pools them, a mouse
drawn twice counting as two. The bounds are the 2.5th and 97.5th percentiles
over the same number of resamples, from the same seeded generator. A cell with
one mouse resamples its recordings alone.

`q_value` is corrected within `config.PERSESSION_FDR_GROUP_COLS`: target x
window x `term_class`, `'main'` for a `config.PERSESSION_REGRESSORS` label and
`'interaction'` otherwise. The table, `data.RESPONSE_OLS_PVAL_COLUMNS`, is
written to `results/response_encoding/{window}/ols_models_target.csv`:

| Column | Meaning |
|---|---|
| `target_NM`, `window`, `event`, `predictor` | the cell |
| `term_class` | `main` or `interaction`, the correction family within target x window |
| `likelihood_ratio` | pooled observed likelihood ratio |
| `p_value` | swap-test p, floored at 1 / (resamples + 1) |
| `q_value` | Benjamini-Hochberg q within the family |
| `delta_r2_above_null` | pooled ΔR² above the swap null, the effect size |
| `delta_r2_above_null_low`, `delta_r2_above_null_high` | 2.5th and 97.5th percentiles of its hierarchical bootstrap; not a test, not corrected |
| `n_mice`, `n_recordings` | units pooled |

The table feeds the drop-one figures in
`figures/response_encoding/{window}/models/`, up to two per target:
`{target_NM}_main.svg` with the window's main effects along x and
`{target_NM}_interaction.svg` with its interaction, which the baseline window,
testing none, does not draw. Each label is a violin over the target's recordings, one dot per mouse
at that mouse's mean in the violin's color, and a diamond at the table's pooled
`delta_r2_above_null` on a line spanning its `_low` to `_high` bounds. The
diamond and line take the target's color where `q_value` is below
`config.PERSESSION_SIGNIFICANCE_ALPHA` and are gray otherwise. Every mark is
unadjusted ΔR² less the recording's mean swapped ΔR², so zero is what an
unrelated task sequence explains. The y-range is set per
figure from that target's recordings of that term class. Beside them,
`response_ols_models_total_r2.svg` draws the adjusted R² of the window's full
model as one violin per target.

#### Biological interpretation of the contrast terms

| Term | Stimulus window | Feedback window |
|---|---|---|
| `contrast:side` | Lateralized visual drive. | Not tested. |
| `contrast_correct`, `contrast_error` | Not tested. | Reward prediction error: a signed error predicts two equal slopes, an unsigned error two opposite ones. |

Why signed and unsigned errors separate here: expected value rises with
contrast, so with p = p(correct | contrast), a signed prediction error is
1 - p on correct trials and -p on error trials. Both arms fall with contrast at
the same rate, so `contrast_correct` and `contrast_error` are equal and
negative, and `reward` is 1 at every contrast. An unsigned error, |RPE|, gives
1 - p on correct and p on error: `contrast_correct` negative and
`contrast_error` positive.

Read these terms beside `masking_diagnostics.parquet`: masking removes more of
the window on fast trials and fast trials are more common at high contrast, so
any contrast-dependent term is partly a statement about which trials still had
a window to average.

### The behavior models (`scripts/response_behavior.py`)

The encoding models run photometry ~ task. The behavior models run the other
direction, behavior ~ photometry: does a recording's activity before the
first movement predict that trial's behavior? They reuse the encoding models'
machinery unchanged where they can: the drop-one tables, the per-recording fit
(`PhotometrySession.fit_region_responses`), the swap null, and the per-target
pooling, interval and correction of "Significance grains".

```bash
python -m scripts.response_behavior choice --process  # fit and write both tables, draw nothing
python -m scripts.response_behavior choice --plot     # draw from what --process wrote
python -m scripts.response_behavior choice            # process, then plot
```

The flags follow the analysis-script rule stated under
`scripts/response_encoding.py`. Each run fits one outcome, a `config.CAUSAL_OUTCOMES` key, so the three can
run as separate processes. The group is built and filtered as in
`scripts/response_encoding.py`: biased and ephys sessions, deduplicated.

| Outcome | Per trial | Model |
|---|---|---|
| `log_response_time` | log of choice (`response_times`) - stimulus onset | OLS (`analysis.SubstitutableOLS`) |
| `accuracy` | `feedbackType == 1` | Firth-penalized logistic (`analysis.SubstitutableLogit`) |
| `choice` | chosen side contralateral to the fiber | Firth-penalized logistic |

Three activity predictors are measured per recording off the stored
stimulus-onset cut, none baseline-corrected (`measure_activity`):

| Predictor | Measure |
|---|---|
| `baseline` | mean over `RESPONSES['baseline']['window']` (-350 to -100 ms), z-scored within the recording |
| `adaptive_slope` | least-squares slope (`analysis.compute_response_slope`) over `config.ADAPTIVE_SLOPE_WINDOW` (50 to 150 ms) with samples from the first movement on masked; NaN where fewer than two samples remain, which at 30 Hz is a first movement before 100 ms |
| `fixed_slope` | slope over `config.EARLY_WINDOW` (50 to 200 ms), unmasked, on trials with no first movement inside it |

Every model holds four controls: contrast as a categorical (unsigned for the
timing and accuracy outcomes, hemisphere-relative signed for choice,
with -0 and +0 one level), `trial_number`, `log_iti` and `previous_outcome`
(the trial before's `feedbackType`, ±0.5), coded as in the encoding models.
Block side, quiescence and any behavior, `mean_speed` included, are not
controls. `config.CAUSAL_DROPPED_TERMS` holds the three models per contrast
family, each shaped as a `RESPONSE_DROPPED_TERMS` entry and testing one
activity term:

| Model | Trials (`CAUSAL_TRIAL_CRITERIA`) | Label | Reference | Reduced |
|---|---|---|---|---|
| `baseline` | `reaction_time` > 0 | `baseline` | controls + baseline | controls |
| `adaptive` | `reaction_time` > 0.05 s | `adaptive_slope` | controls + baseline + adaptive_slope | controls + baseline |
| `fixed` | `reaction_time` > 0.2 s | `fixed_slope` | controls + baseline + fixed_slope | controls + baseline |

Trials are go trials with a positive response time and every control, the
model's activity predictors and the outcome present. Each recording x outcome
x model needs `config.MIN_TRIALS_PERSESSION` trials and is capped at
`config.MAX_TRIALS_PERSESSION`. The swap replaces only the activity columns,
so a slope is nulled by a donor's slope against the focal controls and
baseline. Donors are other mice recording the same target
(`donor_scope='same_target'`), one frame per recording and model.

Outputs go to `results/response_behavior/` and `figures/response_behavior/`,
each outcome's figures in their own folder, as each encoding window's are:

| File | Holds |
|---|---|
| `causal_models_{outcome}.parquet` | one row per recording x model x label; the columns of `config.OLS_PERSESSION_COLUMNS` with `outcome` and `model` in place of `event` |
| `causal_target_{outcome}.csv` | one row per target x model x label, pooled from that outcome's fits alone; the statistics of `ols_models_target.csv`, keyed by `target_NM`, `outcome`, `model`, `predictor` |
| `{outcome}/{target_NM}_{model}.svg` | the drop-one figure of one model, its labels along x |
For the logistic outcomes the `delta_r2`, `null_delta_r2` and
`delta_r2_above_null` columns hold deviance explained, so the assembler and
the figure read them unchanged. The swap null matters more here: Firth's
penalty adds to every larger model's fit, so raw deviance explained sits well
above zero for an unrelated predictor.

#### Statistical design decisions (behavior models)

- **The claim is co-variation within a session beyond what is common across
  sessions.** A significant label says that on the trials of one session,
  activity and behavior vary together more than activity from another mouse's
  session would with the same behavior. `trial_number` absorbs a linear
  drift (residual photobleaching) within the session; slower state, drifting
  across days or nonlinearly within a session, is left to later analyses that
  extract it.
- **Three models per outcome, each testing one activity term.** The baseline
  test runs on every selected trial in its own model, so it does not lose the
  fast trials the slopes cannot use. Each slope model holds the baseline and
  asks whether the early stimulus response adds to it. Each model keeps only
  the trials its predictors are defined on.
- **Stimulus activity predicts behavior only from samples before the first
  movement.** A predictor must precede the behavior it predicts. The two
  slopes trade trials against samples: `fixed_slope` reads the whole early
  window on the trials that do not move inside it (77% of go trials did not
  move before 200 ms), and `adaptive_slope` keeps the faster trials by cutting
  its shorter window at the first movement, so those trials carry fewer
  samples (at 30 Hz the window holds three). A slope is less coupled to the
  baseline than the baseline-subtracted mean: median correlation with
  baseline -0.03 to -0.13 by target, against -0.06 to -0.29, measured over the
  earlier 10 to 200 ms window.
- **Accuracy and choice are fitted by Firth-penalized logistic regression with
  contrast categorical.** At high contrast a recording often has a level where
  every trial is correct; ordinary maximum likelihood then sends that level's
  coefficient to infinity (separation). Firth's penalty, half the log
  determinant of the Fisher information added to the log-likelihood, keeps
  every estimate finite, so contrast can stay categorical. Categorical
  contrast matters because the slope depends on contrast: a parametric
  contrast term would leave behind contrast effects that a contrast-dependent
  activity predictor could absorb. The test statistic is twice the penalized
  log-likelihood gain.
  Firth D (1993). Bias reduction of maximum likelihood estimates.
  *Biometrika* 80:27-38. doi:10.1093/biomet/80.1.27
  Heinze G, Schemper M (2002). A solution to the problem of separation in
  logistic regression. *Statistics in Medicine* 21:2409-2419.
  doi:10.1002/sim.1047
- **Deviance explained is the logistic effect size.** It is the
  log-likelihood gain of the reference over the reduced model divided by
  minus the log-likelihood of the intercept-only model: the difference of
  McFadden's R² between the two fits, the logistic counterpart of ΔR². The
  denominator is the same for every swapped refit, since a swap never touches
  the outcome.
- **Donors record the same target.** The slow structure of activity differs
  between populations, so chance for a VTA-DA recording is set by other
  VTA-DA recordings. Donors are still other mice only, as in the encoding
  models.
- **Controls are what the task sets before the activity is measured.** The
  contrast, the trial's position in the session, the preceding inter-trial
  interval and the preceding outcome can each move activity and behavior
  together. Behavior on the trial itself, `mean_speed` included, sits
  downstream of the activity and is never a control: controlling it would
  remove part of what activity might explain. Block side and the quiescence
  period enter no model; the baseline may carry the block expectation, and
  that is part of what is tested.
- **The correction family is target x outcome x model**
  (`CAUSAL_FDR_GROUP_COLS`). One model's labels are what one figure shows and
  one conclusion rests on. Each model now tests a single label, so a family
  holds one test and `q_value` equals `p_value`. Targets, outcomes and models
  are not corrected against each other, for the reasons given for the
  encoding models.

### The DDM-HMM state CCA (`scripts/ddm_hmm_cca.py`)

The DDM-HMM splits each mouse's trials into states, each with its own DDM
parameters. This analysis asks, per target, which weighting of those
parameters best tracks how a fiber's task encoding changes from one state to
the next.

```bash
python -m scripts.ddm_hmm_cca              # fit, write tables, plot
python -m scripts.ddm_hmm_cca --plot-only  # redraw from the saved tables
```

Sessions are chosen as for the neural pass of `scripts/ddm_hmm_overview.py`:
biased and ephys, default QC blockers, target-NM and photometry-QC filters,
deduplicated. A session without a stored `hmm/ddm-k3` fit drops out. Trials of
the no-response state are dropped and `scripts/response_encoding.py →
MODEL_TRIAL_CRITERIA` applied.

The fit unit is a (fiber, state). A fiber is one mouse's recording of one
target in one hemisphere, and its trials are pooled over all its sessions
before they are split by state; a state rarely holds enough trials in one
session. Per response window (`baseline`, `stimulus`, `feedback`) each (fiber, state) is
fitted by OLS with that window's model (`MODELS`), each holding only what can
drive activity there, plus the covariates every window shares
(`choice_side + log_response_time + trial_number + C(eid, Sum)`):

| Window | Model | Tested |
|---|---|---|
| baseline | `previous_outcome + log_iti` | `Intercept` |
| stimulus | `contrast + side + side:choice_side + log_iti` | `Intercept`, `contrast`, `side` |
| feedback | `reward + contrast_correct + contrast_error + side` | `Intercept`, `reward`, `contrast_correct`, `contrast_error` |

Before the stimulus nothing of the coming trial can act, but the previous
outcome can, and disengaged states err more; `log_iti`, stimulus onset less
the previous trial's feedback, grows as a restless mouse restarts its
quiescence. At the stimulus the outcome is not yet known, but accuracy is
held fixed: `side:choice_side` is the trial being correct, the states are
fitted on it, and it rises with contrast, so without it a state's contrast
slope would carry its share of correct trials. At feedback the prediction
error scales with contrast with a different sign on each outcome, so each
outcome gets its own contrast slope, both on the contrast centered over the
fiber: `reward` is then the correct − error difference at the fiber's mean
contrast in every state. Centering each slope on its own outcome's mean would
compare correct trials at high contrast with errors at low contrast, and
`reward` would carry the state's contrast slopes. An engaged state can err at one contrast only; its
error slope is then undefined, the term is left out of that state's formula,
its value is NaN, and the rest of its fit stands.

The other predictors are coded as in the response models
(`config.PREDICTOR_TRANSFORMS`), once over the whole fiber, so every state's
intercept sits at the same contrast, response time and point in the session.
`choice_side` and `log_response_time` are covariates because the states are
fitted on choices and their timing; `trial_number`, the within-session trial
index, because disengaged states sit late in sessions, where satiety and
signal drift also act; the session, because a state's share of trials varies
by session, so without it a state's coefficients would carry its sessions'
offsets. Sum coding keeps the intercept at the mean over sessions. The timing
is `log_response_time`, stimulus onset to
choice, which is the `rt` the DDM-HMM is fitted on; figures and prose call it
"reaction time", though in code `reaction_time` means stimulus onset to first
movement. A state is fitted only with `config.MIN_TRIALS_PERSESSION` (50)
trials, 5 of them correct and 5 incorrect. The tested coefficients are the
neural block of each window's CCA, which leaves out a row with an undefined
feature.

The DDM block is each state's `B`, `k` and `contra_bias` (`a0`, flipped to
`1 - a0` for a right fiber so that it pairs with the contra/ipsi `side` slope),
each centered on the fiber's mean over the states it has. The coefficients are
not centered, and not shrunk by their standard errors: every test here reads
only within-fiber variation, and shrinking toward the cohort mean would create
within-fiber differences in the low-trial states. Noise in the raw
coefficients weakens a correlation but cannot create one.

Each window and cohort with at least 10 rows gets one canonical variate of
the coefficients against the centered parameters (`analysis.fit_cca`),
signs aligned across cohorts (`analysis.align_cca_signs`). Its p-value comes
from 1000 permutations (seed 42) that reassign DDM rows among each mouse's own
states, with the same reassignment on each of a mouse's fibers, while the
neural rows stay fixed (`analysis.within_group_permutation`). Centering left
the DDM block only within-mouse variation, so that is the variation the null
shuffles.

The CCA searches over weightings, so with 15 to 42 rows per cohort a large
canonical correlation arises from noise alone. Each pair of a coefficient and
a DDM parameter is therefore also tested on its own (`pair_correlations`):
Spearman ρ within fiber, both centered on the fiber's
mean (`analysis.repeated_measures_spearman`). Its p-value comes from the CCA's
null: 1000 reassignments (seed 42) of the parameter among each mouse's states,
the same on each of its fibers. A mouse's fibers share its states' parameters,
so a t test on fiber degrees of freedom would count one mouse's states twice.
Benjamini-Hochberg q-values are taken within each cohort across all three
windows, 24 tests per family, because a target's conclusions draw on every
window. Conclusions are drawn
within a cohort, never by comparing cohorts. The same test runs against the
overview's behavioral PC1 alone (8 tests per family), `behavioral_pc1`
computing it with `ddm_hmm_overview.param_components` over the overview's
behavioral scope, so it is the PC1 of the overview's population figures.

Fitting writes tables and plotting reads only them:

| File | Holds |
|---|---|
| `results/ddm-hmm/cca/{window}_states.parquet` | one row per (fiber, state): `subject`, `target_NM`, `hemisphere`, `state`, `n_trials`, each feature's coefficient and `_se`, each parameter raw and `_centered`, `neural_score`, `ddm_score` |
| `results/ddm-hmm/cca/{window}_cohorts.csv` | one row per cohort: `target_NM`, `correlation`, `p_value`, `n_rows`, `var_neural`, `var_ddm`, `w_neural_{feature}`, `w_ddm_{param}` |
| `results/ddm-hmm/cca/{window}_rho.csv` | one row per (cohort, feature, parameter): `target_NM`, `feature`, `param`, `rho`, `p_value`, `q_value` |
| `figures/ddm-hmm/cca/{window}.svg` | one column per cohort: neural against DDM canonical score, weights beneath, each titled with its block's variance explained |
| `results/ddm-hmm/cca/{window}_pc1_rho.csv` | the same, against behavioral `PC1` |
| `figures/ddm-hmm/cca/{window}_rho.svg` | ρ per (parameter, feature) row and cohort column, each cell printed with ρ and p, q < 0.05 outlined |
| `figures/ddm-hmm/cca/{window}_pc1_rho.svg` | the same, against behavioral `PC1` |

### The behavioral characterization (`scripts/task_performance.py`)

This analysis describes each session's decisions with a few interpretable
features. It has two goals: to report whether the recorded cohorts
(`target_NM`) differ in decision-making, and to give per-session behavioral
features to map onto the neural signals.

```bash
python -m scripts.task_performance --process  # fit, test, decode; write tables
python -m scripts.task_performance --plot     # draw from the saved tables
python -m scripts.task_performance            # both
```

Sessions are biased and ephys sessions that clear the default filters of
`filter_sessions`. Trials are those with a choice (`TRIAL_CRITERIA`,
`choice != 0`): a no-go trial has no side and no response time.

**Psychometric model.** P(right) = γL + (1 − γL − γR) · Φ(α + β·c), with `c`
the signed contrast in percent and right `choice == -1`
(`task.fit_psychometric`). The fit maximizes the binomial log-likelihood plus
a Beta(1, 10) log-prior on each of γL and γR
(`config.PSYCHOMETRIC_LAPSE_PRIOR`, psignifit 4's default lapse and guess-rate
prior). Bounds are β ≥ 0, γL and γR in [0, 0.5], α free. The optimizer starts
from fixed points, so a refit gives the same result. The prior keeps the
lapses away from the bounds when the curve does not saturate, and a flat curve
(β = 0) is still a valid fit.

| Feature | Meaning | Defined |
|---|---|---|
| `b` | Φ(α) − 0.5: the bias, as the shift in P(right) at zero contrast | always |
| `beta` | the slope: contrast sensitivity | always |
| `lapse_left` | P(right) at c = −100% on the fitted curve | always |
| `lapse_right` | 1 − P(right) at c = +100% on the fitted curve | always |
| `mu` (supplement) | −α/β: the contrast at the curve's midpoint | NaN at β = 0 |
| `threshold` (supplement) | √2/β: the curve's width, in percent contrast | NaN at β = 0 |
| `log_likelihood_ratio` (fit check, not compared) | the fitted curve's unpenalized log-likelihood against a flat curve at the session's fraction of right choices: how much the contrast explains. A sum over trials, so it grows with trial count | always |

The lapses are read from the curve at ±100%, not from γL and γR. On a shallow
curve, γ is not identifiable from the slope, and the error rate at the
easiest contrast is what the mouse shows.

**Response-time features** (`task.response_time_features`), all in log
response time (stimulus onset to response, seconds), so the differences are
log ratios:

| Feature | Meaning | Defined |
|---|---|---|
| `speed` | median log response time | always |
| `rt_bias` | median of right choices minus median of left choices, by choice side | NaN if a side has no trial |
| `zero_contrast_effect` | median at 0% contrast minus median at nonzero contrast | NaN if either set is empty |

**Cohort tests** (`PhotometrySessionGroup.compare_cohorts`). A session enters
each cohort it has a fiber in. Per feature, `feature ~ C(target_NM) +
(1 | subject)` is compared with `feature ~ 1 + (1 | subject)`, both fitted by
maximum likelihood. The likelihood ratio is tested against χ² and against a
parametric bootstrap of 1000 simulations from the reduced model
(`config.N_BOOTSTRAP`, seed `config.TASK_PERFORMANCE_SEED`). The reported p is
the bootstrap one. For a feature with p < 0.05, every cohort pair is compared
by a Wald test, with Benjamini-Hochberg q-values within the feature.

**Why the bootstrap.** The likelihood ratio follows χ² only in large samples.
For tests of fixed effects in linear mixed models, the χ² test "can, however,
be very poor for small and moderate sample sizes" (Halekoh & Højsgaard 2014).
Cohort varies between mice, not within them, so the sample size that counts
is the number of mice, not the number of sessions. Here that is a few dozen
mice over five cohorts, and some cohorts have only a few mice. With so few
mice, the null likelihood ratio runs larger than χ² predicts. The χ² p is then
too small, and the test rejects too often. The parametric bootstrap builds the
null for the mice and cohorts actually in the data
(`analysis.parametric_bootstrap_likelihood_ratio`). Each simulation draws a
response from the fitted reduced model: its fixed effects, one intercept per
mouse and one residual per session. Both models are refitted on it, and the
likelihood ratio is kept. A simulation whose refit fails is dropped. The p is
(1 + the number of simulated ratios at least as large as the observed one) /
(1 + the number of simulations) (`analysis.permutation_pvalue`). `p_chi2` stays in the table, so the size of
the correction is visible.

Halekoh, U., & Højsgaard, S. (2014). A Kenward-Roger approximation and
parametric bootstrap methods for tests in linear mixed models – the R package
pbkrtest. *Journal of Statistical Software*, 59(9), 1–32.
https://doi.org/10.18637/jss.v059.i09

**Decoding** (`PhotometrySessionGroup.decode_target`). An L2 multinomial
logistic regression predicts a session's cohort from the seven main features.
The outer split leaves one mouse out. In each fold, features are z-scored on
the training rows and classes are balanced. C is fixed
(`config.COHORT_DECODER_C`), so there is no inner search. The score is
balanced accuracy. Its null comes from 1000 shuffles (`config.N_DECODING_PERMUTATIONS`)
that reassign cohorts across (mouse, cohort) units, every session of a unit
taking the unit's new label, with the full cross-validation rerun on each.

`--process` writes to `results/task_performance/`, with the run's
`config.json`:

| File | Holds |
|---|---|
| `psychometric.parquet` | one row per session: `eid`, `subject`, `alpha`, `beta`, `gamma_left`, `gamma_right`, `b`, `mu`, `threshold`, `lapse_left`, `lapse_right`, `log_likelihood_ratio`, `n_trials` |
| `chronometric.parquet` | one row per session: `eid`, `subject`, `speed`, `rt_bias`, `zero_contrast_effect` |
| `chronometric_curves.parquet` | one row per (session, signed contrast), 0% pooled over sides: `eid`, `subject`, `signed_contrast`, `median_response_time`, `n_trials` |
| `cohort_tests.csv` | one row per feature: `feature`, `lr`, `p_chi2`, `p_bootstrap`, `n_sessions`, `n_mice` |
| `cohort_means.csv` | one row per (feature, cohort): `feature`, `target_NM`, `mean`, `ci_low`, `ci_high` (95%) |
| `cohort_pairs.csv` | one row per (feature, cohort pair) for significant features: `feature`, `cohort_a`, `cohort_b`, `difference`, `p_value`, `q_value` |
| `decoding.csv` | one row: `balanced_accuracy`, `chance`, `p_value`, `n_sessions`, `n_mice`, `n_permutations`, `C` |
| `decoding_null.csv` | one row per shuffle: `balanced_accuracy` |
| `decoding_confusion.csv` | true cohort (rows) × predicted cohort (columns) |

The tables carry no `target_NM` for sessions: `--plot` attaches cohorts from
`group.recordings`, so the group's filters decide the scope.

### `data/qc_photometry.pqt` — one row per (session, brain region)

QC is stored per region but not per band, so the band it scored is suffixed
into each metric name: `n_unique_samples_GCaMP`, `n_unique_samples_Isosbestic`.

| Column | Type | Description |
|---|---|---|
| `eid` | str | Session UUID |
| `brain_region` | str | Single recording target |
| `n_unique_samples_{band}` | float | Fraction of unique values |
| `n_band_inversions_{band}` | int | Samples where GCaMP < Isosbestic (> 0 fatal) |
| `n_early_samples_{band}` | int | Samples before recording start (> 0 fatal) |
| `ar_score_{band}` | float | AR(1) autocorrelation coefficient |
| `median_absolute_deviance_{band}` | float | MAD of signal |
| `percentile_asymmetry_{band}` | float | (p75-p50) / (p50-p25) skewness proxy |
| `percentile_distance_{band}` | float | (p75-p25) / median spread proxy |
| `bleaching_tau` | float | Photobleaching time constant in seconds (GCaMP only) |
| `iso_correlation` | float | R² between GCaMP and Isosbestic (GCaMP only) |

### `data/performance.pqt` — one row per session

| Column | Type | Description |
|---|---|---|
| `eid` | str | Session UUID |
| `n_trials` | int | Total trial count |
| `fraction_correct` | float | Fraction correct over go trials (`choice != 0`) |
| `fraction_correct_easy` | float | Fraction correct over go trials at contrast ≥ 50% |
| `nogo_fraction` | float | Fraction of no-go trials |
| `median_response_time` | float | Median `response_times − stimOnTrigger_times` over go trials, seconds |
| `zero_contrast_bias_shift` | float | P(`choice == -1`) at zero contrast, 0.2 block minus 0.8 block, over go trials (biased/ephys only) |

### HDF5: `data/sessions/{eid}.h5`

File is organized into top-level groups (`metadata`, `errors`, `photometry`,
`trials`, `wheel`, `video`, `hmm`) that mirror the `PhotometrySession` attributes.
Each group is read/written by a dedicated handler pair registered in
`_SAVE_HANDLERS` and `_LOAD_HANDLERS` in `iblnm/data.py`. Photometry data is
organized per brain region so single-region loads do not require reading the
full file; video data follows the same `{label}/responses/` layout per
movement channel.

```
{eid}.h5
├── metadata/
│   ├── attrs: eid, subject, start_time, number, task_protocol,
│   │          session_type, lab, NM, strain, line, end_time,
│   │          session_length, day_n, session_n, url
│   └── datasets (list-valued fields):
│       genotype, projects, users, brain_region, hemisphere,
│       target_NM, datasets
│
├── errors/                          # mirrors the product tree; a group holds
│   │                                # the last build attempt of its product,
│   │                                # rewritten whole, never accumulated
│   ├── eid, error_type, error_message, traceback, product
│   │                     str[M]     # failures logged with no product
│   └── {product}/                   # e.g. photometry/raw, video/pose
│       └── eid, error_type, error_message, traceback, product
│                         str[M]
│
├── photometry/
│   └── {brain_region}/
│       ├── raw/                     # the bands as fetched from Alyx, kept only
│       │   ├── {band}/              # when config.store_raw is on
│       │   │   ├── times     float64 (R,)   that band's own sample times, since
│       │   │   └── signal    float64 (R,)   acquisition interleaves the bands
│       │   └── qc/                  # scored from the raw and stored either way
│       │       └── attrs: one per QC metric, the band suffixed into its name
│       │                  (n_unique_samples_GCaMP, ...)
│       │
│       ├── preprocessed/
│       │   ├── times     float64 (N,)    sample times at 30 Hz
│       │   ├── signal    float64 (N,)    z-scored, isosbestic-corrected GCaMP
│       │   └── attrs: bleaching_tau, iso_correlation — diagnostics of this
│       │              preprocessing run, so qc/ depends only on raw/
│       │
│       ├── responses/
│       │   ├── times                float64 (W,)     time relative to event
│       │   ├── trials               int64   (T,)     trial indices
│       │   ├── stimOn_times         float64 (T, W)
│       │   ├── firstMovement_times  float64 (T, W)
│       │   └── feedback_times       float64 (T, W)
│       │
│       └── manual_qc/               # verdicts set by hand, one per recording
│           └── attrs: qc_lp, qc_movement, qc_timing
│
├── trials/
│   └── table/                      # the ONE trials table verbatim, plus the
│       │                           # four columns load_trials derives
│       ├── intervals_0          float64 (T,)
│       ├── intervals_1          float64 (T,)
│       ├── goCue_times          float64 (T,)
│       ├── stimOn_times         float64 (T,)
│       ├── firstMovement_times  float64 (T,)
│       ├── response_times       float64 (T,)
│       ├── feedback_times       float64 (T,)
│       ├── choice               float64 (T,)   -1 left, 0 no-go, 1 right
│       ├── feedbackType         float64 (T,)   1 reward, -1 punishment
│       ├── contrastLeft         float64 (T,)   fraction, NaN if right stimulus
│       ├── contrastRight        float64 (T,)   fraction, NaN if left stimulus
│       ├── rewardVolume         float64 (T,)   µL
│       ├── probabilityLeft      float64 (T,)   0.2, 0.5, or 0.8
│       ├── signed_contrast      float64 (T,)   percent, negative = left
│       ├── contrast             float64 (T,)   percent, unsigned
│       ├── stim_side            str     (T,)   'left' or 'right'
│       └── trial                int64   (T,)   raw ONE index; trial identity
│   └── performance/                # behavioral scalars scored from the table
│       ├── contrasts          float64 (C,)   the sorted levels presented, percent
│       └── attrs: n_trials, fraction_correct, fraction_correct_easy,
│                  nogo_fraction, median_response_time — and
│                  zero_contrast_bias_shift for biased and ephys sessions
│
├── wheel/
│   └── velocity/                    the wheel's one label, named for the
│       ├── raw/                     preprocessed signal, not the raw position;
│       │                            kept only when config.store_raw is on
│       │   ├── times     float64 (E,)   irregular encoder timestamps
│       │   └── signal    float64 (E,)   wheel position, radians
│       ├── preprocessed/
│       │   ├── times     float64 (V,)   uniform grid at WHEEL_FS
│       │   └── signal    float64 (V,)   velocity, radians per second
│       └── responses/
│           ├── times          float64 (Wf,)  0 → longest trial's feedback
│           ├── trials         int64   (T,)
│           └── stimOn_times   float64 (T, Wf)  NaN past each trial's feedback
│
├── hmm/                             DDM-HMM fits imported from collaborator CSVs;
│   └── ddm-k{K}/                    one group per fitted K (DDM states, the
│       │                            no-response state not counted)
│       ├── trial          int64   (Tf,)   H5 trials `trial`; trial identity
│       ├── {column}       (Tf,)   every per-trial column of the fit file
│       │                          (viterbi_state, p_state_{i}, rt, ...)
│       └── attrs: run summary (BIC, loglik, converged, ...) and parameters,
│                  per-state arrays (B, k, alpha, a0, tau, init, kind,
│                  trans_to_{j})
│
└── video/
    ├── manual_qc/                   verdicts set by hand, one set per session
    │   └── attrs: qc_lp, qc_movement, qc_timing
    │
    ├── times/                       raw, one group per independently
    │   ├── values   float64 (F,)    fetched dataset, each kept only
    │   │                            when config.store_raw is on
    │   └── qc/
    │       └── attrs: length_discrepancy, framerate_from_tpts
    ├── pose/
    │   ├── {keypoint}_x           float64 (F,)   LightningPose columns
    │   ├── {keypoint}_y           float64 (F,)
    │   ├── {keypoint}_likelihood  float64 (F,)
    │   └── qc/                      paw–wheel timing diagnostic; the one
    │       ├── functions   float64 (3, L)   cross-modal product, needing the
    │       ├── lags        float64 (L,)     wheel velocity as well as the pose
    │       ├── peak_lags   float64 (3,)
    │       └── attrs: drift
    │
    └── {movement_channel}/          paw, nose, tongue_speed,
        ├── preprocessed/            tongue_likelihood, motion_energy.
        │   ├── times     float64 (P,)   uniform grid at POSE_FS
        │   └── signal    float64 (P,)
        └── responses/
            ├── times                float64 (W,)
            ├── trials               int64   (T,)
            ├── stimOn_times         float64 (T, W)
            ├── firstMovement_times  float64 (T, W)
            └── feedback_times       float64 (T, W)
                                     The motion_energy channel's group also
                                     holds its raw `values` dataset, since the
                                     raw product and the channel share a name.
```

The `{movement_channel}/` groups are the one part of the tree `download.py` does
not write. The video block stores the keypoints, the motion energy and the two
QC results; the derived movement signals and their responses are built on demand
by `load_responses('video')` and written then.

`config.store_raw` decides whether the raw datasets fetched from Alyx —
`photometry/{region}/raw`, `wheel/velocity/raw`, and video's `times/`, `pose/`
and `motion_energy/` — are products at all. It ships off, because
`data/sessions` is already 14 GB of derived data and the ONE cache is where raw
bytes belong. With it off nothing writes those groups and the load methods fetch
from Alyx every time; turning it on makes the files self-contained and the same
load methods read their stored copy instead. The QC scored from the raw is
stored either way — it is computed data in its own right — which is why
`photometry/{region}/raw/qc` and `video/pose/qc` can sit under a group that
holds no raw.

The `manual_qc/` groups hold verdicts set by hand in the viewers, from the IBL
vocabulary `CRITICAL`/`FAIL`/`WARNING`/`PASS` (`config.IBL_QC_VALUES`), keyed by
`config.LP_QC_LABELS`. Photometry is scored per recording and video per session,
because there is one fiber per region but one camera. Writing
them goes through `PhotometrySession.set_manual_qc(field, value, region=None)`,
which validates both arguments and writes that one verdict straight to the file.
Re-downloading a modality's raw data drops them, since the verdict was passed on
frames or samples that have just been replaced.

The eight leftCamera extended-QC labels from Alyx are deliberately absent: they
change when IBL re-runs its QC, independently of anything in this repo.
`io.get_video_qc(eid, one)` fetches them on demand instead, one REST call per
session.

`N` = samples at 30 Hz, `T` = trial count, `W` = response window samples,
`M` = logged error count, `L` = cross-correlation lag count, `E` = encoder
sample count, `V` = wheel samples at 100 Hz, `Wf` = samples from stimulus onset
to the longest trial's feedback at 100 Hz, `F` = camera frame count, `P` =
movement samples at POSE_FS.

`save_h5(groups=...)` and `load_h5(groups=...)` accept the top-level group
names (`'metadata'`, `'errors'`, `'photometry'`, `'trials'`, `'wheel'`,
`'video'`, `'hmm'`) to restrict which handlers run. Omit `groups` to process everything
present.

---

## Project Structure

```
iblnm/                      # Core package (generic, reusable)
  config.py                 # Paths, constants, QC thresholds, color mappings
  data.py                   # PhotometrySession, PhotometrySessionGroup
  io.py                     # Alyx/ONE queries
  task.py                   # Task performance (psychometrics, block validation)
  analysis.py               # Signal processing, LMMs, similarity, decoding
  validation.py             # Custom exceptions, @exception_logger, validate_* functions
  util.py                   # Pandas utilities, parquet I/O, schema enforcement
  vis.py                    # Plotting functions
  gui.py                    # Interactive session viewer widget
  h5_loaders.py             # Standalone H5 reader: one load_*(eid) per stored product, numpy/pandas/xarray/h5py
                            # only, no IBL suite or iblnm needed; finds sessions/ beside itself

scripts/                    # Pipeline stages and analysis scripts
tests/                      # pytest (synthetic fixtures, no Alyx calls)

# Generated outputs (gitignored)
metadata/                   # sessions.pqt, errors.pqt (fibers.csv is tracked)
data/                       # qc_photometry.pqt, performance.pqt, sessions/*.h5
results/                    # Analysis outputs (responses/, ddm-hmm/)
figures/                    # Output plots
exports/                    # One {stem}.zip per export config
specs/                      # Design specs (gitignored, local working docs)
```
