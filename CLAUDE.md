# CLAUDE.md

Fiber photometry analysis pipeline for the IBL neuromodulators project.
See `README.md` for end-user docs (pipeline usage, PhotometrySession API,
DataFrame schemas, HDF5 structure).

## What the Signal Is

**The recorded signal is a genetically encoded calcium indicator (GCaMP), not
a neuromodulator sensor.** Nothing in this dataset uses GRAB, dLight, iAChSnFR,
or any other transmitter-binding sensor, and no analysis here measures
transmitter release. Do not assume otherwise.

Cell-type specificity comes from a double-transgenic cross: a Cre-dependent
GCaMP reporter line (Ai148, and Ai95 in a few subjects) crossed to a Cre driver
for the neuromodulatory population —

| Cre driver | Population | `NM` label |
|---|---|---|
| DAT-Cre | midbrain dopamine (VTA, SNc) | `DA` |
| DbH-Cre (some TH-Cre) | locus coeruleus noradrenaline | `NE` |
| ChAT-Cre | basal forebrain / brainstem acetylcholine | `ACh` |
| SERT-Cre | raphe serotonin | `5HT` |

So `NM`, `target_NM`, `STRAIN2NM`, `LINE2NM`, and `TARGET2NM` all name **which
neuromodulatory cell population is expressing GCaMP** — the identity of the
recorded neurons — never a chemical species being sensed. `photometry['GCaMP']`
is the calcium band and `photometry['Isosbestic']` its control band; a response
is calcium activity in that population, phrased as e.g. "VTA-DA calcium
response", not "dopamine release".

## Where to Find Things

**Start with `config.py`** for any constant, threshold, path, lookup table,
schema definition, or visualization parameter. Everything is centralized there.

| Need | Location |
|---|---|
| File paths, output directories | `config.py` top section |
| Session DataFrame schema | `config.py → SESSION_SCHEMA` |
| NM/strain/target lookups | `config.py → STRAIN2NM, LINE2NM, TARGET2NM` |
| QC thresholds and metrics | `config.py → QC_RAW_METRICS, QC_SLIDING_METRICS, PHOTOMETRY_QC_THRESHOLDS` |
| Preprocessing pipeline steps | `config.py → PREPROCESSING_PIPELINES` |
| Analysis windows | `config.py → RESPONSE_WINDOW, BASELINE_WINDOW, RESPONSE_MAGNITUDE_WINDOW` |
| Response encoding models (activity ~ task, one `config.RESPONSES` window per run: `python -m scripts.response_encoding {baseline,stimulus,feedback} [--process | --plot]`; `results/response_encoding/{window}/`, `figures/response_encoding/{window}/`), drop-one labels | `config.py → {BASELINE,STIMULUS,FEEDBACK}_ENCODING_FORMULA, {STIMULUS,FEEDBACK}_MAIN_EFFECTS_ENCODING_FORMULA, RESPONSE_DROPPED_TERMS` (window → label → reference formula and dropped terms; the rules deciding what enters are the comment above the formulas), `PERSESSION_REGRESSORS`, `PERSESSION_FDR_GROUP_COLS`, `PREDICTOR_TRANSFORMS`; coding, including the `contrast_correct`/`contrast_error` slopes, `data.py → PhotometrySession.code_predictors`; `iti` and `previous_outcome` `PhotometrySession.extract_trial_timings`; `mean_speed`, `choice_side`, `log_response_time` and `trial_number` are controls, never labels; y-scale classes `vis.py → dropone_term_classes`; interpretation in `README.md`; script `scripts/response_encoding.py → MODEL_TRIAL_CRITERIA, prepare_donor, fit_session, target_pvalue_table, trace_cells` (the saved `trace_cells.parquet` the event-triggered averages draw from), per-target figures `plot_model_figures`, drawer `vis.py → plot_unique_contribution`; the fit and swap take the engine as an argument (`analysis.SubstitutableModel` subclasses: `SubstitutableOLS`, `SubstitutableLogit`) through `data.py → PhotometrySession.fit_region_responses` and `analysis.py → permutation_null_likelihood_ratio`, and the per-target assembler its cell keys (`data.py → assemble_pvalue_table`) |
| Response behavior models (behavior ~ photometry: baseline, adaptive and fixed early slopes predicting response time, accuracy, choice; one outcome per run: `python -m scripts.response_behavior {log_response_time,accuracy,choice} [--process | --plot]`; `results/response_behavior/`, `figures/response_behavior/{outcome}/`) | `scripts/response_behavior.py → ACTIVITY_COLUMNS, CAUSAL_TRIAL_CRITERIA, OUTCOME_VALUES, measure_activity, prepare_donor, fit_session, target_table, CAUSAL_FDR_GROUP_COLS, plot_target_figures`; `config.py → CAUSAL_OUTCOMES, CAUSAL_DROPPED_TERMS, EARLY_WINDOW, ADAPTIVE_SLOPE_WINDOW, FIRTH_*`; Firth logistic `analysis.py → SubstitutableLogit, firth_logit`; slope `analysis.py → compute_response_slope`; design decisions in `README.md` |
| Figure standard: panel sizes, text size, colors, and the helpers that size, place and annotate | `config.py → AXES_SIZES, TICKFONTSIZE, LABELFONTSIZE, FIGURE_DPI, NM_COLORS, TARGETNM_COLORS, SESSIONTYPE2COLOR`; `vis.py → set_plotsize, _legend_outside, _annotate_above, _format_pvalue`; rules under Code Conventions → Figures |
| Session groups (labels, colors, stack order) | `config.py → SESSION_GROUPS`; labelled by `util.py → label_session_groups` |
| Valid values for fields | `config.py → VALID_STRAINS, VALID_TARGETS, VALID_TARGETNMS` |
| Session/subject exclusions | `config.py → SUBJECTS_TO_EXCLUDE, EIDS_TO_DROP` |
| Attrition flow (the ordered steps a recording can fail, their per-step masks and counts) and its Sankey (`figures/dataset_overview/`) | `config.py → QC_BLOCKER_STEPS, POSE_QC_THRESHOLDS`; `data.py → PhotometrySessionGroup.filter_sessions, filter_masks, recordings_after, duplicate_log`; `vis.py → attrition_flows, plot_attrition_flow, session_overview_matrix, fiber_label`, target-colored barplots `target_overview_barplot, mouse_overview_barplot(group_alpha=)`; `scripts/dataset_overview.py → SESSION_TYPE_STEPS, GROUP_ALPHA, flow_stages, pose_splits, flow_counts, pack_sessions` (packed valid-session grid); spec `specs/dataset-funnel.md` |
| Custom exceptions | `validation.py` |
| Validate functions | `validation.py → validate_subject, validate_strain, ...` |
| Alyx/ONE queries | `io.py → get_subject_info, get_brain_region, get_datasets, ...` |
| Session utilities | `util.py → enforce_schema, get_session_type, ...` |
| Store rollups | `data.py → PhotometrySessionGroup.collect_errors, collect_qc, collect_pose` |
| Session build, one block per modality | `scripts/download.py → build_session, build_trials, build_photometry, build_wheel, build_video` |
| Download CLI (`--workers`, `--session-type`, `--target-NM`) | `scripts/download.py → parse_args, main` |
| Session catalog (`sessions.pqt`) | `scripts/download.py → fetch_catalog` |
| DDM-HMM fit import into `hmm/ddm-k{K}` | `scripts/import_ddm_hmm.py → read_fits, check_alignment, import_session, main` |
| DDM-HMM per-mouse behavioral figure (`figures/ddm-hmm/behavior/{subject}.svg`) | `scripts/ddm_hmm_overview.py → load_session_states, behavioral_frame, behavior_panels, main`; drawers `vis.py → plot_state_behavior, draw_state_*, draw_lag_lines` |
| DDM-HMM per-recording neural figure (`figures/ddm-hmm/neural/{subject}_{target_NM}_{hemisphere}.svg`) and per-cohort population figures (`figures/ddm-hmm/encoding/{raw,pca}/{target_NM}.svg`), with their tables (`results/ddm-hmm/encoding_values.parquet`, `encoding_stats.csv`) | `scripts/ddm_hmm_overview.py → load_session_measures, neural_panels, MEASURE_LABELS, state_encoding, param_components, write_population, main`; drawers `vis.py → plot_state_neural, plot_state_encoding_population, draw_state_violins, draw_lag_lines`; measures `analysis.py → normalized_outcome_difference, fit_lagged_kernels` (`KERNEL_WINDOW`, `KERNEL_ALPHA`) |
| DDM-HMM across-mouse parameter figure (`figures/ddm-hmm/ddm_param_scatter.svg`) | `scripts/ddm_hmm_overview.py → state_params, PARAM_LABELS, main`; drawer `vis.py → plot_state_param_scatter` |
| DDM-HMM state CCA: one OLS fit per (fiber, state) pooled over sessions, a CCA per window and `target_NM` cohort of coefficients against fiber-centered `B`, `k`, `contra_bias` and a within-fiber ρ per (feature, parameter) pair, and per feature against the overview's behavioral PC1 (`results/ddm-hmm/cca/{window}_states.parquet`, `{window}_cohorts.csv`, `{window}_rho.csv`, `{window}_pc1_rho.csv`; `figures/ddm-hmm/cca/{window}.svg`, `{window}_rho.svg`, `{window}_pc1_rho.svg`, `pc1_panel.svg`, `pc1_contrast.svg`). Run as `python -m scripts.ddm_hmm_cca [--plot-only]` | `scripts/ddm_hmm_cca.py → MODELS (one formula and tested-feature list per window), PANEL_FEATURES, CONTRAST_WINDOWS, PARAMS, prepare_trials, fit_fiber_states, ddm_block, fiber_state_rows, center_params, cohort_cca, pair_correlations, behavioral_pc1, write_tables, plot_figures, fit_all, main`; pairwise test `analysis.py → repeated_measures_spearman, add_fdr_qvalues`, drawers `vis.py → plot_pair_rho_grid, plot_pc1_panel` and `draw_contrast_coding` (here, imported by the COSYNE figure); within-mouse null `analysis.py → within_group_permutation` passed to `fit_cca(permute=)`, signs `align_cca_signs`; drawer `vis.py → plot_cohort_cca_summary`; design in `README.md`; spec `specs/ddm-hmm-state-cca.md` |
| Exploratory rerun of COSYNE panels F and H on a collaborator's lagged-regression kernels (`results/lagged-regression/*.csv`): kernel states mapped to DDM states by `k` rank, sessions pooled per fiber by random-effects weighting, features per (window, fiber, state) and their within-fiber ρ against PC1 (`results/lagged-kernels/states.parquet`, `pc1_rho.csv`; `figures/lagged-kernels/pc1_panel.svg`, `pc1_contrast.svg`). Run as `python -m scripts.lagged_kernels [--plot-only]` | `scripts/lagged_kernels.py → read_kernels, scope_kernels, state_index, assign_states, combine_contrasts, combine_sessions, stimulus_features, feedback_features, fiber_state_rows, pc1_correlations, write_tables, plot_pc1_contrast, plot_figures, main`; reuses `scripts/ddm_hmm_cca.py → _permuted_rho, _fiber_ids` and `analysis.py → paule_mandel_tau2`; spec `specs/lagged-kernel-states.md` |
| Standalone H5 reader, no `iblnm`/IBL dependency | `iblnm/h5_loaders.py → load_trials, load_responses, load_photometry, ...`; reimplements the read side of `data.py`'s H5 handlers, so keep it in step with any layout change |
| Export of a filtered store subset (`exports/{stem}.zip`) | `scripts/export_archive.py → read_config, copy_h5_paths, drop_incomplete_sessions, build_archive, write_template, main` |
| COSYNE 2027 behavior models (`results/cosyne2027/`): stimulus response ~ task + reward, choice side, response time; each of response time, accuracy, choice ~ task + baseline. Run as `python -m scripts.cosyne2027 {response,log_response_time,accuracy,choice} [--reprocess]` | `scripts/cosyne2027.py → RESPONSE_FORMULA, RESPONSE_DROPPED_TERMS, RESPONSE_TRIAL_CRITERIA, BASELINE_FORMULA, BASELINE_DROPPED_TERMS, BASELINE_OUTCOMES, fit_responses, fit_baselines, response_target_table, baseline_target_table`; fits run through `scripts/response_encoding.py` and `scripts/response_behavior.py → prepare_donor, fit_session` with these tables passed in; `baseline_target.csv` pools every outcome fitted, FDR within target across outcomes; spec `specs/cosyne2027-models.md` |
| COSYNE 2027 Figure 1 (`abstracts/COSYNE2027/fig/figure1.{svg,pdf}`), run as `python -m scripts.cosyne2027_figure` | `scripts/cosyne2027_figure.py → load_store_data` (the store reads: counts, response times, stimulus averages, state traces) and `render` (everything else, from result tables), `layout`, `draw_trial_events`, `draw_etas`, `label_populations`, `align_task_row`, `draw_pc1_panel` (F, from `scripts/ddm_hmm_cca.py`'s `{window}_pc1_rho.csv`), `draw_state_traces`, H from `scripts/ddm_hmm_cca.py → draw_contrast_coding` (VTA-DA and SNc-DA, its `{stimulus,feedback}_states.parquet`); vector sources (task cartoon, DDM-HMM panels cropped from `figures/ddm-hmm-k3.pdf` by `DDM_CROPS`) are not drawn by matplotlib but spliced into its SVG as nested `<svg>` at empty axes (`export_vectors`, `vector_slots`, `embed_svg`, `save`, which makes the PDF from that SVG with Inkscape); states colored by within-mouse PC1 rank (`ddm_hmm_overview.py → engagement_ranks`) in `config.STATE_RANK_COLORS`; drawers it hosts `vis.py → _draw_traces`, `draw_state_encoding_panel`; spec `specs/cosyne2027-figure.md` |
| PhotometrySession class | `data.py` |
| Signal processing | `analysis.py → get_responses, resample_signal, compute_bleaching_tau` |
| Psychometric fitting | `task.py → fit_psychometric, psychometric_curve, response_time_features, chronometric_curve, compute_fraction_correct`; optimizer `analysis.py → fit_penalized_likelihood` |
| Task performance (per-session psychometric and response-time features, cohort tests, cohort decoding: `python -m scripts.task_performance [--process \| --plot]`; `results/task_performance/`, `figures/task_performance/`) | `scripts/task_performance.py → TRIAL_CRITERIA, FEATURES, SUPPLEMENT_FEATURES, FEATURE_LABELS, RESULT_FPATHS, process, decoding_tables, read_result_frames, plot, plot_curves, plot_features, plot_decoding`; curve panels `vis.py → psychometric_curves, cohort_curves, plot_cohort_curves, plot_cohort_curve_overlay` (grid `config.PSYCHOMETRIC_CURVE_CONTRASTS`); feature and decoding panels `vis.py → mouse_means, plot_feature_comparison, plot_decoding_null, plot_confusion_matrix`; group steps `data.py → PhotometrySessionGroup.fit_psychometrics, compute_chronometrics, compare_cohorts`; `config.py → PSYCHOMETRIC_LAPSE_PRIOR, N_BOOTSTRAP, N_DECODING_PERMUTATIONS, COHORT_DECODER_C, TASK_PERFORMANCE_SEED`; bootstrap `analysis.py → parametric_bootstrap_likelihood_ratio`; design in `README.md`; spec `specs/task-performance-overhaul.md` |
| Decoder (labels from features, leave-one-group-out, pluggable shuffle null) | `analysis.py → decode_labels, Decoder, permutation_null, group_label_permutation`; on the group `data.py → PhotometrySessionGroup.decode_target` (session- or recording-keyed features) |
| Plotting | `vis.py` (static plots), `gui.py` (interactive viewer) |

## Architecture

```
config.py ← everything depends on this (paths, constants, schemas)
     ↑
validation.py ← defines exceptions + @exception_logger + validate_* functions
     ↑
io.py ← Alyx/ONE queries (uses @exception_logger, config lookups)
     ↑
util.py ← session utilities, schema enforcement, error log aggregation
     ↑
analysis.py ← signal processing (response extraction, resampling, bleaching)
     ↑
task.py ← behavioral performance (psychometrics, block validation)
     ↑
data.py ← PhotometrySession class (composes io, analysis, task, validation)
     ↑
vis.py / gui.py ← plotting
     ↑
scripts/ ← the analysis sequence (group method calls, figure layout)
```

## Repository Layout

```
iblnm/              # Core package (tracked)
scripts/             # Pipeline stages and analysis scripts (tracked)
tests/               # pytest suite, synthetic fixtures (tracked)
metadata/fibers.csv  # Fiber insertion coordinates (tracked)

# Generated outputs (gitignored)
metadata/            # sessions.pqt, errors.pqt
data/                # qc_photometry.pqt, performance.pqt, sessions/*.h5
results/             # Analysis CSVs (responses/, ddm-hmm/)
figures/             # Output plots
exports/             # One {stem}.zip per export config

# Local working files (gitignored)
specs/               # Design specs and implementation plans
tickets/             # Implementation tickets (local working notes, never committed)
notes/               # Personal notes, code snippets, reports, brainstorm docs
histology/           # Histology images (.tif) and fiber track CSVs
paper/               # Publication figure scripts and outputs (untracked)
```

**Layering rules.** Each layer owns one kind of knowledge, and no other layer
holds it. Every placement rule below follows from this table; when unsure where
code goes, ask which kind of knowledge it needs.

| Layer | Owns | Never holds |
|---|---|---|
| `config.py` | values: constants, thresholds, paths, formulas, counts, seeds | logic |
| `analysis.py` | how to compute: methods with no meaning attached to the data | column names; sessions, mice, cohorts; analysis choices |
| `task.py` | how to compute behavior from a trials table | photometry; analysis choices |
| `data.py` | what the data is: sessions, recordings, trials, cohorts, the store, scope | reusable computation; analysis choices |
| `vis.py` | how to draw one result | computation of results; figure layout; sizes, fonts and colors; labels for the caller's columns |
| `scripts/` | which question: the choices, their order, where results go | reusable computation; data handling |

- **`analysis.py` holds every computation, variable-agnostic.** Arrays or
  DataFrames plus arguments go in; results come out. No model formulas, no
  predictor coding for a specific variable set, no hard-coded column names.
  Computation takes two forms:
  - A **function** does one step: one fit, one statistic, one permutation
    draw, one p-value.
  - A **class** does a multi-step analysis, such as fit → null → p-value. It
    calls those functions and holds the parameters, the inputs, every
    intermediate step and the results as attributes, so a run can be
    inspected end to end. Every scheme choice (model, penalty, permutation
    scheme) enters as an argument, a value or a callable, so one class serves
    every analysis of its kind. A class never builds a scheme in.
- **New model, variable set or scheme?** Generalize the existing function or
  class and have the caller pass the specifics. Never add a case-specific
  variant.
- **`data.py` is the only layer that knows both the data and the methods, so
  it is the only layer that joins them.**
  - A `PhotometrySession` method does one session's step on that session's own
    data, routing the computation through `task.py` or `analysis.py`.
  - A `PhotometrySessionGroup` method does one step of an analysis over the
    group. It gathers inputs the group owns — each session's result, by
    `process`; labels and groupings from
    `recordings`; tables an earlier step stored — routes them through an
    `analysis.py` function or class, and stores the result on `self`. A later
    step reads that result from `self`: a script never carries frames between
    steps.
  - Neither chooses its own analysis. Every choice arrives as an argument.
- **A script answers one scientific question and reads like the methods
  section of a paper**: a sequence of group method calls, one per step, every
  choice read from `config.py` and passed as an argument. Beyond those calls a
  script holds its CLI, its output paths, the reading and writing of its
  result tables, its figures and their label text (see Figures under Code
  Conventions), and three kinds of function:
  - a **per-session function** handed to `process`, which applies it to
    every session in the group. That is what `process` is for. The function
    composes `PhotometrySession` methods and `analysis.py` calls for this
    analysis;
  - a **single-use helper**: work that applies only to this analysis and would
    clutter the main body;
  - a **section orchestrator**: a function that runs one section of the main
    body as group method calls, so that section can be reused by a later
    analysis or run on its own with new parameters without editing the
    script.

  None of them holds reusable computation, which belongs in `analysis.py`, and
  none loops over sessions or recordings itself, which is `process`'s job.
- **Decisions flow downward as arguments**: which models, predictors,
  comparisons and schemes, in what sequence. No layer reaches up to
  `config.py` to choose its own analysis.
- **An analysis script draws only figures of its own results.** `--process`
  runs the group method sequence and saves every result table, drawing
  nothing. `--plot` loads the saved tables onto the group and draws them
  through `vis.py`, computing no table and opening no session file. No flag
  does both. Figures combining several analyses are outside the rule.
- Scripts written before these rules that hold reusable computation — a
  permutation loop, a generic helper — are known exceptions to bring into
  line, not patterns to follow.

**Group object rule**: All data loading and session filtering in scripts MUST
flow through `PhotometrySessionGroup`. Never load parquet/HDF5 files and
filter them independently with ad-hoc merges against session metadata — this
risks silently bypassing the canonical filters (`filter_sessions`,
exclusions, etc.). The group object is the single source of truth for which
sessions are in scope. Scripts that currently do ad-hoc merges against
`rec_meta` are known exceptions (FIXME), not patterns to follow.

## Key Patterns

### 1. Exception Logger (`@exception_logger`)

The central pattern for batch processing. Understanding this is essential.

```python
# validation.py
@exception_logger
def validate_strain(session, exlog=None):
    if session['strain'] not in VALID_STRAINS:
        raise InvalidStrain(f"Unknown strain: {session['strain']}")
    return session
```

The decorator intercepts the `exlog` keyword argument:
- `exlog=None` (default): exceptions propagate normally. Used in tests.
- `exlog=[]` (list): exceptions are caught, appended as dicts to the list,
  and the original input (Series or DataFrame) is returned unchanged.

The decorated function's signature always includes `exlog=None` as the last
parameter. The decorator handles it transparently — the function body never
references `exlog` directly.

Error log entry schema: `{'eid': str, 'error_type': str, 'error_message': str,
'traceback': str, 'product': str | None}`.

When adding new validation or processing functions that can fail during batch
processing, decorate them with `@exception_logger` and accept `exlog=None`.

### 2. Error-Log-Driven Filtering

Scripts do not re-validate upstream results. Each session's errors are the
single source of truth in its H5 `/errors` group. There are no per-stage error
log parquets to keep in sync.

**Only a pass that builds a product writes that product's errors.** `log_error`
puts an entry on the session; persisting it is a separate act, and a build
persists by naming `errors` in the same `save_h5` that writes what it built —
`download.py → build_session` is the one that does.
`PhotometrySessionGroup.process` writes nothing: it runs the function,
catches what escapes it, logs it against the session and returns `None` for
that session. An analysis pass therefore reads the store and leaves it as it
found it, and a session that failed carries its error in memory only.

**A session's stored log is its last download run's, and nothing older.**
`scripts/download.py` fetches every session's metadata on every run, writes a
fresh file for each session it builds holding what that fetch logged
(`start_files`), and `build_session` starts from that log and adds its own. No
step preserves, clears or merges entries from an earlier run, and nothing
depends on which step logged an entry. A session a run does not build keeps
its file, log included, as its last build left it.

Three rules keep the stored log honest, all of them in `PhotometrySession`:

- `log_error` drops an entry matching one already held. Opening a file reads
  every entry back onto the session, so a failure that recurs would otherwise
  be recorded again on every run. The traceback is part of the comparison —
  the same type and message raised in two places are two faults.
- `clear_errors(product=None)` drops the entries a previous attempt left, so a
  product that failed last run and builds cleanly now leaves nothing behind.
  A pass re-attempting only some products names each one it clears. The
  download does not use it: its files start fresh.
- `_save_errors` replaces the `errors` tree rather than merging into it: what
  the session holds is the whole log. A cleared product loses its group instead
  of keeping a stale one. The corollary is that a session constructed fresh —
  never opened from its file — must not save `errors` alone, or it writes its
  one entry over everything the file held. `_session_for_processing` builds
  every processed session from its catalog row and reads nothing, so a pass
  that rewrites part of the tree loads it first with
  `ps.load_h5(groups=['errors'])`, as `build_session` does.

`PhotometrySessionGroup.from_catalog(catalog, one, h5_dir=SESSIONS_H5_DIR)`
opens each catalogued session's file once and reads out everything the filters
need: the `/errors` tree, `trials/performance`, `photometry/{region}/raw/qc`
and `video/pose/qc`. That scan is `complete_catalog`, and it leaves
`logged_errors` (list of error_type strings per eid), `fraction_correct`,
`contrasts` and the paw-wheel scalars (`data._XCORR_SCALARS`) on `_catalog`,
and the per-recording QC on `group.photometry_qc`.
`filter_sessions(qc_blockers=...)` then drops sessions carrying a blocking
error type. `qc_blockers` takes either the ordered `config.QC_BLOCKER_STEPS`
table (step label → error types, the default: one mask per step, so the
printout names each step) or a flat set (one mask, `qc_errors`);
`config.ANALYSIS_QC_BLOCKERS` is that table's union. Pass `h5_dir=None` (the default, e.g. in tests), or
`scan_h5=False`, to skip the scan; the columns are then defaulted empty, which
fails the filters reading them rather than passing them by absence.

```python
group = PhotometrySessionGroup.from_catalog(df, one=one, h5_dir=SESSIONS_H5_DIR)
group.filter_sessions(qc_blockers=QC_BLOCKER_STEPS)
```

`group.collect_session_errors()` returns that scan's `['eid', 'logged_errors']`
table on its own, for a script that wants it before the filters run — to append
a synthetic blocker of its own, say. It rescans, so build the group with
`scan_h5=False` and call it explicitly in that case, and the store is read once
rather than twice. Each script decides which error types are fatal for its
purpose.

Every rollup reads through the group and its filters, never by globbing the
store. There is no shared rollup script: a script that wants a flat table
writes it where it reads it, from these three methods. `collect_errors` (the
full log for the filtered sessions), `collect_qc`
(one row per catalogued recording, from `photometry/{region}/raw/qc`, as
`complete_catalog` scanned it) and `collect_pose` (the video table).
`collect_qc` and `collect_session_errors` walk `_catalog` rather than the
filtered view, because what they return feeds `filter_sessions` and the mask
does not exist yet — the same reason `load_performance` does. `PhotometrySessionGroup.from_h5_dir(h5_dir, one, scan_h5=True)`
goes the other way, rebuilding a catalog from the `metadata` groups of files
already written. It also derives the two per-subject rankings — `day_n`, days
since the subject's first session, and `session_n`, that session's dense rank
among the subject's days — because they need every session at once and this is
the method that has them; deriving them in `from_catalog` instead would
recompute them for every analysis script reading `sessions.pqt`. Neither column
is in `SESSION_SCHEMA`, so `enforce_schema` carries them along untouched. Its
`scan_h5` is passed on to `from_catalog`, so `scan_h5=False` reads each file
once instead of twice.

`scripts/download.py → fetch_catalog` builds its catalog another way, from
Alyx: `fetch_metadata` for every session, then `util.rank_subject_days`, then
`util.fix_catalog`, then `from_catalog`. The repair is a TEMPFIX applied to the
session table in the script, before the group exists, and goes when the
upstream Alyx metadata is corrected: it fills empty regions from the subject's
other sessions and from `metadata/fibers.csv`, corrects region names and
derives `target_NM`. It logs nothing. `PhotometrySession` reads `brain_region`
off its catalog row to name the photometry columns, so the build has to
iterate the repaired table. The repaired values reach a session's file when
the session is built, through the metadata the build writes.

### 2b. The Download Build

`scripts/download.py` builds the whole store. Every product is built on every
run: nothing is read back, skipped, or compared against what the file already
holds. `build_session(ps)` is four straight-line blocks — `build_trials`,
`build_photometry`, `build_wheel`, `build_video` — and then
`ps.save_h5(mode='w')`, which rewrites the file whole.

Block order is load-bearing: trials come first because the response cuts read
`ps.trials`, and the wheel precedes the video because `run_pose_qc` reads
`ps.wheel_velocity`. A product finds its input because the block above it left
it on the session.

A step never runs on data that failed to arrive, and nothing is blocked by a
failure it does not depend on. Three places hold that rule:

- Within a block, the single `try`: a failed step abandons the steps below it,
  which read what it would have built.
- Across blocks, `build_session` runs the other three only when `build_trials`
  left a trials table. Missing behavioral data is fatal to the whole session:
  the photometry and wheel cuts read `ps.trials`, and a session without it is
  not analysed, so its video is not built either.
- In `build_video`, whose fetches are caught separately, each QC step runs only
  when every dataset it reads is on the session: the clock check needs the
  camera times; the pose check needs the pose, the camera times and the wheel
  velocity.

A skipped step logs nothing. The fetch that failed has already logged the
missing data under its own error type, so each fault appears in `errors/` once.

Order matters within a block too, and for a second reason: which error a
failure is logged as. `build_photometry` fetches the extracted bands before the
neurophotometrics table because `fetch_photometry` is the only step that tells
an absent recording from an unextracted one — `MissingRawData` or
`MissingExtractedData`, both in `config.ANALYSIS_QC_BLOCKERS` — where
`fetch_neurophotometrics` raises a bare `ALFObjectNotFound` for the same
session, which blocks nothing. Put the unclassified fetch first and it
abandons the block before the classification is reached, and the session is
analysed with no photometry in it. `validate_qc` still runs before anything is
computed from the bands, which is the invariant that ordering has to keep: a
band inversion means the channels are not the bands they are labelled. Fetching
is not computing.

`build_session` opens with `ps.load_h5(groups=['errors'])`. `main` has just
written the session's file fresh with what this run's metadata fetch logged,
so the log the build writes is the whole run's. It is the one thing the build
reads from the store.

Each block is one `try`, reproducing the boundary the pipeline had when every
modality was its own script: a fatal step abandons its block, logs one error
against that modality, and the next block still runs — the trials block
excepted, as above. Within a block some checks
are non-fatal — `validate_event_completeness` and `validate_block_structure` in
trials are caught inline and logged, and an incomplete event set in photometry
degrades the response cut to the events that survive rather than abandoning it.
Video's three raw fetches are caught separately, so a session with no
LightningPose still contributes its motion energy and its camera clock.

The CLI narrows which sessions run:

| flag | effect |
|---|---|
| `--workers N`, `-w N` | parallel worker processes |
| `--session-type` | restrict to the named `config.SESSION_TYPES` |
| `--target-NM` | restrict to sessions carrying a recording from one of the named `config.VALID_TARGETNMS`, and to those recordings |

`--target-NM` narrows the recordings too, because `group.sessions` names the
fibers that survived `filter_sessions` and `build_session` builds the fibers the
session names. The file is rewritten whole, so a mixed-fiber session built
under it loses the products of the fibers not named. Build the whole store, or
name every target the session carries.

`main` runs `fetch_catalog` first, then `filter_sessions` with every analysis
filter switched off — those are the criteria a session must clear to be
*analysed*, not to be built, and the raw-photometry QC filter especially, since
it reads the QC this pass exists to compute. `exclude_eids` is off with them:
a session in `config.EIDS_TO_DROP` is dropped from analysis for a signal
artifact and is still built. `exclude_subjects` stays on, so the test mice and
the mice outside the project in `config.SUBJECTS_TO_EXCLUDE` are catalogued,
since `fetch_catalog` runs before any filter, but never built.

### 3. PhotometrySession Lifecycle

Lazy loading — a freshly constructed session carries its metadata and nothing
else. Data attributes are not pre-set to `None` or `{}`: an attribute exists
once something has put it there, so reading one that no step has filled is an
`AttributeError`, not a silent empty value. `hasattr` is therefore the presence
check throughout, and a processing method whose input is missing raises for the
caller to catch and log.

```python
ps = PhotometrySession(session_row, one=one)
# no ps.trials, no ps.photometry, no ps.photometry_responses, ...

ps.load_trials()          # populates ps.trials
ps.load_performance()     # ps.performance, from H5 or scored from the trials
ps.load_raw_photometry()  # ps.photometry['GCaMP'], ps.photometry['Isosbestic']
ps.load_photometry()      # ps.photometry['GCaMP_preprocessed'], from H5 or built
ps.load_responses('photometry')   # ps.photometry_responses, from H5 or cut
ps.load_photometry_qc()           # ps.photometry_qc, from H5 or scored
ps.load_neurophotometrics_qc()    # ps.neurophotometrics_qc, from H5 or scored
ps.load_raw_wheel()       # ps.wheel_position, the irregular encoder samples
ps.load_wheel()           # ps.wheel_velocity at WHEEL_FS, from H5 or built
ps.load_responses('wheel')        # ps.wheel_responses, from H5 or cut
ps.load_camera_times()    # ps.pose_times, from H5 or Alyx
ps.load_pose()            # ps.pose, from H5 or Alyx
ps.load_motion_energy()   # ps.motion_energy, from H5 or Alyx
ps.load_video_times_qc()          # ps.video_times_qc, from H5 or scored
ps.load_pose_qc()                 # ps.pose_xcorr, from H5 or correlated
ps.load_responses('video')        # ps.movement_responses, from H5 or cut
ps.fetch_video_qc()               # ps.video_qc, always from Alyx, never stored
ps.set_manual_qc(field, value)    # a hand-set verdict, written on its own
ps.load_hmm(k)                    # one K's DDM-HMM fit, from H5; raises if absent
```

Three tiers of method sit under this. `fetch_*` takes Alyx in and puts a session
attribute out, nothing else: `fetch_trials`, `fetch_photometry`,
`fetch_neurophotometrics`, `fetch_wheel`, `fetch_camera_times`, `fetch_pose`,
`fetch_motion_energy`. `extract_*` and `run_*_qc` read their inputs off the
session attributes, compute, and assign the result back; they never fetch and
never save. Every derived product has exactly one of them; the fetch-only
products — `trials/table` and the raw groups — have none:

| product | computation |
|---|---|
| `trials/performance` | `extract_performance` |
| `photometry/preprocessed` | `extract_preprocessed_photometry` |
| `wheel/preprocessed` | `extract_wheel_velocity` |
| `video/preprocessed` | `extract_movement_signals` |
| `photometry/responses`, `wheel/responses`, `video/responses` | `extract_responses` |
| `photometry/neurophotometrics/qc` | `run_neurophotometrics_qc` |
| `photometry/raw/qc` | `run_photometry_qc` |
| `video/times/qc` | `run_video_times_qc` |
| `video/pose/qc` | `run_pose_qc` |

`load_*` is the third tier, and the convenience one: it answers "give me this,
and repair it if it is missing". `scripts/download.py` does not use it at all —
it sequences the `fetch_*` and computation calls itself, so each raw dataset is
fetched once per session and each modality's H5 group is written once. That is
the layering rule for the download path: it fetches its raw materials, holds
them on the session, and processes them, never reading the store mid-build.

Load methods are therefore not pure readers. Each reads in order — the session
attribute if it is present, else the stored product, else fetch and process —
and writes what it built, so a session with an empty H5 fills itself from Alyx.
The first tier is a plain `hasattr` check; there is no staleness comparison and
no rebuild set, because a stored product is whatever the last download run
wrote. `load_raw_photometry` and `load_photometry` stay separate — one method
returning either raw or preprocessed is how an analysis silently runs on the
wrong signal.

`config.store_raw` decides whether the raw datasets fetched from Alyx
(`photometry/raw`, `wheel/raw` and video's three datasets) are products at all.
It ships off, because `data/sessions` is already 14 GB of derived data and the
ONE cache is where raw bytes belong. With it off they are fetched by whatever
needs them and then discarded — nothing writes them, so the load methods go to
Alyx every time. With it on they are saved to the H5 like any other product,
each raw load method (`load_raw_photometry`, `load_raw_wheel`,
`_load_raw_video`) reads its stored copy instead of fetching, and the files
become self-contained. QC is unaffected either way: `raw/qc` is computed data in
its own right and is written whether or not the raw it scored was kept, which is
why `photometry/{region}/raw/qc` can exist in a file that stores no
`photometry/raw`.

QC is a product like any other. `run_neurophotometrics_qc` scores the
neurophotometrics source table into `photometry/neurophotometrics/qc`;
`run_photometry_qc` scores the raw bands into `photometry/{region}/raw/qc`. Both store flat `{metric: value}`
attrs, with the band suffixed into the metric name
(`n_unique_samples_GCaMP`) because QC is split per region but not per band.
`run_photometry_qc` issues two `qc_signals` calls over the same windows —
`config.QC_UNDETRENDED_METRICS` without detrending, the rest with it — and
reduces each metric's windows by `config.QC_SLIDING_AGG`.

Video's QC hangs off the product it characterizes rather than off the modality:
`run_video_times_qc` scores the camera clock into `video/times/qc`
(`length_discrepancy`, `framerate_from_tpts`, and it raises `VideoLengthError`
itself when the discrepancy reaches `config.LENGTH_MISMATCH_THRESHOLD`), and
`run_pose_qc` correlates paw speed against wheel speed into `video/pose/qc`. The latter is the
one cross-modal product — it needs the wheel as well as the pose, which is why
the video block runs after the wheel block in the download pass. A session
with good pose but no wheel has no `video/pose/qc`: `build_video` skips the
check, and the wheel block's own missing-data error is the record of why.

Manual QC is not a product either, but it is stored. `photometry/{region}/
manual_qc` and `video/manual_qc` hold `config.LP_QC_LABELS`-keyed verdicts from
`config.IBL_QC_VALUES`, set by hand in the viewers — per recording for
photometry, per session for video, because there is one fiber per region and one
camera. `set_manual_qc(field, value, region=None)` validates both arguments
and writes that one verdict directly, rather than through `save_h5`, so what is
persisted does not depend on what the session is holding. `_clear_manual_qc
(modality)` drops the verdicts where the raw data is refetched, because they
were passed on samples that have just been replaced.

The eight `config.VIDEO_QC_COLS` leftCamera labels are **not** a product.
`io.get_video_qc(eid, one)` fetches them from Alyx on every use and nothing
stores them: they change when IBL re-runs its QC, independently of anything in
this repo.
`PhotometrySession.fetch_video_qc` is the per-session wrapper; the pose rollup
fetches the whole set itself and passes it to `collect_pose(video_qc=...)`.

`load_responses(modality, events, window)` serves every modality, dispatching
through `_RESPONSE_MODALITIES` to that modality's preprocessed-signal loader,
result attribute, and the extraction arguments to fall back on when the caller
names none — that fallback is how `load_responses('wheel')` alone cuts
stimOn → choice rather than the photometry window.

The wheel's H5 label is `velocity`: one channel, but the label level stays so
every modality's handlers walk labels the same way, and it names the
preprocessed product rather than the raw position stored underneath it.
`fetch_wheel` fetches ONE's `_ibl_wheel.position` + `.timestamps` — the
irregular encoder samples, kept irregular — and `extract_wheel_velocity` hands
them to `analysis.differentiate(series, fs)`, which interpolates onto the
`WHEEL_FS` grid before differentiating, matching
`brainbox.behavior.wheel.velocity_filtered` at its default corner frequency and
order. Only the velocity is gridded; the position stays raw.

The video modality carries three raw products rather than one, because its three
datasets are fetched by separate ONE calls and fail separately:
`video/times` (the per-frame clock), `video/pose` (LightningPose keypoints) and
`video/motion_energy`. `_RAW_VIDEO_DATASETS` maps each to its session attribute,
its ONE dataset and the exception raised when Alyx lacks it, and one private
`_load_raw_video(product)` serves all three. All three are frame-indexed, with
no time axis of their own, which is what keeps `video/pose` and
`video/motion_energy` free of `video/times` as an input. `_movement_signals` is
the `video/preprocessed` load method: it reads the stored `video/{label}/
preprocessed` channels or resamples the raw onto the `POSE_FS` grid via
`extract_movement_signals`, logging a missing pose or motion energy against its
own product and leaving the other's channels intact. Missing camera times
propagate — nothing can be placed on the session clock without them. The
`motion_energy` group is both the raw product and a movement channel, so it
holds its raw frames beside its `preprocessed` and `responses` subgroups.

`extract_responses(signals, events=..., window=...)` is signal-source agnostic:
it cuts peri-event matrices out of any `label -> pd.Series` mapping and returns
`dict[label, xr.DataArray]` with dims `(event, trial, time)`, leaving the
caller to assign it. Photometry passes `ps.photometry[PREPROCESSED_BAND]`
(labels are brain regions) and assigns `ps.photometry_responses`; video passes
`ps._movement_signals()` with `events=MOVEMENT_EVENTS` (labels are movement
channels) and assigns `ps.movement_responses`. Each movement channel carries
the full event axis; its own response event is selected at read time via
`config.LABEL2EVENT`, and its baseline is the `stimOn_times` cell.

The window is `(t0, t1)`. `t1` is either seconds relative to the event, or the
name of a `ps.trials` column holding each trial's own window end — that second
form is the wheel's cut, `window=(0.0, 'response_times')`. Every trial still
shares one time axis spanning to the longest trial and is NaN-padded beyond its
own endpoint. The `trial` coordinate is the `trial` column of `ps.trials`, not
the row position, so responses stay aligned to their trials after filtering.

Truthiness (`if ps.photometry_responses`) checks whether any label has been
extracted; use `region in ps.photometry_responses` to check a specific one.
`subtract_baseline` and `mask_subsequent_events` operate on one label's
DataArray at a time — pass `ps.photometry_responses[region]`.

Access data attributes directly, not through getters. The class extends
`PhotometrySessionLoader` from `brainbox.io.one`.

HDF5 round-trip: `save_h5()` writes all available data groups, appending by
default; `save_h5(mode='w')` truncates first, which is how the download pass
rewrites a file whole. `load_h5(fpath)` populates all available groups and
adopts `fpath` as `self.filepath`, so a later save writes back to the file the
data came from. Both dispatch to per-group
handler functions via `_SAVE_HANDLERS` / `_LOAD_HANDLERS` registries keyed
by top-level group name (`metadata`, `errors`, `photometry`, `trials`,
`wheel`, `video`, `hmm`). Adding a new top-level group means writing a handler pair
and registering it in both dicts. See README for the on-disk layout.

Beneath the top-level handlers sit five save/load pairs keyed by the **data
structure** they carry rather than by modality. Each is pure: it takes one
`h5py.Group` plus a payload and never touches the session object. The
orchestrator creates the group (`_replace_group`) and loops over regions or
labels, handing each pair one group and one payload.

| pair | payload | used for |
|---|---|---|
| `_save_time_series` / `_load_time_series` | time-indexed `pd.Series` (one signal, dataset `signal`) or `pd.DataFrame` (one dataset per column) | preprocessed photometry, raw wheel position, preprocessed wheel velocity |
| `_save_peri_event_matrix` / `_load_peri_event_matrix` | `xr.DataArray(event, trial, time)` | responses, whether the label is a brain region (`photometry/`), the wheel (`wheel/`) or a movement channel (`video/`) |
| `_save_scalars` / `_load_scalars` | flat `dict[str, float]` stored as group attrs | QC metrics, preprocessing diagnostics |
| `_save_frame_data` / `_load_frame_data` | index-free `np.ndarray` (dataset `values`) or `pd.DataFrame` (one dataset per column) | the three raw video datasets |
| `_save_attrs` / `_load_attrs` | flat `dict` of scalars and 1-D arrays stored as group attrs, bytes decoded to str; `keys=` restricts the read | `photometry/{region}/manual_qc`, `video/manual_qc` (`keys=LP_QC_LABELS`), `hmm/ddm-k{K}` run summary and parameters |

`_save_frame_data` replaces only the group's datasets, not the group, because
`video/motion_energy` holds this product beside the movement channel's
`preprocessed` and `responses` subgroups. `_save_attrs` likewise sets attrs
in place rather than replacing its group, so writing one verdict leaves a
session's other verdicts standing.

`hmm/ddm-k{K}` holds one imported DDM-HMM fit per K: the per-trial columns as
datasets (`_write_dataframe`, trial identity in `trial`) and the run summary
and parameters as attrs. `_save_hmm` replaces the whole `hmm` group, and an
empty `ps.hmm` deletes it. `load_hmm(k)` returns the stored fit without
assigning it to `ps.hmm`, so a later save cannot erase the other Ks.

`_read_label_products(modality_group, product, read)` reads every
`{label}/{product}` subgroup of one modality in one call, for the loads that
want the whole mapping rather than one label; `_read_label_responses` is the
`responses` case of it. Subgroups that do not carry the named product — the raw
and QC groups sitting beside the labels — drop out on their own, so there is no
skip list to keep in sync.

Two products mix structures and so keep their own pairs.
`video/pose/qc` holds arrays plus a scalar (`_save_pose_xcorr` /
`_load_pose_xcorr`). `trials/performance` holds scalars plus the session's
`contrasts` list, which `_save_scalars` could not carry, so
`_save_performance` writes that one entry as a dataset and hands the rest to
`_save_scalars`.

`trials/performance` is the behavioral scoring of `trials/table`:
`load_performance` reads it or scores the table with `extract_performance` —
scores only, no psychometric fit, with `zero_contrast_bias_shift` added where
the session type has blocks. `complete_catalog` joins `fraction_correct` and
`contrasts` onto `_catalog` when the group is built, so
`filter_sessions(min_performance=..., required_contrasts=...)` bites without a
prerequisite call. Neither filter skips itself when its column holds nothing: a
session with no stored performance scores NaN for `fraction_correct` and holds
an empty `contrasts`, and is dropped by both.
`PhotometrySessionGroup.load_performance` remains for a script wanting every
performance metric per session rather than the two the filters read.

### 3b. PhotometrySessionGroup Lifecycle

```python
group = PhotometrySessionGroup.from_catalog(SESSIONS_FPATH, one=one)
group.filter_sessions(session_types=('biased', 'ephys'), targetnms=TARGETNMS_TO_ANALYZE)
```

- `group.recordings` — property, and the table of record: one row per region,
  scalar columns, plus `fiber_idx`. `_catalog` exploded on the parallel list
  columns, then narrowed to the rows `filter_sessions` kept. Every filter is a
  test of one of these rows and there is one mask over them, so nothing else
  decides what is in scope. Always reflects the last `filter_sessions` call.
- `group.sessions` — property: the sessions of `recordings`, one row each,
  with the `brain_region`, `hemisphere` and `target_NM` lists rebuilt from the
  recordings that survived. A regrouping of `recordings` with no mask of its
  own: a session is in it only if one of its recordings passed every filter,
  and a fiber a filter dropped is absent from the row `process` hands
  `PhotometrySession`, so no per-session pass can load, measure or fit it. A
  session the catalog never gave a region is one recording with a blank
  fiber. It is listed, with empty lists, while the target-NM and photometry-QC
  filters are off, which is how the build passes reach it.

`from_catalog` applies `enforce_schema` and `validate_parallel_lists` before
constructing the object. `filter_sessions(targetnms=TARGETNMS_TO_ANALYZE)` is
the explicit default — pass `targetnms=False` to skip the target filter.

`filter_sessions` builds one bool mask per filter that runs and keeps them,
in flow order, as the columns of `group.filter_masks`: excluded subjects,
target-NM, session type, one column per `qc_blockers` step, photometry QC,
then excluded eids, lab, start time, pose QC, performance, contrasts and, last,
`duplicate session`. `_filter_mask` is their row-wise AND, and
`group.recordings_after(step)` the recordings passing every column up to and
including `step` — one stage of the flow. The printout is cumulative: the
starting count, then each step that removes recordings every earlier step
kept, with the count left after it, so a recording is counted once, at the
first step it fails. A step removing nothing is not printed. The column order
is the flow order the dataset overview draws, so it must match
`config.QC_BLOCKER_STEPS`.

Deduplication is the last step (`deduplicate=True`; `False` skips it). It
resolves each (subject, `day_n`) among the sessions every earlier mask kept,
so a session another filter removed never competes. Every day still holding
more than one session keeps the earliest `start_time` and logs
`TrueDuplicateSession` in `group.duplicate_log`, read by
`scripts/response_encoding.py` and `scripts/dataset_overview.py`. `deduplicate=False`
leaves `duplicate_log` unset; `scripts/photometry_qc.py` passes it so every
recording is scored.

Two filters judge a fiber rather than a session and can keep one of a
session's fibers while dropping another: the target-NM filter and
`filter_sessions(photometry_qc=PHOTOMETRY_QC_THRESHOLDS)`. A session whose
every fiber they remove leaves `sessions` with them. The
latter compares each recording's stored raw QC — `collect_qc` columns, a metric
with the band suffixed on — against the `(comparison, cutoff)` pairs in
`config.PHOTOMETRY_QC_THRESHOLDS`, and keeps only recordings clearing every
one, so a session holds on to the regions that pass and loses the rest. A
recording whose `photometry/{region}/raw/qc` group is absent has no value to
compare and fails. Pass `photometry_qc=False` to skip it — which any group over
sessions whose QC has not been built must do, or it keeps nothing.

`filter_sessions(pose_qc=...)` takes thresholds of the same shape over the
paw-wheel timing check, and is off by default. `complete_catalog` reads each
file's `video/pose/qc`, reduces it with `_add_xcorr_scalars` and joins the
result onto `_catalog` by session, as it does `fraction_correct`, so the
values are columns of `group.recordings` and the filter tests the row. The
columns are `data._XCORR_SCALARS`: the signed `drift`, a `peak_lag_*` and a
`peak_val_*` for each third of the session (`early`, `mid`, `late`), and
three summaries to threshold on, `min_peak_val`, `abs_lag` and `abs_drift`,
since one cutoff cannot bound a signed value on both sides. It judges the
session, so every fiber of a failing session goes. A session with no stored
check holds NaN and fails, and most sessions hold no LightningPose, which is
why the filter ships off.

### 4. Parallel List Columns

`brain_region`, `hemisphere`, and `target_NM` are parallel lists on each
session row. They must always have matching lengths. A session recording from
VTA and SNc looks like:

```python
brain_region = ['VTA', 'SNc']
hemisphere   = ['l',   'r']
target_NM    = ['VTA-DA', 'SNc-DA']
```

When exploding sessions to one row per recording, explode all three together:
`df.explode(['brain_region', 'hemisphere', 'target_NM'])`.

### 5. Schema Enforcement

`enforce_schema(df, SESSION_SCHEMA)` fills missing columns with typed defaults
and initializes list columns (replaces NaN with `[]`). Called when loading
`sessions.pqt` to ensure downstream code can assume columns exist.

## Development Principles

- **Specs go in `specs/`.** Write design specs and implementation plans to
  `specs/` before starting work. Never put spec files in `scripts/` or other
  code directories.
- **Tickets go in `tickets/`, never committed.** `tickets/` is gitignored
  local working notes; never stage or commit ticket files.
- **No backward compatibility shims.** This is an active development project,
  not a library with external consumers. When renaming, delete the old name
  everywhere. No aliases, no re-exports, no deprecation wrappers.
- **Run `ruff check` and the full test suite (`pytest`) only before pushing
  code**, not after every small edit. Trust the code between pushes.
- **Small, modular commits.** Each commit should do one thing. Prefer many
  focused commits over one large commit.

## Code Conventions

- **Naming**: bare nouns preferred for metrics (`fraction_correct`). Prefixes
  `validate_`, `get_`, `compute_`, `run_`, `fit_` clarify intent on verbs.
- **Docstrings**: numpy-style for functions with 3+ parameters. Omitted when
  self-documenting.
- **Parquet for tabular data, HDF5 for session data**: `sessions.pqt` is the
  central catalog; signals, trials, and responses live in `data/sessions/{eid}.h5`.
- **Analysis outputs go in `results/`**: each analysis script writes to its
  own subdirectory (`results/response_encoding/`, `results/ddm-hmm/`). Output
  paths are defined in `config.py`.
- **Error logs**: unified schema `['eid', 'error_type', 'error_message',
  'traceback', 'product']` (`util.LOG_COLUMNS`). Each session's errors live in
  its H5 `errors/` tree, one group per product, written only by the pass that
  builds the product and rewritten whole on every attempt. See Key Pattern 2.
- **Figures**: every figure is a publication panel drawn at its printed size,
  so it needs no rescaling later.
  - **One panel per figure.** A script saves each axes as its own file.
    Composite figures are assembled outside the analysis scripts.
  - **Size**: `vis.set_plotsize` sizes the axes to a `config.AXES_SIZES`
    entry: `small` (2 × 2 cm) for a simple panel, `medium` (4 × 4 cm) for one
    with several groups or long tick labels. A drawer never sets `figsize`
    and never calls `tight_layout` or a layout engine, both of which reset
    the size. Figures are saved with `bbox_inches='tight'`.
  - **Text**: 6 pt everywhere, set once in `config.py` (`TICKFONTSIZE`,
    `LABELFONTSIZE` and the rcParams). A drawer never passes `fontsize`.
    Colors come from `config.py` too (`TARGETNM_COLORS`, `NM_COLORS`).
  - **Labels** name the plotted quantity and its unit ("Median log RT (log
    s)"), never a column name. The script owns the text as a constant beside
    the columns it labels (`FEATURE_LABELS`, `PARAM_LABELS`) and passes it to
    the drawer.
  - **Nothing covers the data.** A legend sits beside the axes
    (`vis._legend_outside`). A test result sits above the top spine
    (`vis._annotate_above`). Tick labels that would collide are rotated.
  - **A panel that shows a comparison prints its test's p**, formatted by
    `vis._format_pvalue`.
  - **Every mark is defined.** The drawer's docstring states what each point,
    bar and band is, for example "mouse mean ± 1.96 × SEM over its sessions"
    or "model mean ± Wald 95% CI", so a caption can be written from it.
  - **Groups of different sizes are shown on a common scale**: fractions
    within each group, not raw counts, as in `vis.plot_confusion_matrix`.
  - **A new or changed figure is rendered and looked at** before it is done.
    Tests do not see crowding.
- **Signed-zero in `signed_contrast`**: zero-contrast trials encode stimulus
  side via IEEE 754 signed zero (`-0.0` = left, `0.0` = right). `unique()`,
  `sorted()`, `set()`, `==`, and pandas `groupby` all treat `-0.0 == 0.0` and
  will collapse the distinction. Use `np.signbit()` when side matters at zero
  contrast, or use the `stim_side` column (the authoritative source).

## Testing

Tests use `pytest` with synthetic fixtures. No Alyx calls.

| Test file | Covers |
|---|---|
| `test_data.py` | PhotometrySession validation, loading, preprocessing |
| `test_validation.py` | `@exception_logger`, all `validate_*` functions |
| `test_task.py` | Block structure, psychometric fitting |
| `test_analysis.py` | Response extraction, bleaching tau |
| `test_util.py` | Session utilities, error log merging, schema enforcement |
| `test_io.py` | Query functions (mocked ONE) |
| `test_vis.py` | Plotting functions |
| `test_task_performance.py` | Task-performance script: CLI, the `--process` table and config writes, the `--plot` table reads |
| `test_dataset_overview.py` | Attrition flow counts, valid-session packing, error-log assembly |
| `test_wheel.py` | Wheel raw, preprocessed and response products |
| `test_response_encoding.py` | Encoding models: condition traces, donor frames, masking diagnostics, per-target table, figure loops, per-window output paths, result-frame reads, the two-pass run, CLI |
| `test_response_behavior.py` | Behavior models: activity measures (baseline, adaptive and fixed slopes), donor frames, per-recording fits, target table, figure loops, output paths, CLI |
| `test_download.py` | Catalog fixups, the per-modality build pass, the download CLI |
| `test_import_ddm_hmm.py` | DDM-HMM fit reading, trial alignment, the per-session `hmm` write |
| `test_ddm_hmm_overview.py` | Stored-fit join, no-response-state stripping, state curves and transition traces, per-state parameter table, response-measure join, per-mouse behavioral and neural figure loops |
| `test_ddm_hmm_cca.py` | DDM-HMM state CCA: trial preparation, per-(fiber, state) fits, DDM block and centering, cohort CCAs, pairwise ρ, behavioral PC1, table round-trip, figures, CLI |
| `test_lagged_kernels.py` | Lagged-kernel rerun: state mapping, scope join, precision pooling, stimulus and feedback features, PC1 ρ, table round-trip, panels F and H, CLI |
| `test_export_archive.py` | Standalone reader, export config template and reader, H5 path copy, the archive build |
| `test_cosyne2027.py` | COSYNE behavior models: drop-one tables, formula terms, per-recording fits of both models, per-target tables with their FDR families |
| `test_cosyne2027_figure.py` | COSYNE figure computations: dataset counts, SVG splicing, masked-unsubtracted traces, session halves, engagement labels |

Key fixtures in test files:
- `mock_session_series()` — synthetic session metadata row
- `mock_photometry_data()` — synthetic signal with known bleaching/correlation
- `mock_photometry_session()` — PhotometrySession with injected data

Pattern: test exceptions via `pytest.raises(ExceptionType)` without `exlog`.
Test `@exception_logger` behavior by passing `exlog=[]` and checking the list.

**Visualization tests**: Only test things that affect plot interpretation and
aren't trivially assigned: data transformations, rearrangements, the mapping
of values to visual encodings, and text that must stay clear of the data
(compare rendered window extents, as `test_vis.py → _legend_clear_of_axes,
_text_above_axes` do). Skip tests for things like panel count or figure size
that are obvious from reading the code.

## Environment

Requires `ibllib` (`photometry-integration` branch) and `ibl-photometry`
(`develop` branch). Core dependencies (`xarray`, `statsmodels`,
etc.) and dev tools (`pytest`, `ruff`) are declared in `pyproject.toml`
with optional `[ibl]` and `[dev]` groups. See `README.md` for full
install instructions.

**Docs**: [IBL](https://docs.internationalbrainlab.org/) · [ONE API](https://int-brain-lab.github.io/ONE/)
