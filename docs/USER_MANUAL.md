# MC-BRIDGE User Manual

**Version:** 1.1.0  
**Updated:** November 2026  
**License:** MIT

## Contents

1. [Install and verify](#1-install-and-verify)
2. [Run a first analysis](#2-run-a-first-analysis)
3. [Choose and use an interface](#3-choose-and-use-an-interface)
4. [Understand the receiver architecture](#4-understand-the-receiver-architecture)
5. [Run common workflows](#5-run-common-workflows)
6. [Configure a simulation scenario](#6-configure-a-simulation-scenario)
7. [Manage runs, results, and provenance](#7-manage-runs-results-and-provenance)
8. [Develop and extend MC-BRIDGE](#8-develop-and-extend-mc-bridge)
9. [Plan efficient runs](#9-plan-efficient-runs)
10. [Use the stage and command reference](#10-use-the-stage-and-command-reference)
11. [Maintain the workspace](#11-maintain-the-workspace)
12. [Troubleshoot problems](#12-troubleshoot-problems)
13. [Appendix A. Glossary](#appendix-a-glossary)

## How to use this manual

MC-BRIDGE models an OECT-based molecular-communication receiver, from molecular release through symbol decisions and receiver analysis.

Start with the task index below. Operator procedures are in Sections 1 to 7. The model and source-tree extension contracts are in Sections 4 and 8. Command details and recovery procedures are in Sections 10 to 12.

### Scope and conventions

MC-BRIDGE saves intermediate transport, binding, current, noise, and decision statistics so you can trace unexpected results. Treat the reference configuration and supplied checks as software baselines. Use measured parameters and separate validation for a specific device.

- Run commands from the repository root unless stated otherwise.
- Paths are relative to the repository root.
- Multiline commands use a backslash. In PowerShell, place the command on one line or replace each backslash with a backtick.
- Values in `config/default.yaml` describe a reference scenario, not universal device constants.
- A smoke run checks software operation. It is not a statistically precise receiver study.

### Task index

| Task | Section |
| --- | --- |
| Install on Windows | [Windows setup](#13-windows-setup) |
| Install with `venv` or Conda | [Manual installation](#14-manual-installation) or [Conda installation](#15-conda-installation) |
| Check the installation | [Verify the installation](#16-verify-the-installation) |
| Complete a small run | [Run a first analysis](#2-run-a-first-analysis) |
| Choose between the dashboard, CLI, and Python API | [Choose an interface](#31-choose-an-interface) |
| Sweep SER against molecule budget | [Stage 01 workflow](#51-sweep-ser-against-molecule-budget-stage-01) |
| Estimate LoD against distance | [Stage 02A workflow](#52-estimate-lod-against-distance-stage-02a) |
| Build a Hybrid decision surface | [Stage 02B workflow](#53-build-the-hybrid-decision-surface-stage-02b) |
| Compare matched-control branches | [CTRL comparison](#54-compare-matched-control-on-and-off) |
| Study symbol timing, ISI, and guard intervals | [Timing workflows](#55-study-symbol-timing-isi-and-guard-intervals) |
| Create a scenario YAML file | [Configure a simulation scenario](#6-configure-a-simulation-scenario) |
| Stop or resume a run | [Stop and resume](#72-stop-and-resume) |
| Find a CSV, figure, log, or cache | [Results workspace](#73-results-workspace) |
| Understand a result column or metric | [Interpret the main metrics](#76-interpret-the-main-metrics) |
| Find a model implementation | [Component map](#82-component-map-and-contracts) |
| Add or replace a physical model | [Replace a receiver component](#83-replace-a-receiver-component) |
| Add a configuration field | [Extend the configuration](#84-extend-the-configuration) |
| Change an output schema or cache key | [Artifacts and cache identity](#85-artifacts-provenance-and-cache-identity) |
| Add an analysis stage | [Add a source-tree stage](#86-add-a-source-tree-stage) |
| Choose focused tests | [Test an extension](#87-test-an-extension) |
| Clear generated state | [Maintain the workspace](#11-maintain-the-workspace) |
| Diagnose a failure | [Troubleshoot problems](#12-troubleshoot-problems) |

## 1. Install and verify

### 1.1 Requirements

| Item | Requirement |
| --- | --- |
| Python | 3.11, 3.12, or 3.13 |
| Operating system | Windows, Linux, or macOS |
| Distribution | Cloned repository or downloaded source archive |
| Disk access | Write access to the checkout and `results/` |
| Optional hardware | More CPU cores and memory for large Monte Carlo studies |

The documented setup installs the checkout in editable mode. Python source changes then take effect without reinstalling the package. A regular (non-editable) installation is not supported: the configuration files are not part of the package, and the runners expect to work in a checkout.

### 1.2 Obtain the source

```bash
git clone https://github.com/athan614/MC-BRIDGE_Simulator.git
cd MC-BRIDGE_Simulator
```

For a published release, use its Git tag or source archive. Record the release tag or commit with results that you intend to keep.

### 1.3 Windows setup

From the repository root, double-click `Setup_MC-BRIDGE.bat` or run:

```powershell
.\Setup_MC-BRIDGE.bat
```

The setup creates `.venv`, installs the core and dashboard dependencies, checks imports, creates the results workspace, and opens the dashboard.

```powershell
.\Setup_MC-BRIDGE.bat --no-launch
.\Setup_MC-BRIDGE.bat --freeze
.\Setup_MC-BRIDGE.bat --dev
```

- `--no-launch` installs without opening the dashboard.
- `--freeze` uses the resolved Python 3.11 dependency snapshot in `requirements.lock.txt`.
- `--dev` also installs test and development tools.

Run `.\Launch_MC-BRIDGE.bat` to open the dashboard later.

### 1.4 Manual installation

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Linux or macOS:

```bash
source .venv/bin/activate
```

Install the core and dashboard packages:

```bash
python -m pip install --upgrade pip wheel setuptools
python -m pip install -e ".[ui]"
python setup_project.py
```

Use `python -m pip install -e ".[ui,dev]"` for development. To reproduce the resolved Python 3.11 dependency snapshot, run:

```bash
python setup_env.py --use-freeze --extras ui --editable
```

### 1.5 Conda installation

```bash
conda env create -f environment.yml
conda activate mc-bridge
python setup_project.py
```

### 1.6 Verify the installation

```bash
mc-bridge --version
mc-bridge-pipeline --version
mc-bridge-dashboard --version
python -m pip check
```

Each MC-BRIDGE command should print:

```text
MC-BRIDGE 1.1.0
```

Run the deterministic receiver check:

```bash
python examples/quickstart.py
```

Expected final line:

```text
mode=MoSK symbols=8 SER=0
```

If a command is unavailable, try its module form, such as `python -m analysis.run_core_stages --version`, then follow [Command not found](#121-command-not-found).

### 1.7 Update or remove an installation

For a Git checkout, save custom scenarios and inspect local changes before updating:

```bash
git status
git pull --ff-only
python -m pip install -e ".[ui]"
```

For release archives, create a fresh environment for the newer release. Do not copy caches between versions unless the release notes state that their identities are compatible.

When updating from 1.0.x, start 1.1.0 runs in a new results folder, or back up and clear the old one (see [Reset cache or all generated results](#112-reset-cache-or-all-generated-results)). Threshold files, resume states, and caches written by 1.0.x are not reused, and only the SER-versus-budget tables are filtered by configuration (see [Sweep SER against molecule budget](#51-sweep-ser-against-molecule-budget-stage-01)), so other tables could mix rows of both versions.

To remove MC-BRIDGE, preserve any required scenarios and results first. Uninstall `mc-bridge-simulator` if it was installed outside `.venv`, then remove only the dedicated environment and checkout you no longer need. Generated results may be stored inside that checkout.

## 2. Run a first analysis

### 2.1 Run a bounded Stage 01 sweep

> **Workload note.** Always specify `--run-stages` for a smoke check. A bare `mc-bridge` or `mc-bridge-pipeline` command selects a broader workload.

```bash
mc-bridge --run-stages 1 --modes MoSK \
  --config config/default.yaml --disable-isi \
  --num-seeds 2 --sequence-length 100 --max-workers 2 \
  --nm-grid 500,1000 --progress rich --no-log
```

This runs a small MoSK sweep with ISI disabled and writes a CSV under `results/data/`.

Stage 01 also measures a zero-signal noise floor: one noise-only run per molecule budget of the grid and per distance of the mode's LoD distance grid (`lod_distances_um`, ten distances per mode in `config/default.yaml`), each with `--noise-only-seeds` seeds (default 8, at most the number of seeds) of `--noise-only-seq-len` symbols (default 200). With the 60 s symbol period of the reference configuration this sweep takes a large share of the run time. These options of `mc-bridge` shorten it:

- `--distances MoSK=45` limits the distance grid, and so the noise sweep, to one distance. `mc-bridge-pipeline` accepts the same option.
- `--noise-only-seq-len 50` shortens each noise-only run (the minimum is 8 symbols).
- `--skip-noise-sweep` skips the sweep and uses analytic noise instead; the run prints a warning that the noise is not measured.

`mc-bridge-pipeline` has no `--noise-only-seeds`, `--noise-only-seq-len` or `--skip-noise-sweep`; pass them to its core stages with `--run-final-extra-args`, written with an equals sign because the value starts with a dash, for example `--run-final-extra-args="--noise-only-seq-len 50"`.

As a guide, the command above can take roughly half an hour, about half of it in the noise sweep, and the same command with `--distances MoSK=45 --noise-only-seq-len 50` added takes roughly 10 to 20 minutes, of which the noise sweep takes about one. The times depend on the machine and on what else it is running.

### 2.2 Check the output

1. Read the terminal summary for Stage 01 completion.
2. Open `results/data/` and locate the newest `ser_vs_nm_*.csv`.
3. Check `results/cache/` for per-seed state.
4. Repeat the command with `--resume` and read the reuse messages.

This small run checks that the software works; it is not a receiver result. With the reference configuration and these two small molecule budgets the SER is about 0.44, close to chance for binary MoSK. In general, a zero observed SER in a short schedule does not imply a zero true error probability. Increase the statistical schedule only after the small run completes as expected.

## 3. Choose and use an interface

### 3.1 Choose an interface

| Interface | Use it for | Start with |
| --- | --- | --- |
| Dashboard | Interactive setup, launch review, monitoring, result browsing, and source navigation | `mc-bridge-dashboard` |
| Core CLI | Focused Stages 01, 02A, 02B, 03, and 04 | `mc-bridge --help` |
| Pipeline CLI | Multi-stage studies, derived stages, CTRL branches, figures, and tables | `mc-bridge-pipeline --help` |
| Python facade | One processed receiver sequence embedded in Python | `from mc_bridge import run_sequence` |

All interfaces call the same numerical backends. Use the dashboard for interactive setup, the CLI for scripted studies, and the Python facade for a single in-process receiver sequence. For common options, environment variables, and examples, see the [CLI reference](CLI_REFERENCE.md).

### 3.2 Start the dashboard

```bash
mc-bridge-dashboard
```

Keep the launcher terminal open. The default address is local to the machine. Remote mode requires an authenticated proxy and an explicit launcher override. Do not place an unauthenticated Streamlit server on an untrusted network.

### 3.3 Check the workspace

The **Overview** page shows the active checkout, scenario path, stage registry, workspace health, and recent-run state. Before a long run, check the workspace path, YAML path, and selected stage cards.

### 3.4 Build and review a run

![Dark-mode Run setup view focused on modulation and stage selection controls](images/dashboard-run-scope-dark.png "Select modulation branches and analysis stages")

On **Run setup**:

1. Choose a recipe or begin with a small custom schedule.
2. Select the modulation modes and stages.
3. Set CTRL, ISI, seed, sequence, grid, and worker options.

![Dark-mode Run setup launch plan showing the resolved runner, stage, mode, performance, and CTRL scheduling summaries](images/dashboard-run-review-dark.png "Review the resolved launch plan before launch")

4. Resolve validation and workload warnings.
5. Read the generated command.
6. Select **Launch run** only when the preview matches the intended study.

Save the generated command or dashboard launch snapshot with the results.

### 3.5 Monitor a dashboard run

The monitor shows stage and task progress, elapsed time, active workers, recent files, and the log tail. **Stop run** terminates the dashboard-launched process tree without deleting completed outputs.

### 3.6 Browse results

The **Results** page provides:

- **Workspace Manager** for generated artifacts and guarded maintenance
- **CSV Lab** for previews, filters, compatible joins, and quick plots
- **Figures** for raster and vector output inspection
- **Logs** for execution records
- **Debug** for diagnostic records

Filter by stage or artifact type before opening large result families. Archive the corresponding provenance sidecar with exported figures and tables.

### 3.7 Use the System map

![Dark-mode System map showing runner choices and file-ownership guidance](images/dashboard-system-map-dark.png "Choose a runner and identify common edit locations")

Use **System map** to locate the command for a stage, the module behind a quantity, the writer for an artifact, or the files involved in a source-tree extension.

## 4. Understand the receiver architecture

### 4.1 Receiver chain

![MC-BRIDGE receiver architecture with numbered model layers and software-module interfaces](images/mc-bridge-architecture.png "Receiver model layers and their software interfaces")

| Layer | Main implementation | Handoff |
| --- | --- | --- |
| Finite release and transport | `src/mc_channel/transport.py` | Molecule release rate and molar concentration on the configured time grid |
| Receptor binding | `src/mc_receiver/binding.py` | Bound-site counts and binding-current traces |
| OECT transduction | `src/mc_receiver/oect.py` | Signal and component currents in amperes |
| Electrical noise and CTRL covariance | `src/mc_receiver/noise.py` | Correlated current or integrated-charge noise |
| Detection | `src/mc_detection/algorithms.py`, `src/pipeline.py` | Decoded symbols, statistics, thresholds, and error diagnostics |
| Receiver analysis | `analysis/services/`, `analysis/stages/` | CSV, figure, table, cache, progress, and provenance artifacts |

Model replacements must preserve the units, array shapes, state semantics, and finite-value checks at the affected handoff.

### 4.2 Modulation and channel profiles

| Item | Meaning |
| --- | --- |
| MoSK | Molecule identity carries the symbol. The reference receiver uses dopamine and serotonin channels. |
| CSK | Molecule budget or concentration level carries the symbol. Supported policies can combine channels. |
| Hybrid | The receiver makes an identity decision followed by an amplitude decision. |
| `single` | One analyte-sensitive OECT channel with no matched control. |
| `dual` | Dopamine and serotonin channels with CTRL disabled. |
| `tri` | Dopamine, serotonin, and matched CTRL channels. |

Select the channel profile with `--channel-profile {tri,dual,single}` or the dashboard control. Use `SERO` for serotonin and `CTRL` for the matched-control channel.

### 4.3 Matched-control processing

CTRL subtraction can reject common-mode noise when the signal and reference paths are sufficiently correlated and matched. Independent reference noise or mismatch can instead reduce performance. Correlation and reference policies are configured under `noise` and `pipeline`. Covariance generation is implemented in `src/mc_receiver/noise.py`, while subtraction and decision statistics are assembled in `src/pipeline.py`.

## 5. Run common workflows

### 5.1 Sweep SER against molecule budget (Stage 01)

**Purpose:** measure receiver error across released molecules per symbol.

```bash
mc-bridge --run-stages 1 --modes MoSK \
  --nm-grid 500,1000,2000,5000 \
  --num-seeds 12 --sequence-length 500 \
  --disable-isi --resume --progress rich
```

**Output:** `results/data/ser_vs_nm_*.csv`

Check the molecule grid, evaluated symbols, seed plan, detector, calibration, CTRL, and ISI fields before comparing curves. Increase seeds or sequence length when the uncertainty is too wide.

Each row of the SER-versus-budget, SER/SNR-versus-distance, device, ISI trade-off, guard trade-off and Hybrid decision-surface (`hybrid_hds_grid.csv`) tables records `sweep_base_config_hash`, a hash of the configuration of the whole sweep (without the swept value, the seeds, the sequence length, the stage grids, and run-control settings), together with `transport_boundary`, `decision_window_anchor`, `decision_window_start_s`, and `warmup_symbols`. `ser_vs_nm_<mode>.csv` and its CTRL branch files hold one configuration per CTRL state: when Stage 01 writes the table, rows whose `sweep_base_config_hash` differs from that of the current run, and rows that record none (for example rows written by 1.0.x), are moved to `results/data/superseded/` under the same file name, also when a new row replaces one at the same budget, and a warning names that file and the number of rows moved per hash. Extending the molecule-budget grid with the same configuration keeps all earlier rows. Any configuration key outside the excluded groups changes the hash, so some changes that do not affect the SER curve, such as `--lod-max-nm` or settings of other stages, also start a new curve. Other tables are not filtered this way; keep one results folder per configuration.

Each archive file in `results/data/superseded/` keeps every moved row once and adds new columns as needed; a row that leaves both a CTRL branch file and the combined table is stored in the archive of each. Stages and plots do not read the archive, but the dashboard lists its files among the data files, under the same names as the tables. Among the maintenance commands, `--reset-stage 1` leaves it in place and `--nuke-results` removes it. If the archive cannot be written, Stage 01 stops with an error and leaves the table as it was; free the folder `results/data/superseded/` (for example, remove a file of that name) and run the stage again with `--resume`.

The sequence length is not part of `sweep_base_config_hash`, so the rows of one curve can come from runs with different `--sequence-length`. The column `sequence_length` of each row gives the number of symbols per seed, and `symbols_evaluated` the number of seeds that returned a result times that length. The neurotransmitter-pair tables `ser_vs_nm_csk_<pair>.csv` (`--nt-pairs`) are not filtered when Stage 01 writes them; `--merge-ablation-csvs` treats them as CSK tables of this kind and applies the filter and the archive to them.

### 5.2 Estimate LoD against distance (Stage 02A)

**Purpose:** find the lowest molecule budget that meets the Stage 02A receiver criterion at each distance.

```bash
mc-bridge --run-stages 2A --modes MoSK \
  --distances MoSK=25,35,45,60,75 \
  --lod-num-seeds 8 --lod-seq-len 250 \
  --disable-isi --resume --progress rich
```

**Output:** `results/data/lod_vs_distance_*.csv`

The current Stage 02A implementation uses a fixed SER criterion of 0.01. It is not a configurable Stage 02 target. This LoD is a communication-receiver threshold in molecule count, not a laboratory concentration LoD.

#### How the Stage 02A search reduces work

1. MC-BRIDGE materializes the distance before deriving symbol timing and the detector window.
2. Compatible rows and per-seed records are reused only when their LoD fingerprints match the current model, configuration, seeds, and requested sequence length.
3. Prior valid distance points can provide a weighted log-linear warm start. The fit is accepted only with enough data and the expected negative SER-versus-Nm slope.
4. A Gaussian approximation can narrow the initial molecule-count interval. Analytic and warm bounds are search hints, not substitutes for Monte Carlo evidence. The core stages always use this approximation: the runner sets `--analytic-lod-bracket` by default, and no option switches it off.
5. Up to three quick seeds test the interval endpoints. The lower edge is reduced or the upper edge expanded until the bracket contains a failing and a passing point, subject to the configured floor and ceiling.
6. The search uses at most 20 bisection iterations. Early points may use one-fifth or one-half of the requested sequence length. Full-length runs are used near the target or in a narrow bracket.
7. Deterministic best-or-worst remaining outcomes, Wilson bounds, and Hoeffding bounds can stop a seed batch once its classification cannot change. A passing midpoint can trigger a lower down-step probe before bisection continues.
8. Per-seed checkpoints limit recovery loss. An invalid optimized interval falls back to the full configured range, and an exhausted local interval expands toward the global ceiling.
9. A candidate is reusable only after validation. The result records a passing point, a ceiling-exhausted outcome, or a failure reason.

The search implementation is split between `analysis/services/lod.py` for brackets and warm prediction, and `analysis/services/lod_search.py` for Monte Carlo search, recovery, validation, and resume.

The ceiling of the search is `--lod-max-nm` when the option is given; without it the search uses `pipeline.lod_nm_max` of the configuration (or the older top-level key `lod_max_nm`), and 1,000,000 when neither key is present. The floor is `pipeline.lod_nm_min`.

The LoD search uses `--lod-seq-len` symbols per seed (default 250). The full-seed validation at the LoD uses `--lod-validate-seq-len` when it is given, and otherwise the stage's `--sequence-length`; the noise decomposition at the LoD uses the stage's `--sequence-length`. The LoD table has no column for these lengths.

If every seed of a point fails during the search, the bracket recovery, or the final validation of the search, the point is not counted as a failed SER test. The search stops for that distance with an error that names the phase, the distance, and the molecule budget; the distance is recorded with `lod_nm` empty (NaN) and a `skipped_reason` such as `lod_search_failed` or `simulation_failed`, and the other distances continue.

A LoD is a value that the full-seed validation confirmed. If the validation has no seed result at a distance, for example because its record exceeds one of the engine's sample budgets, the row reports no LoD: `lod_nm`, `ser_at_lod`, `best_seen_ser` and the data rate are empty, `lod_found` is false, `skipped_reason` is `lod_full_seed_validation_no_result`, the `error` column gives the engine's message, and a warning is logged. The value the search found is recorded in `lod_nm_search`, for information; later stages and figures read `lod_nm` and so do not use it. With the default configuration and the default 1000 symbols this happens from 75 um upward, where the symbol period exceeds 100 s and a 1000-symbol record exceeds `noise.max_electrical_sequence_samples`; the 250-symbol records of the search stay within it. A shorter `--sequence-length` lets the validation and the noise decomposition run there. A shorter `--lod-validate-seq-len` alone lets only the validation run, because the noise decomposition uses the stage's `--sequence-length`. If only the noise decomposition has no seed result, the validated LoD is kept, the noise fields are empty and `skipped_reason` is `lod_noise_decomposition_no_result`; such a row is computed again at every `--resume` unless `--lod-skip-retry` is given. In every row `lod_nm_search` is the value of the search; it differs from `lod_nm` when the validation moved the LoD upward.

`--resume` computes failed distances, and rows in which the validation or the noise decomposition had no result, again, every time, unless `--lod-skip-retry` is given. A distance that the engine always refuses is therefore attempted again at each resume.

LoD searches fit thresholds on seed IDs that are disjoint from the seeds they evaluate (IDs 0-5 for the search and 0-9 for validation when the evaluation seeds do not use them, otherwise IDs derived to avoid them). The data-rate and noise-decomposition calibrations at the LoD point follow the same rule. One exception remains: the bracket heuristic of step 5 can fit its thresholds on seed IDs that overlap its three quick seeds when the evaluation seeds are 0 to n-1, as in the sensitivity study and the Stage 09 anchor search. The bracket only sets the search interval; every accepted LoD goes through search evaluations and a final validation that are out of sample.

#### Optional held-out qualification

Held-out qualification is disabled unless `analysis.lod_qualification.enabled` is set. The search data nominate a fixed candidate and its nearest lower tested neighbour. Disjoint holdout seeds then test that pair once. The candidate must have an upper uncertainty bound at or below 1%, while the lower neighbour must remain above 1%.

The service reports a LoD only for a bracket: the candidate must pass and its lower tested neighbour must fail; if the lower neighbour also passes, the result is failure_reason `lower_neighbor_also_qualifies` and no LoD, because the grid is then too coarse below the candidate. When the candidate passes, the alternative rule, which reports the lower neighbour as the LoD when the lower neighbour also passes and the candidate otherwise, gives the same LoD whenever the lower neighbour fails. The two rules differ only when the lower neighbour passes: the alternative rule then reports the lower neighbour, because the data show that the LoD is at most that value, while this service reports no LoD and asks for a finer grid.

The values below are an example, not the defaults:

```yaml
analysis:
  lod_qualification:
    enabled: true
    base_seed: 2025
    holdout_seed_count: 8
    sequence_length: 400
    block_length_symbols: 16
    bootstrap_replicates: 1000
    bootstrap_random_seed: 313025
    confidence_level: 0.95
    calibration_seed_count: 4
```

A key that is left out takes its default: `base_seed` is `pipeline.random_seed`, `holdout_seed_count` 8, `sequence_length` the LoD validation sequence length (`--lod-validate-seq-len`) or else `pipeline.sequence_length`, `block_length_symbols` 8, `bootstrap_replicates` 2000, `bootstrap_random_seed` derived from `base_seed`, `confidence_level` 0.95 and `calibration_seed_count` 10.

The holdout is not searched for a replacement candidate after a failure. Keep all qualification settings with the output because they are part of its reuse fingerprint.

### 5.3 Build the Hybrid decision surface (Stage 02B)

**Purpose:** evaluate the Hybrid receiver at the Stage 02A LoD anchor of each distance.

```bash
mc-bridge --run-stages 2A,2B --modes Hybrid \
  --num-seeds 8 --sequence-length 500 \
  --disable-isi --resume --progress rich
```

**Outputs:** `lod_vs_distance_*.csv` and `hybrid_hds_grid.csv`

Stage 02B is the display name for internal Stage 12. It is Hybrid-only and requires a compatible Stage 02A LoD result. Its candidate molecule counts are the default points, the counts tested during Stage 02A, and values from 0.5 to 2 times each LoD anchor, kept only inside the bracket that the Stage 02A search stored for that distance. A finished search stores the anchor at both ends of that bracket, so after a finished Stage 02A in the same results folder the grid holds one molecule count per distance, the LoD anchor itself (a test at 25 um wrote one row). Without a stored search state, or when no candidate lies inside the stored bracket, all candidates between `pipeline.lod_nm_min` and `pipeline.lod_nm_max` are used. Compatible Stage 02 seed results are replayed before new simulations are scheduled. Each distance job that has to simulate starts its own worker pool, sized for the computer whatever `--max-workers` says; if idle Python worker processes remain after the run has ended, end them with the process manager of the system (Task Manager on Windows).

Resume checks include the resolved scenario, seeds, LoD anchor, correlation mode, transport, noise, and model-version tokens. A changed anchor or fingerprint starts new work rather than silently merging grids.

### 5.4 Compare matched-control on and off

**Purpose:** measure the CTRL branch under one receiver schedule.

```bash
mc-bridge-pipeline --run-stages 1,2A --modes Hybrid \
  --ablation both --num-seeds 12 --sequence-length 500 \
  --baseline-isi off --resume
```

Compare paired branches and inspect the correlation metadata, reference-noise contribution, and uncertainty. Treat a change in signal, reference, calibration, detector, or ISI policy as a different experiment.

MoSK has no CTRL branch: `mc-bridge-pipeline` runs it only in the CTRL-off branch and skips it with `--ablation on`, so a MoSK-only run with `--ablation on` runs no simulation and still exits with code 0.

### 5.5 Study symbol timing, ISI, and guard intervals

Stage 04 and Stage 09 answer related but different questions.

**Stage 04:** evaluates simulated guard and ISI candidates. A Stage 02A LoD anchor is recommended for an LoD-referenced comparison, but it is not mandatory. The stage can use `analysis.stage4_fixed_nm` and otherwise falls back to `pipeline.Nm_per_symbol`. Invalid guards and candidates beyond time or sample caps are removed before simulation. A candidate whose record the engine refuses for a sample budget is skipped with a warning (see [Read progress](#71-read-progress)). The stage does not extrapolate beyond simulated candidates. With the reference configuration and the default options the stage computes no guard point and writes no trade-off or frontier data: under the default period policy the symbol period of MoSK and Hybrid is above the limit `analysis.stage4_guard_max_ts` (600 s) at every guard value, and every CSK record exceeds `noise.max_electrical_sequence_samples`. The stage then ends normally with warnings.

Two kinds of record count against the sample budget in Stage 04. The evaluation records have the length set by `--sequence-length`, `analysis.stage4_frontier_sequence_length` and `analysis.stage4_grid_sequence_length`. Each threshold calibration runs its own records, whatever those options say: 110 symbols per calibration seed with ISI on and stateful binding, as in this stage with the default configuration (the top-level configuration key `_cal_symbols_per_seed`, default 100, plus a warm-up of 10 percent of it). With the default budget of 2e7 samples such a record fits only up to a symbol period of about 909 s, and a calibration whose records exceed the budget stops the stage with the calibration error. For CSK, evaluation records of fewer than 300 symbols at a guard factor of 0 (or a larger sample budget) pass the budget check, but the calibrations are long: in a test at symbol periods of 333 s and 500 s the calibration of the ISI anchor probe alone (4 seeds) took 20 minutes, and the run was stopped before it wrote a table. For MoSK and Hybrid under the default period policy a higher period limit (`analysis.stage4_guard_max_ts` or `--guard-max-ts`) is not enough: at their symbol period of about 1667 s at a guard factor of 0 the calibration record needs about 3.7e7 samples, and a Hybrid test with the limit raised stopped with the calibration error. A Hybrid test with `analysis.stage4_symbol_period_policy: diffusion` (guard factors 0 and 0.5 at 45 um, symbol periods of about 32 s and 48 s, 2 seeds, records of 50 symbols) wrote its trade-off, frontier and grid tables in 20 minutes. `--isi-sweep never` does not skip the ISI trade-off sweep of this stage.

For Hybrid, Stage 04 also writes the ISI-distance grid `isi_grid_hybrid.csv`. The grid fits its thresholds on as many calibration seeds as it evaluates, with seed IDs that it does not evaluate (IDs 0 to n-1 when the evaluation seeds do not use them, otherwise derived IDs). Its resume record is stored next to each branch file as `<branch>.resume.json`; with `--resume`, points of an identical earlier run are reused, and points computed under another calibration-seed scheme or with other evaluation seeds are recomputed.

**Stage 09:** sweeps symbol period as multiples of a dynamic base period and reports SER, SNR and the effective rate (`R_eff_bps`, the same value as `irt_bps`: bits per symbol divided by the symbol period, times 1 - SER). Its seed default is six and is independent of top-level `--num-seeds`. Set Stage 09 seeds explicitly with `--stage9-extra-args "--seeds N"`. The sweep fits its thresholds on calibration seed IDs that are disjoint from its evaluation seed IDs. Its calibration records do not follow `--sequence-length`: with ISI on and stateful binding they hold `_cal_symbols_per_seed` symbols (a top-level configuration key, default 100) plus a warm-up of 10 percent of that, and otherwise they hold `_cal_symbols_per_seed` symbols for CSK and 100 symbols per class for MoSK and Hybrid, whatever that key says.

With `--anchor-nm-policy calibrate` and more than one multiplier, the process of the first multiplier of each branch runs the anchor search alone. The others start after it and load the stored anchor (their rows record `anchor_nm_source` `cache`), or run one after the other when no anchor was stored. When the anchor search fails, for example at the ceiling `pipeline.lod_nm_max`, the stage prints "[anchor] Calibration failed; falling back to config Nm.", sweeps at `pipeline.Nm_per_symbol` and records `anchor_nm_source` `config`. A multiplier at which no seed returns a result, or whose threshold calibration fails (for example because the calibration record exceeds the sample budget), gets no row and a warning. A sweep process that writes no row at all ends with an error line that names the cause and with exit code 1. The pipeline runs one process per multiplier. A failed process stops Stage 09. With or without `--resume`, reuse requires the same anchor budget, configuration and seed count. `--force` recomputes all requested points. The panel step always rebuilds its figures.

Example with explicit anchor policy and shared YAML settings:

```bash
mc-bridge-pipeline --config scenarios/hybrid_timing.yaml \
  --run-stages 2A,4,9 --modes Hybrid --enable-isi \
  --num-seeds 8 \
  --stage9-extra-args "--seeds 8 --anchor-nm-policy auto" \
  --resume
```

Place settings shared by Stages 04 and 09, including `pipeline.guard_factor` and `pipeline.isi_memory_cap_symbols`, in the YAML file. For Stage 09, inspect `anchor_nm_source` to see whether the anchor came from an explicit value (`cli`), an exact compatible LoD row (`lod_isi_off`), a calibrated search (`calibrated`, or `cache` when a stored calibrated anchor was loaded), or the scenario (`config`).

**Outputs:** `isi_tradeoff_*.csv`, `guard_tradeoff_*.csv`, `guard_frontier_*.csv`, for Hybrid `isi_grid_hybrid.csv`, and `snr_vs_ts_*.csv` with the Stage 09 figures. Stage 04 writes tables only; draw its figures with `python -m analysis.plots.plot_isi_tradeoff` and `python -m analysis.plots.plot_guard_frontier`.

### 5.6 Run a sensitivity study (Stage 08)

Copy `config/default.yaml` to `scenarios/mosk_sensitivity.yaml` and set `pipeline.modulation: MoSK`. Stage 08 reads modulation from the scenario.

```bash
mc-bridge-pipeline --config scenarios/mosk_sensitivity.yaml \
  --run-stages 8 --resume --progress rich
```

Inspect `results/data/sensitivity_*.csv`. Check the baseline, perturbed parameter, perturbation policy, and Stage 08 figure metadata before ranking effects. The sensitivity study, including frozen calibration, fits its thresholds on calibration seed IDs that are disjoint from its evaluation seed IDs.

Rows computed with `--freeze-calibration` and rows computed with per-point calibration carry different run tags and are not reused for each other; the tables record the setting in `freeze_calibration` (they do not record `calibration_baseline_id`), and the figures show the rows of the current run tag. Rows of earlier run tags stay in the tables beside those of the current run. The study stores its LoD anchor in `results/cache/stage8_anchor_*.json` under the mode, the anchor distance, the target SER and the ISI state, without the configuration: delete these files after changing the configuration, so that the anchor is searched again. For MoSK, which has no control branch, the study still computes every point for both CTRL states, and the two sets of rows are equal.

The study sweeps fixed grids (310 points per CTRL state with the default settings). Without `--freeze-calibration` every point fits its own thresholds, which multiplies the run time: in a test of 480 points at a 15 um anchor with 2 seeds and 50-symbol records, the frozen study took 12 minutes and the study with per-point calibration 96 minutes, on a computer that was also running other work.

## 6. Configure a simulation scenario

### 6.1 Create a scenario file

Keep `config/default.yaml` as a reference and make a descriptive copy.

Windows PowerShell:

```powershell
New-Item -ItemType Directory -Force scenarios
Copy-Item config\default.yaml scenarios\da_short_range.yaml
```

Linux or macOS:

```bash
mkdir -p scenarios
cp config/default.yaml scenarios/da_short_range.yaml
```

Start from the reference YAML and change only the parameters required for the new scenario. Load it in **Run setup** or pass `--config scenarios/da_short_range.yaml`. Run a short Stage 01 schedule before scaling up.

### 6.2 Configuration precedence

The normal precedence is:

1. explicit command-line options
2. dashboard controls
3. an explicit `--config` path
4. the `MC_BRIDGE_CONFIG_PATH` environment variable
5. `config/default.yaml`

The dashboard preview shows the generated command and selected YAML path. Use it to catch an unintended override.

Some command-line options of the stage runners have a default value and replace a configuration key whether or not the option is given. For these settings the core stages (01, 02A, 02B, 03, and 04, started by `mc-bridge` or by `mc-bridge-pipeline`) use the command-line value or its default, and the YAML key has no effect on them:

| Setting in the core stages | Command-line option and default | Configuration key that is not used by these stages |
| --- | --- | --- |
| Symbols per seed | `--sequence-length` (1000; the pipeline presets set their own value) | `pipeline.sequence_length` |
| Modulation | `--mode` or `--modes` (`mc-bridge`: MoSK; `mc-bridge-pipeline`: all three) | `pipeline.modulation` |
| Detector statistic | `--detector-mode` of `mc-bridge` (`zscore`; `mc-bridge-pipeline` has no such option, so its core stages use `zscore`) | `pipeline.detector_mode` |
| Calibration early stop | `--cal-eps-rel` (0.01), `--cal-patience` (2), `--cal-min-seeds` (4), `--cal-min-samples` (50) | top-level `_cal_eps_rel`, `_cal_patience`, `_cal_min_seeds`, `_cal_min_samples_per_class` |
| Window guard points | `--min-decision-points` (4) | top-level `_min_decision_points` |
| Baseline ISI in `mc-bridge-pipeline` | `--baseline-isi` (`off`) or `--enable-isi` | `pipeline.enable_isi` |
| Monte Carlo seeds | `--num-seeds` (20) and `--seed-base` (2026) | `pipeline.random_seed` as the seed of the simulations; the stages set it for every engine call from their seed plan (it remains the default `base_seed` of the held-out qualification) |

`pipeline.sequence_length`, `pipeline.modulation`, `pipeline.detector_mode`, `pipeline.enable_isi`, and `pipeline.random_seed` are read by direct engine calls (`run_sequence`). The entries `_cal_eps_rel`, `_cal_patience`, `_cal_min_seeds`, `_cal_min_samples_per_class`, `_cal_enable_es_mosk`, `_cal_enable_es_hybrid`, and `_min_decision_points` that `config/default.yaml` lists under `pipeline:` are not read by any part of MC-BRIDGE: the analysis layer reads these keys only at the top level of the configuration, and the engine does not read them. In `mc-bridge` without `--enable-isi` or `--disable-isi`, the core stages use `pipeline.enable_isi` of the configuration. Stage 08 (the sensitivity study) and Stage 09 read `pipeline.sequence_length` and `pipeline.detector_mode` from the configuration: the sensitivity study has no `--sequence-length` option and uses `--detector-mode` only when it is given, and Stage 09 uses the configuration values unless `--stage9-extra-args` sets `--sequence-length` or `--detector-mode`. The [CLI reference](CLI_REFERENCE.md#options-that-replace-configuration-keys) lists every option of the two runners whose default replaces a value of the configuration.

### 6.3 Main YAML sections

| Section | Controls |
| --- | --- |
| Top-level values | Extracellular volume fraction, clearance, release, and legacy bandwidth defaults |
| `neurotransmitters` | Dopamine, serotonin, and CTRL diffusion, binding, tortuosity, and coupling |
| `transduction` | Effective molecular-to-device coupling policy (`q_eff_tortuosity_policy`) |
| `transport` | Observer geometry, quadrature, and gate-plane boundary (`boundary: free_space` or `reflecting_plane`) |
| `binding` | Binding mode and receptor-site count |
| `oect` | Transconductance, capacitance, resistance, current, and gate bias |
| `noise` | Sampling, cutoff, covariance, flicker, drift, carriers, and bandwidth |
| `sim` | Time grid, temperature, and deterministic mode |
| `detection` | Modulation, window policy, window anchor and start, and detector settings |
| `pipeline` | Timing, molecule budget, seeds, warm-up symbols, ISI, guard, CSK, Hybrid, and runtime policies |
| `analysis` | Stage anchors, caps, convergence, calibration warm-up, and study-specific settings |
| `dashboard` | Workload warnings and crash guards |

**Gate-plane boundary.** With `transport.boundary: free_space` (the default) molecules diffuse in unbounded space. With `reflecting_plane`, an impermeable plane coincides with the gate plane and is treated with the method of images: the gate-plane concentration is exactly twice the free-space value for the point and square-area observers on every transport path, including the ISI history and the analytic window coefficients. The setting works in direct engine calls and in every packaged stage, and the dashboard's binding-step launch guard applies the same factor.

**Effective coupling.** The default `transduction.q_eff_tortuosity_policy: legacy_divide_lambda`, which `config/default.yaml` sets and which also applies when the key is missing, divides each channel's `q_eff_e` by its tortuosity `lambda`, so the static OECT gain is g_m (q_eff_e / lambda) e / C_tot. A gain written directly as g_m q_eff e / C_tot, with q_eff already including tissue effects, corresponds to `lumped`. With `lambda: 1.6` the two policies differ by a factor of 1.6 in signal current.

**Site counts.** If both `N_apt` and `binding.N_sites` are set they must be equal; the engine uses `binding.N_sites` (or a per-channel `binding.N_sites_da`, `N_sites_sero` or `N_sites_ctrl`) and ignores `N_apt` when `binding.N_sites` is present.

**Release profile.** With `burst_shape: gamma`, the release rate is integrated numerically over the support of the gamma profile. Every positive `gamma_shape_k` is supported, including shapes below 1, where the release starts with an integrable singularity. A concentration is refused with an error only when its estimated integration error exceeds both 1e-8 of the value and 1e-13 of the peak point-source response; whether a value is accepted does not depend on the number of released molecules. A gamma release costs some tens of microseconds per evaluated time sample, and the responses that repeat from symbol to symbol under inter-symbol interference are computed once per process.

### 6.4 Units and identifiers

MC-BRIDGE uses SI units internally. Common suffixes are `_s`, `_Hz`, `_m2_s`, `_F`, `_S`, `_Ohm`, `_A`, and `_V`. Values ending in `_um` are entered in micrometres at the configuration boundary.

Counts must remain integers where required. Do not replace a count with a fractional value to approximate a concentration. Keep the conversion and its physical assumptions explicit.

### 6.5 Decision window and ISI memory

The detector integrates a charge window. Check its policy, fraction or duration, minimum sample count, and alignment with symbol period and the simulation grid. Fractional windows are constrained to 0.1 through 1.0, and both requested and effective values are recorded.

| `detection.decision_window_policy` | Aliases | Window length |
| --- | --- | --- |
| `fixed` | `fixed_window`, `seconds` | `detection.decision_window_s`, at most the symbol period |
| `fraction_of_ts` | `fraction`, `frac`, `tail`, `tail_fraction` | `detection.decision_window_fraction` of the symbol period |
| `full_ts` | `full`, `ts` | The whole symbol period |

The policy is compared without regard to case or surrounding white space. Any other value, including an explicit null, is an error, and leaving the key out means `fraction_of_ts`.

`detection.decision_window_anchor` takes `start`, `tail` (alias `end`) or `offset`, in any letter case; any other value is refused. With `decision_window_policy: fraction_of_ts`, the window is always anchored at the tail of the symbol. A missing anchor means `start` in a direct engine call; the stage runners set a missing anchor to `tail` when they load the configuration.

Under the `fraction_of_ts` and `full_ts` policies the requested window length in samples is truncated in floating point. For some combinations of symbol period, time step, and fraction the window is therefore one sample shorter than the exact product; for example, 0.6 of a 2 s symbol at `sim.dt_s: 0.05` gives 23 samples (1.15 s) instead of 24. Signal and noise use the same window, and results record the window used in `detection_window_s` and `detection_window_samples`. The reference configuration (0.6 of 60 s at 0.01 s) is exact.

The signal charge integrates exactly `detection_window_samples` molecular samples under every policy. Release 1.0.1 could use one sample fewer for the signal than for the electrical noise when the window length times `1/sim.dt_s` fell just below a whole number in floating point; with the reference fraction 0.6 and `sim.dt_s: 0.01`, this concerns 3832 of the 59901 symbol periods from 1 s to 600 s in steps of 0.01 s (for example 7.52 s), but not 60 s. Results at such symbol periods can differ slightly from 1.0.1.

#### Offset readout window

With `decision_window_policy: fixed`, `decision_window_anchor: offset` reads a fixed interval `[start, start + W]` of every symbol, where `start` is `detection.decision_window_start_s` and `W` is `detection.decision_window_s`. The signal charge and the electrical-noise charge are integrated over the same interval. The tail anchor is the case `start = Ts - W`.

```yaml
detection:
  decision_window_policy: fixed
  decision_window_anchor: offset
  decision_window_start_s: 12.0
  decision_window_s: 36.0
pipeline:
  symbol_period_s: 60.0
```

Before launch, an offset window must have `decision_window_start_s` and `decision_window_s` on the `sim.dt_s` grid and on the electrical sample grid, contain at least `detection.min_decision_samples` samples (16 by default), and satisfy start + window <= `pipeline.symbol_period_s`; the anchor is matched without regard to case or surrounding spaces and must be `start`, `tail`, `end` or `offset`. The engine applies the same checks at run time, refuses an offset anchor under any other policy, and refuses `decision_window_start_s` without the offset anchor. Results report `detection_window_anchor`, `detection_window_start_s`, `detection_window_s`, and `detection_window_samples`, and `electrical_noise_window_anchor` is `offset`.

The direct helpers `integrate_current`, `detect_mosk`, `detect_csk_binary`, and `detect_csk_mary` need `detection.decision_window_start_s` (the argument `start_s` for `integrate_current`) with the offset anchor, and it must be a whole number of time steps; otherwise they raise a `ValueError`.

The offset readout window (`detection.decision_window_anchor: offset`) is supported for runs at a fixed symbol period, such as direct `run_sequence` calls; the packaged analysis stages derive the symbol period from distance and guard factor and refuse it at launch.

#### Warm-up symbols

`pipeline.warmup_symbols` (default 0) makes the leading symbols of a sequence a warm-up. They are simulated as usual, including release, binding, noise, ISI history, and decisions, but they are left out of the error count, the SER, and the class statistics. Per-symbol arrays such as `symbols_tx` and `symbols_rx` keep the full `sequence_length`. Results report `warmup_symbols` and `scored_symbols` (`sequence_length` minus the warm-up), and the SER is the error count divided by `scored_symbols`. The value must be a non-negative integer smaller than `pipeline.sequence_length`.

The packaged analysis stages (`run_master`, the core stage runner, the Ts sweep, the sensitivity and capacity studies and dashboard launches) do not support `pipeline.warmup_symbols` in this release and refuse a value greater than 0; use it with direct `src.pipeline.run_sequence` calls, and set the stages' own calibration warm-up with `analysis.calibration_warmup_symbols`.

`examples/engine_options.py` runs a short sequence through `mc_bridge.run_sequence` with the reflecting plane, the offset window above, and two warm-up symbols:

```bash
python examples/engine_options.py
```

Expected output:

```text
MC-BRIDGE 1.1.0
mode=MoSK boundary=reflecting_plane
symbols=10 warmup=2 scored=8 SER=0
window anchor=offset start=12 s end=48 s length=36 s
```

#### Record length and low-frequency noise

The electrical noise of a sequence is one continuous record of `sequence_length` times the symbol period. Its flicker and drift spectra are flat below `noise.low_frequency_cutoff_Hz` (f_low). Records much shorter than 1/f_low carry distorted low-frequency noise, so the window-charge variance departs from the analytic value that normalises the detector statistic. In checks at f_low = 1e-3 Hz, the ratio of the window-charge variance across records to the analytic value was about 39 for a 6 s record, 3.6 for 60 s, between 0.8 and 1.1 for 600 s to 3000 s, and 1.004 for 6000 s. Keep the record duration at least 1/f_low, and several times longer when the variance must match the analytic value closely. The reference configuration (1000 symbols of 60 s) and its 100-symbol calibration records meet this.

ISI can use a positive explicit memory or an automatically resolved tail length with a cap. Distance, timing, transport, or memory changes can invalidate calibration and seed caches.

## 7. Manage runs, results, and provenance

### 7.1 Read progress

For CLI runs, watch the stage label, completed task count, worker messages, warnings, and final summary. For dashboard runs, use the persistent monitor and log tail.

A quiet terminal does not necessarily mean the run has stalled. Check CPU use, worker state, log timestamps, and new per-seed records before stopping a long task.

If no seed of a sweep point returns a result, for example because the record of that point exceeds one of the engine's sample budgets, the point is skipped. A warning names the sweep, the point, the number of seeds and the last engine error (`<sweep>: point <parameter>=<value> skipped, no row written: ...`), the error of each seed is printed above it, and a line at the end of the sweep lists all skipped points; the rows of the other points are written. Points at which only some seeds fail are averaged over the seeds that returned.

A sweep that writes no row at all stops its stage with an error; the stage prints no success line and the command exits with a non-zero code. The exception is a sweep whose every point the engine refuses for a sample budget: it gives a warning and the stage continues without that table. Stage 09 does not make this exception: a sweep process of Stage 09 that writes no row ends with an error whatever the cause. For LoD searches, see [Estimate LoD against distance](#52-estimate-lod-against-distance-stage-02a).

The electrical sample budget `noise.max_electrical_sequence_samples` (2e7 in `config/default.yaml`) limits the record of one seed to symbol period x `noise.sample_rate_Hz` x symbols. With the default configuration and the default 1000 symbols, the distances from 75 um upward have symbol periods above 100 s, so the Stage 02 SER/SNR-versus-distance sweep skips them. Use a shorter `--sequence-length` or a larger budget to compute such points.

Command-line values are checked with the same launch validation as the configuration file before any simulation starts. For example, `--sequence-length 0`, or a sequence length whose sample count exceeds the sampling budget of the configuration, is refused.

### 7.2 Stop and resume

Use **Stop run** for a dashboard-launched process. For a foreground command, interrupt once and allow cleanup to finish. Avoid terminating individual workers unless the parent process cannot respond.

Review the resolved current launch before comparing it with saved state.

![Dark-mode resume review showing the resolved current-launch fields and values](images/dashboard-resume-current-dark.png "Check the current run fingerprint")

Then inspect each detected artifact snapshot. A highlighted row marks a field that differs from the current launch.

![Dark-mode detected-artifact snapshot showing a highlighted CTRL-ablation mismatch and prior run values](images/dashboard-resume-detected-dark.png "Compare detected state with the current launch")

To resume:

1. Use the original YAML and command.
2. Add `--resume` without changing scientific settings.
3. Read the compatibility and reuse messages.
4. Check that completed seeds were reused and only missing work was scheduled.
5. If the fingerprint changed, restore the original inputs or begin a new run.

`mc-bridge-pipeline` records the finished steps of a run in `results/cache/run_master_state.json`. The same command with `--resume` added skips them; a run without `--resume` runs every selected step again; and a changed option that belongs to the run fingerprint, such as the text of a `--stageN-extra-args` option, makes a `--resume` run print "Configuration changed - invalidating resume state" and run every step. The `--resume` switch itself is not part of the fingerprint.

Running the same command again with `--resume` reuses finished sweep values and seed results. The sweep resume fingerprint covers the configuration, the seeds, and the threshold values with the calibrated decision window; it does not cover the time at which the thresholds were calibrated, other threshold metadata, or calibration diagnostics, so a new calibration with the same result does not start the sweep again. Resume states written by 1.0.x are recomputed once, because the fingerprint has a new schema.

With frozen calibration (`--freeze-calibration`), `calibration_baseline_id` identifies the threshold values, the calibrated decision window, and the noise of the snapshot. Refitting with the same values (for example with `--recalibrate`) keeps the id.

Stage 02 computes failed LoD distances, and LoD rows in which the validation or the noise decomposition had no result, again at every `--resume`; add `--lod-skip-retry` to accept them as they are.

Do not rename cache files to force reuse.

### 7.3 Results workspace

```text
results/
├── cache/
├── data/
├── dashboard/
│   ├── configs/
│   ├── progress/
│   └── state/
├── debug/
├── figures/
├── logs/
│   ├── dashboard/
│   └── transcripts/
├── quarantine/
└── tables/
```

Directories appear when needed.

| Location | Contents |
| --- | --- |
| `results/data/` | CSV and structured numerical outputs |
| `results/data/superseded/` | Rows of another configuration moved out of the SER-versus-budget tables; not read by stages or plots |
| `results/figures/` | Generated plots |
| `results/tables/` | Tabular exports |
| `results/cache/` | Resume-compatible intermediate and per-seed state |
| `results/logs/` | Runner, dashboard, and transcript logs |
| `results/dashboard/` | Launch snapshots, progress streams, and local dashboard state |
| `results/debug/` | Requested diagnostic records |
| `results/quarantine/` | Artifacts moved aside for inspection |

### 7.4 Run fingerprints and reuse

A run fingerprint is derived from the inputs that affect a result. The exact fields vary by stage, but the following groups normally matter:

| Group | Examples |
| --- | --- |
| Model | Transport, binding, OECT, detector, noise, and RNG schema versions |
| Scenario | Processed physical values, gate-plane boundary, mode, channel profile, CTRL, and correlation policy |
| Timing | Distance, symbol period, decision window (policy, fraction, anchor, start, and length), engine warm-up, ISI state, and memory |
| Statistical schedule | Seed IDs, calibration seed IDs, sequence length, calibration, target or qualification policy |
| Stage | Stage ID, grid, anchor, branch, and stage-specific options |

`--resume` reuses work only when the relevant fingerprint and per-seed evidence match. A cache hit means the stored work is compatible with that software contract. It does not independently validate the scientific assumptions.

Detector thresholds are cached in memory and as JSON files in `results/data/`. Cached detector thresholds are reused only for the same configuration, the same calibration seed IDs, and the same numerical model versions. The configuration part covers the configuration keys that the engine and the calibration read, resolved the way the engine resolves them, except keys that cannot change the fitted thresholds, such as the seed and length of evaluation runs, the decision thresholds of evaluation runs, progress and diagnostic switches, and limits that only refuse a run. Among others it covers the resolved site counts, binding mode, Damkohler factors, molecular-noise and deterministic flags, engine warm-up, calibration window, release profile (including `gamma_scale_theta` for gamma release), CSK receiver settings (`csk_dual_channel`, the combiner in use, `csk_tail_fraction`), detector statistic, ISI equalizer, exact symbol period, distance and molecules per symbol, transport physics, neurotransmitter and OECT parameters, and the calibration early-stop settings (`--cal-eps-rel`, `--cal-patience`, `--cal-min-seeds`, `--cal-min-samples` and the top-level keys `_cal_eps_rel`, `_cal_patience`, `_cal_min_seeds`, `_cal_max_seeds`, `_cal_min_samples_per_class`, `_cal_enable_es_mosk`, and `_cal_enable_es_hybrid`); changing one of them refits the thresholds. Threshold files written by earlier versions are refitted automatically. The identity names the numerical model versions, not the engine code: after updating MC-BRIDGE, clear the threshold cache or use a new results folder. Threshold files are named `thresholds_<modulation>_Nm<Nm>_d<distance>um_Ts<Ts>_<transport model>_<hash>.json` and store their complete identity, which is checked when they are loaded. Older threshold files stay on disk unused until they are removed; `--clear-threshold-cache` removes the threshold files in `results/data/` and any left in `results/cache/` (see [Preview a scoped reset](#111-preview-a-scoped-reset)). If a threshold file cannot be written, a warning names the file and the error and the run continues with the thresholds kept in memory.

Sweeps fit their detector thresholds on seed IDs 0 to 9 when no evaluation seed uses one of them, and otherwise on derived IDs that they do not evaluate. The initial CSK and Hybrid calibration of Stage 01 and the neurotransmitter-pair sweeps (`--nt-pairs`) follow the same rule, and the Stage 04 ISI anchor probe uses IDs 0 to 3 in the same way. The Hybrid ISI-distance grid of Stage 04 uses as many calibration seeds as it evaluates, chosen in the same way.

Threshold calibration stops with an error naming the class that received no finite samples; it never returns a threshold of 0.0 for missing data. Calibration errors that a stage handles and continues after are logged as warnings that name the step, the operating point and the error; the Stage 04 ISI anchor probe stops on such an error.

### 7.5 Provenance to archive

Keep these items with a result:

1. MC-BRIDGE version and Git commit
2. operating system and Python, NumPy, SciPy, and pandas versions
3. CPU and memory information for runtime comparisons
4. input YAML and command-line overrides
5. full command or dashboard launch snapshot
6. seed plan and sequence length
7. detector, calibration, CTRL, correlation, timing, and ISI policies
8. CSV metadata sidecars and other provenance records
9. processing performed outside MC-BRIDGE

### 7.6 Interpret the main metrics

**Symbol error rate:** the fraction of evaluated symbols decoded incorrectly. Read it with the evaluated symbol count, seed plan, uncertainty, calibration, detector, CTRL, correlation, and ISI settings.

**Limit of detection:** the minimum simulated molecule budget that meets the Stage 02A criterion under its recorded search and validation policy. Compare LoD values only when units, calibration, qualification, and physical scenarios match.

**Uncertainty under ISI:** Wilson intervals provide an independent-binomial diagnostic. ISI and stateful binding can create serial dependence. Dependence-aware analyses use the stratified moving-block bootstrap and must record its block policy.

**Mutual information:** confusion-matrix MI and the Stage 10 memoryless scalar soft-MI proxy measure information retention. Neither is a finite-memory channel-capacity estimate.

**Effective rate:** a policy-defined combination of bits per symbol, symbol period, and error. It is not a coding-aware achievable-rate calculation.

### 7.7 Reproducibility boundary

MC-BRIDGE assigns deterministic streams to symbols, release counts, binding events, and electrical noise. Reuse and repeatability are defined within one software, model-schema, processed-configuration, and seed identity. Bitwise equality is not promised after numerical-library, platform, or model-version changes.

## 8. Develop and extend MC-BRIDGE

MC-BRIDGE supports source-tree extensions. Version 1.1.0 does not define an external plug-in ABI or package entry-point interface.

### 8.1 Runtime call path

```text
public command or dashboard
  -> YAML loading and CLI preprocessing
  -> stage selection and orchestration
  -> registered stage module
  -> core backend or pipeline child process
  -> src.pipeline.run_sequence for each seed
  -> analysis service aggregation
  -> atomic artifact and metadata write
```

The core command enters `analysis/run_core_stages.py`. Multi-stage work enters `analysis/run_pipeline.py` and `analysis/run_master.py`. Stage metadata and lazy loading live in `analysis/stages/catalog.py` and `analysis/stages/registry.py`.

The pipeline runner, the core stage runner, the stage modules, and the dashboard always run the checkout they are started from. Every Python process they start gets `PYTHONPATH` beginning with the root of that checkout (built by `analysis.common.child_process.child_env`), and each analysis entry script run by path puts its own checkout first on the import path. Another copy of MC-BRIDGE installed in the same interpreter, for example an editable install of an older checkout, is therefore not used by the stages of a run, and results are written to the results folder of the checkout that started the run. If you set `PYTHONPATH` yourself, the runners keep your entries after the checkout root. A module started with `python -m` is found through the current folder, so start such commands from the root of the checkout you want to run.

### 8.2 Component map and contracts

| Component | Entry point | Contract | Focused tests |
| --- | --- | --- | --- |
| Transport | `src/mc_channel/transport.py` | Molecule count, distance, time grid, diffusion, clearance, observer geometry to molar concentration | `tests/test_transport_*.py` |
| Binding | `src/mc_receiver/binding.py` | Concentration, analyte, config, RNG, and optional occupancy to bounded occupancy and current traces | `tests/test_binding_transition_probabilities.py` |
| OECT | `src/mc_receiver/oect.py` | Bound-site trajectories and device config to current-component arrays in amperes | `analysis/tests/test_oect_noise_validation.py`, `tests/test_oect_current_noise.py` |
| Noise | `src/mc_receiver/noise.py` | PSD, grid, covariance, and window policy to correlated current or charge noise | `tests/test_continuous_noise.py`, `tests/test_engine_options.py` |
| Detection | `src/mc_detection/algorithms.py` | Current or charge statistics and calibration to decoded symbols and diagnostics | `tests/test_detection_thresholds.py` |
| Receiver engine | `src/pipeline.py` | One processed scenario to a result mapping for one sequence | `tests/test_receiver_deterministic_mode.py`, `tests/test_pipeline_numerical_safety.py` |
| Analysis stages | `analysis/stages/`, `analysis/services/` | Per-seed results and stage context to owned artifacts and progress | `analysis/tests/test_stage_*.py`, service tests |

In the direct helpers `oect_current` and `oect_current_batch`, the thermal noise is white up to `noise.detection_bandwidth_Hz` (at most half the sample rate) and zero above it.

### 8.3 Replace a receiver component

1. Write down the current input units, output units, shapes, and state behaviour.
2. Add a named configuration selector. Keep the existing model available unless the release intentionally changes the baseline.
3. Validate physical domains, finite values, occupancy bounds, covariance, and time-grid alignment at the boundary.
4. Add the model selector and every statistic-changing option to calibration, result, and cache fingerprints.
5. Bump the relevant transport, noise, RNG, threshold, or artifact schema token when old cached evidence is no longer valid.
6. Test both the new model and rejection of stale caches.
7. Add an analytical, limiting-case, or independent-reference check.

### 8.4 Extend the configuration

Configuration has two processing paths:

- `analysis/common/config_runtime.py` loads YAML and calls a supplied preprocessor.
- `src/config_utils.py::preprocess_config` performs the lightweight normalization used by the Python quick start.
- The CLIs call the internal full preprocessor in `analysis/core_analysis_backend.py`, which applies defaults and aliases, normalizes grids, validates schema and physics, reapplies CLI overrides, and then computes identities.

The `analysis` and `src` helpers are internal interfaces. A mapping accepted by the lightweight path is not automatically equivalent to a CLI-processed scenario.

When adding a field:

1. Choose the owning YAML section and unit-bearing name.
2. Add parsing, type checks, bounds, and defaults in the full preprocessing path.
3. Decide whether the lightweight Python path also needs the field.
4. Add dashboard controls only if interactive editing is useful.
5. Include the field in every cache or calibration key whose statistics it can change.
6. Record the effective value in outputs.
7. Test valid, invalid, default, CLI-override, dashboard, and stale-cache cases.

Example selector:

```yaml
transport:
  observer_model: square_area_average
  observer_quadrature_order: 24
```

Do not silently reinterpret an existing key. Add a new selector or a versioned migration when its physical meaning changes.

### 8.5 Artifacts, provenance, and cache identity

`analysis/services/stage_results.py` defines canonical basenames, stage ownership, deduplication keys, metadata, and branch-to-canonical merges. Use its atomic CSV helpers instead of calling `DataFrame.to_csv` directly. CSV metadata sidecars are part of the logical artifact.

For a new or changed artifact:

1. Register its basename and owning stage IDs.
2. Define a stable row schema for success, skipped, and failed outcomes.
3. Choose deduplication keys that separate scientific branches.
4. Write through the atomic helper and keep sidecar metadata in sync.
5. Add numerical-model and RNG version fields where relevant.
6. Register maintenance paths and dashboard result metadata.
7. Test atomic replacement, merge behaviour, stale-model filtering, resume, and cancellation.

Threshold and seed caches require more than a model name. Any setting that changes class statistics, decision ordering, transport, noise, timing, or RNG behaviour must enter the applicable key or version token.

### 8.6 Add a source-tree stage

Pipeline stages use an immutable catalog entry and a `StageExecutor` binding. A minimal module has this shape:

```python
from analysis.stages.base import pipeline_stage


def execute(context, backend) -> None:
    step_key = "study_example"
    if not context.has_step(step_key):
        return
    context.ensure_not_cancelled(step_key)
    if not context.step_done(step_key):
        # Run the stage and validate its expected artifacts here.
        context.mark_done(step_key)
    context.complete_step(step_key)


STAGE = pipeline_stage(13, execute)
```

This skeleton does not become executable through catalog registration alone. Complete the source-tree integration:

1. Add a new, never-reused ID to `STAGE_ENTRYPOINTS` in `analysis/stages/catalog.py`.
2. Add the stage module and `STAGE = pipeline_stage(...)` binding.
3. Add the stage gate, step key, plan entry, and executor dispatch in `analysis/run_master.py`.
4. Map the step to its stage ID and label in `analysis/stages/pipeline_runtime.py`.
5. Add operator, controls, outputs, and path tokens to `analysis/dashboard/stage_details.py`.
6. Register artifact ownership, deduplication, and maintenance paths.
7. Add parser, dashboard, routing, artifact, resume, cancellation, and scientific tests.

A core-backed stage also requires `CORE_STAGE_IDS`, core selector aliases, core dispatch, progress events, output ownership, and core-plus-pipeline routing tests. Use an existing core stage as the integration template.

### 8.7 Test an extension

Start with the smallest tests that cross the changed contract.

| Change | Minimum evidence |
| --- | --- |
| Transport, binding, OECT, or noise | Unit/shape checks, a limiting case, numerical safety, and stochastic reproducibility |
| Detector or calibration | Threshold ordering, class decision cases, cache-key change, and end-to-end receiver check |
| Configuration | Valid and invalid values, defaults, CLI override, dashboard serialization, and cache identity |
| Analysis service or stage | Routing, progress, cancellation, resume, output schema, sidecar, and scientific reference |
| Dashboard | App smoke, parser registry, launch guard, and affected page tests |
| Release content | Builder and release-tree tests |

Examples:

```bash
python -m pytest -q tests/test_transport_square_area_observer.py
python -m pytest -q analysis/tests/test_lod_services.py analysis/tests/test_lod_search.py
python -m pytest -q analysis/tests/test_stage_catalog.py
python -m pytest -q analysis/tests/test_stage_results_services.py
python -m pytest -q analysis/tests/test_dashboard_app_smoke.py
```

Before publishing a release, run the complete test suite with `python -m pytest -q`.

### 8.8 Embed one receiver sequence in Python

The stable public facade exports only `mc_bridge.__version__` and `mc_bridge.run_sequence`.

```python
from mc_bridge import run_sequence

result = run_sequence(processed_config)
print(result["modulation"], result["SER"])
```

`processed_config` must already contain the validated receiver mapping expected by `src.pipeline.run_sequence`. The facade does not load YAML, select stages, create resume caches, or write analysis CSV files. `examples/quickstart.py` shows the supported small example, and `examples/engine_options.py` adds the reflecting plane, the offset window, and warm-up symbols (see [Decision window and ISI memory](#65-decision-window-and-isi-memory)). Their configuration-loading helpers under `analysis` and `src` remain internal. Run by path from a checkout, the examples import that checkout; a copy of an example outside a checkout uses the installed package.

The stable result keys are the documented high-level fields such as `modulation` and `SER`. Results also always contain `warmup_symbols`, `scored_symbols`, `detection_window_anchor`, `detection_window_start_s` (NaN unless the offset anchor is used), and `transport_boundary`. Additional diagnostic keys depend on modulation and detector policy and can evolve with the numerical implementation.

## 9. Plan efficient runs

### 9.1 Main workload drivers

- sequence length and seed count
- molecule, distance, and parameter grid sizes
- time-step resolution and symbol duration
- ISI history length
- stochastic binding and noise models
- calibration schedule
- selected stages, modes, CTRL branches, and nested concurrency

### 9.2 Scale one dimension at a time

1. Run one mode, one stage, two seeds, and a short sequence.
2. Inspect numerical output and peak memory.
3. Increase sequence length.
4. Increase seed count.
5. Increase grid size.
6. Increase workers while measuring throughput and memory.
7. Add modes or branches after per-job cost is understood.

Omit `--max-workers` to use the runtime heuristic or set a measured limit:

```bash
mc-bridge --run-stages 1 --modes MoSK --max-workers 4 --resume
```

Maximum logical-core count is not always fastest. Startup, memory bandwidth, numerical-library thread pools, long-tail tasks, and nested scheduling can reduce throughput.

On Windows with an Intel hybrid processor, simulation workers pin themselves to the performance cores, unless the run was started on a restricted set of CPUs (for example by a job scheduler or a launcher wrapper); a restriction the workers inherit is kept. Set the environment variable `MC_BRIDGE_KEEP_CPU_AFFINITY=1` (any value other than empty, `0`, `false`, `no`, or `off`) to leave the CPU affinity of the workers unchanged in every case.

### 9.3 Report runtime

Record processor, memory, operating system, Python and numerical-library versions, sequence length, seeds, stage, workers, cache state, and scenario for every runtime comparison.

Long CLI workflows support `--inhibit-sleep`. Add `--keep-display-on` only when the display must remain awake. Managed power policies can override either request.

## 10. Use the stage and command reference

### 10.1 Analysis stages

The display codes 02A and 02B map to persistent internal IDs 2 and 12. Use `2A` and `2B` without a leading zero on the command line.

| Display / selector | Analysis | Runner | Primary outputs | Status |
| --- | --- | --- | --- | --- |
| 01 / `1` | SER versus molecule budget | Core or pipeline | `ser_vs_nm_*.csv` | Stable |
| 02A / `2A` or `2` | LoD versus distance | Core or pipeline | `lod_vs_distance_*.csv` | Stable |
| 02B / `2B` or `12` | Hybrid decision surface | Core or pipeline | `hybrid_hds_grid.csv` | Hybrid-only, Stage 02A anchor |
| 03 / `3` | OECT device figure of merit | Core or pipeline | `device_fom_*.csv` | Stable |
| 04 / `4` | Guard and ISI frontier | Core or pipeline | `isi_tradeoff_*.csv`, `guard_tradeoff_*.csv`, `guard_frontier_*.csv`, `isi_grid_hybrid.csv` (Hybrid) | Experimental |
| 08 / `8` | Sensitivity | Pipeline | `sensitivity_*.csv`, sensitivity figures | Scenario modulation |
| 09 / `9` | Symbol-period sweep | Pipeline | `snr_vs_ts_*.csv`, timing figures | Stage-specific seeds and anchor |
| 10 / `10` | Information-retention proxy | Pipeline | `capacity_bounds*.csv` | Diagnostic, not capacity |
| 11 / `11` | Hybrid multidimensional summaries | Pipeline | `fig_hybrid_multidim_benchmarks.png` (HDS, QNSI, and IRT panels) | Experimental |

Stage 10 needs an operating point at or below its target SER (default 0.01; another value is passed with `--stage10-extra-args "--target-ser 0.05"`): a Stage 01 row with `ser` at or below the target, or a Stage 02A row with `lod_found` true and `ser_at_lod` at or below the target. A mode or CTRL state without one gets a `[skip]` line that says which input table was not found or held no qualifying row. When no selected mode and CTRL state has one, a run without `--resume` writes no table and no figure, removes an earlier `capacity_bounds_<modes>.csv` of the same mode selection with a `[removed]` line, and ends with exit code 0. With `--resume`, rows of the selected modes and CTRL states that an earlier run stored are written again, and the figures are drawn from them.

Stage 11 draws one figure. A panel whose input table is absent says so. The decision-surface panel draws a surface when `hybrid_hds_grid.csv` holds at least one distance with two molecule counts and at least one molecule count with two distances. With a smaller grid, or without the table, it shows the component curves of `ser_vs_nm_hybrid.csv`. After a finished Stage 02A in the same results folder, Stage 02B writes one molecule count per distance, so the panel then shows the component curves.

List the active registry without running an analysis:

```bash
mc-bridge-pipeline --list-stages --maintenance-only
```

### 10.2 Public commands

| Command | Function |
| --- | --- |
| `mc-bridge` | Focused core receiver analyses |
| `mc-bridge-pipeline` | Multi-stage orchestration, derived studies, figures, tables, and branch comparisons |
| `mc-bridge-dashboard` | Local graphical setup, monitoring, results, and source mapping |

## 11. Maintain the workspace

### 11.1 Preview a scoped reset

List what the results folder holds. `overview` prints the cache summary per mode; the other categories are `thresholds`, `ser`, `lod`, `device`, `guard`, `sensitivity`, `ts`, `capacity`, `stages`, and the folder trees `cache`, `data`, `figures` and `logs`:

```bash
mc-bridge-pipeline --maintenance-only --maintenance-dry-run \
  --list-maintenance overview thresholds ser lod
```

Preview a Stage 01 reset:

```bash
mc-bridge-pipeline --maintenance-only --maintenance-dry-run \
  --reset-stage 1
```

Read the target list. To apply the Stage 01 reset, repeat the command without `--maintenance-dry-run`.

With `--maintenance-dry-run`, no maintenance option changes anything, and no confirmation is asked. The removal options (`--reset-stage`, `--nuke-results`, `--clear-threshold-cache`, `--clear-lod-state`, `--clear-seed-cache`, `--clear-distance`, and `--clear-nm`) print `[dry-run] would remove <path>` for every file or folder they would remove; a stage without files prints `nothing to remove`. `--clear-distance` and `--clear-nm` also print `[dry-run] would remove <n> row(s) from <table>` for each table instead of rewriting it, the pipeline-only `--clear-run-state` prints the resume steps it would clear instead of editing `run_master_state.json`, and the maintenance log is not written. The summary line of a dry run counts every listed path, including the files inside a folder that the real run removes as a whole, so its number can be larger than the number of removals that the real run reports. Without `--maintenance-dry-run`, `--reset-stage` and `--nuke-results` ask for confirmation unless `--yes` is given.

A dry run without `--maintenance-only` previews the maintenance actions and then runs the requested analysis as usual. Combine `--maintenance-dry-run` with `--maintenance-only` for a preview only.

`--reset-stage N` removes the tables of stage N with their metadata sidecars, its resume records, staging files, anchor files, seed results, and figures; for Stage 04 this includes the Hybrid ISI-distance grid with its branch files, resume records, and backups. Threshold files (`--clear-threshold-cache`), logs, the pipeline resume state, and `results/data/superseded/` are kept. Two cache folders are shared between stages: `--reset-stage 1` also removes the seed results of Stage 02B (internal Stage 12), and `--reset-stage 2` also removes the LoD searches of Stages 08 and 09. The dashboard's stage reset removes the same files.

Other scoped options include `--clear-threshold-cache`, `--clear-lod-state`, `--clear-seed-cache`, `--clear-distance`, `--clear-nm`, and pipeline-only `--clear-run-state`. `--clear-threshold-cache` removes the threshold files in `results/data/`, where they are written, and any left in `results/cache/`; with mode names it removes only the files whose names contain them, for example `--clear-threshold-cache mosk`. The threshold listing (`--list-maintenance thresholds`) and the dashboard's threshold-cache preview show the same files.

### 11.2 Reset cache or all generated results

```bash
python setup_project.py --reset cache
```

```bash
python setup_project.py --reset all
```

The first command deletes `results/cache/`; threshold files in `results/data/` stay (remove them with `--clear-threshold-cache`, or with `mc-bridge-pipeline --reset cache`, which also clears them). The second command deletes `results/`, including its quarantine directory and `results/data/superseded/`, and recreates the required folders. Back up irreplaceable output first.

### 11.3 Quarantine and locks

Use the dashboard to move questionable artifacts to `results/quarantine/`. Quarantine keeps files inside `results/`, so copy anything important elsewhere before resetting the workspace.

Do not remove a live lock or run two workflows that write the same canonical artifact family. Check the recorded process, run fingerprint, log timestamp, and worker state before treating a lock as stale.

## 12. Troubleshoot problems

### 12.1 Command not found

Activate the intended environment and reinstall the editable package:

```bash
python -m pip install -e ".[ui]"
python -m analysis.run_core_stages --version
mc-bridge --version
```

### 12.2 Common installation and launch failures

| Problem | Check | Action |
| --- | --- | --- |
| PowerShell blocks `Activate.ps1` | Local execution policy | Use `.\.venv\Scripts\python.exe` directly or activate from Command Prompt |
| Unsupported Python | `python --version` | Recreate `.venv` with Python 3.11 to 3.13 |
| Dependency conflict | `python -m pip check` | Recreate the environment and install from the release dependency files |
| Dashboard does not start | Active environment, Streamlit install, port | Run `python -m pip show streamlit altair`, then use port 8502 |
| YAML validation fails | Named field, units, type, bounds | Start from `config/default.yaml` and reapply one change at a time |
| No output appears | Working directory, final stage status, newest log | Run the two-seed Stage 01 check and verify write access to `results/` |
| Memory or runtime is excessive | Stages, seeds, sequence, grids, ISI, workers | Reduce one workload dimension at a time |

Alternative dashboard port:

```bash
python -m analysis.dashboard.launcher --server.port=8502
```

### 12.3 Run appears stalled or a lock remains

1. Check CPU activity and active workers.
2. Read the newest log timestamp and dashboard progress stream.
3. Identify the parent process recorded by the lock.
4. Stop the parent cleanly if it is still active and must be cancelled.
5. Preview maintenance targets before removing stale state.
6. Resume the original command after confirming that no writer owns the artifact family.

### 12.4 Resume does not reuse work

Compare the saved launch snapshot and current run fingerprint. Common differences are model versions, scenario values, correlation, detector, calibration, CTRL, timing, ISI, seed IDs, sequence length, stage anchor, and grid. Restore the original inputs or accept a new run identity.

Sweep resume states, threshold files, and the pipeline resume state written before 1.1.0 are not reused; the first 1.1.0 run recomputes them once. A command that leaves out an option with a default (see [Configuration precedence](#62-configuration-precedence)) runs with that default, not with the value of an earlier command, so repeat every option of the original command.

For gamma release, partial runs written before 1.1.0 are recomputed, because the transport identity now includes `gamma_scale_theta`. Stage 02 computes failed LoD distances again unless `--lod-skip-retry` is given; see [Stop and resume](#72-stop-and-resume).

### 12.5 Results look physically implausible

Use an ordered diagnostic path:

1. Validate units, count types, aliases, and effective configuration values.
2. Run a deterministic or reduced-noise limiting case.
3. Isolate transport, binding, OECT, noise, and detector layers in that order.
4. Compare the isolated layer with an analytical solution, conservation bound, or independent implementation.
5. Restore stochastic layers one at a time.
6. Increase Monte Carlo evidence only after the deterministic path is understood.

Avoid tuning several physical layers at once to make an output look plausible.

## Appendix A. Glossary

| Term | Meaning |
| --- | --- |
| 5-HT | Serotonin, represented by `SERO` |
| Cache identity | Inputs and version tokens used to decide whether cached evidence is reusable |
| CI | Confidence interval |
| CTRL | Matched control channel used for reference processing |
| CSK | Concentration-shift keying |
| DA | Dopamine |
| FoM | Figure of merit under a stated device or receiver definition |
| HDS | Hybrid decision-surface grid, displayed as Stage 02B |
| ISI | Inter-symbol interference |
| Launch snapshot | Saved command, scenario, and environment record for a run |
| LoD | Limit of detection under the fixed Stage 02A 1% SER criterion and recorded validation policy |
| MI | Mutual information |
| MoSK | Molecule-shift keying |
| Nm | Molecules released per symbol or operating point |
| OECT | Organic electrochemical transistor |
| Offset window | Fixed readout interval `[start, start + W]` of each symbol, set with `detection.decision_window_anchor: offset` |
| Processed configuration | A configuration mapping after the preprocessing path used by its caller. The lightweight Python and full CLI paths are not equivalent. |
| Reflecting plane | Impermeable plane at the gate plane, set with `transport.boundary: reflecting_plane` |
| Run fingerprint | Identifier derived from inputs and version tokens that distinguish reusable work |
| SER | Symbol error rate |
| SNR | Signal-to-noise ratio under the recorded definition |
| Stage | A registered receiver-analysis workflow with a persistent ID and defined artifacts |
| Superseded archive | `results/data/superseded/`, which keeps the rows of another configuration that Stage 01 moves out of the SER-versus-budget tables |
| `sweep_base_config_hash` | Hash of the configuration of a whole sweep, recorded in every row of the SER-versus-budget, SER/SNR-versus-distance, device, ISI trade-off, guard trade-off and Hybrid decision-surface tables; the SER-versus-budget tables keep one value per CTRL state |
| Ts | Symbol period in seconds |
| Warm-up symbols | Leading symbols that are simulated but not scored, set with `pipeline.warmup_symbols` |

MC-BRIDGE is distributed under the [MIT License](../LICENSE).
