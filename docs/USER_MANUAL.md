# MC-BRIDGE User Manual

**Version:** 1.0.0  
**Updated:** July 2026  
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

The documented setup installs the checkout in editable mode. Python source changes then take effect without reinstalling the package.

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
MC-BRIDGE 1.0.0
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

This runs a small MoSK sweep with ISI disabled and writes a CSV under `results/data/`. It may take several minutes depending on the machine.

### 2.2 Check the output

1. Read the terminal summary for Stage 01 completion.
2. Open `results/data/` and locate the newest `ser_vs_nm_*.csv`.
3. Check `results/cache/` for per-seed state.
4. Repeat the command with `--resume` and read the reuse messages.

A zero observed SER in this short schedule does not imply a zero true error probability. Increase the statistical schedule only after the small run completes as expected.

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
4. A Gaussian approximation can narrow the initial molecule-count interval. Analytic and warm bounds are search hints, not substitutes for Monte Carlo evidence.
5. Up to three quick seeds test the interval endpoints. The lower edge is reduced or the upper edge expanded until the bracket contains a failing and a passing point, subject to the configured floor and ceiling.
6. The search uses at most 20 bisection iterations. Early points may use one-fifth or one-half of the requested sequence length. Full-length runs are used near the target or in a narrow bracket.
7. Deterministic best-or-worst remaining outcomes, Wilson bounds, and Hoeffding bounds can stop a seed batch once its classification cannot change. A passing midpoint can trigger a lower down-step probe before bisection continues.
8. Per-seed checkpoints limit recovery loss. An invalid optimized interval falls back to the full configured range, and an exhausted local interval expands toward the global ceiling.
9. A candidate is reusable only after validation. The result records a passing point, a ceiling-exhausted outcome, or a failure reason.

The search implementation is split between `analysis/services/lod.py` for brackets and warm prediction, and `analysis/services/lod_search.py` for Monte Carlo search, recovery, validation, and resume.

#### Optional held-out qualification

Held-out qualification is disabled unless `analysis.lod_qualification.enabled` is set. The search data nominate a fixed candidate and its nearest lower tested neighbour. Disjoint holdout seeds then test that pair once. The candidate must have an upper uncertainty bound at or below 1%, while the lower neighbour must remain above 1%.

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

The holdout is not searched for a replacement candidate after a failure. Keep all qualification settings with the output because they are part of its reuse fingerprint.

### 5.3 Build the Hybrid decision surface (Stage 02B)

**Purpose:** evaluate the Hybrid receiver across distance and molecule budget.

```bash
mc-bridge --run-stages 2A,2B --modes Hybrid \
  --num-seeds 8 --sequence-length 500 \
  --disable-isi --resume --progress rich
```

**Outputs:** `lod_vs_distance_*.csv` and `hybrid_hds_grid.csv`

Stage 02B is the display name for internal Stage 12. It is Hybrid-only and requires a compatible Stage 02A LoD result. Its molecule grid combines default points, molecule counts tested during Stage 02A, and scaled values around each LoD anchor. Values are clamped to the configured search range. Compatible Stage 02 seed results are replayed before new simulations are scheduled.

Resume checks include the resolved scenario, seeds, LoD anchor, correlation mode, transport, noise, and model-version tokens. A changed anchor or fingerprint starts new work rather than silently merging grids.

### 5.4 Compare matched-control on and off

**Purpose:** measure the CTRL branch under one receiver schedule.

```bash
mc-bridge-pipeline --run-stages 1,2A --modes Hybrid \
  --ablation both --num-seeds 12 --sequence-length 500 \
  --baseline-isi off --resume
```

Compare paired branches and inspect the correlation metadata, reference-noise contribution, and uncertainty. Treat a change in signal, reference, calibration, detector, or ISI policy as a different experiment.

### 5.5 Study symbol timing, ISI, and guard intervals

Stage 04 and Stage 09 answer related but different questions.

**Stage 04:** evaluates simulated guard and ISI candidates. A Stage 02A LoD anchor is recommended for an LoD-referenced comparison, but it is not mandatory. The stage can use `analysis.stage4_fixed_nm` and otherwise falls back to `pipeline.Nm_per_symbol`. Invalid guards and candidates beyond time or sample caps are removed before simulation. The stage does not extrapolate beyond simulated candidates.

**Stage 09:** sweeps symbol period as multiples of a dynamic base period and reports raw and effective rates. Its seed default is six and is independent of top-level `--num-seeds`. Set Stage 09 seeds explicitly with `--stage9-extra-args "--seeds N"`.

Example with explicit anchor policy and shared YAML settings:

```bash
mc-bridge-pipeline --config scenarios/hybrid_timing.yaml \
  --run-stages 2A,4,9 --modes Hybrid --enable-isi \
  --num-seeds 8 \
  --stage9-extra-args "--seeds 8 --anchor-nm-policy auto" \
  --resume
```

Place settings shared by Stages 04 and 09, including `pipeline.guard_factor` and `pipeline.isi_memory_cap_symbols`, in the YAML file. For Stage 09, inspect `anchor_nm_source` to see whether the anchor came from an explicit value, an exact compatible LoD row, a calibrated search, or the scenario.

**Outputs:** `guard_frontier_*.csv`, `guard_tradeoff_*.csv`, and `snr_vs_ts_*.csv`

### 5.6 Run a sensitivity study (Stage 08)

Copy `config/default.yaml` to `scenarios/mosk_sensitivity.yaml` and set `pipeline.modulation: MoSK`. Stage 08 reads modulation from the scenario.

```bash
mc-bridge-pipeline --config scenarios/mosk_sensitivity.yaml \
  --run-stages 8 --resume --progress rich
```

Inspect `results/data/sensitivity_*.csv`. Check the baseline, perturbed parameter, perturbation policy, and Stage 08 figure metadata before ranking effects.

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

### 6.3 Main YAML sections

| Section | Controls |
| --- | --- |
| Top-level values | Extracellular volume fraction, clearance, release, and legacy bandwidth defaults |
| `neurotransmitters` | Dopamine, serotonin, and CTRL diffusion, binding, tortuosity, and coupling |
| `transduction` | Effective molecular-to-device coupling policy |
| `transport` | Observer geometry and quadrature |
| `binding` | Binding mode and receptor-site count |
| `oect` | Transconductance, capacitance, resistance, current, and gate bias |
| `noise` | Sampling, cutoff, covariance, flicker, drift, carriers, and bandwidth |
| `sim` | Time grid, temperature, and deterministic mode |
| `detection` | Modulation, window policy, and detector settings |
| `pipeline` | Timing, molecule budget, seeds, ISI, guard, CSK, Hybrid, and runtime policies |
| `analysis` | Stage anchors, caps, convergence, and study-specific settings |
| `dashboard` | Workload warnings and crash guards |

### 6.4 Units and identifiers

MC-BRIDGE uses SI units internally. Common suffixes are `_s`, `_Hz`, `_m2_s`, `_F`, `_S`, `_Ohm`, `_A`, and `_V`. Values ending in `_um` are entered in micrometres at the configuration boundary.

Counts must remain integers where required. Do not replace a count with a fractional value to approximate a concentration. Keep the conversion and its physical assumptions explicit.

### 6.5 Decision window and ISI memory

The detector integrates a charge window. Check its policy, fraction or duration, minimum sample count, and alignment with symbol period and the simulation grid. Fractional windows are constrained to 0.1 through 1.0, and both requested and effective values are recorded.

ISI can use a positive explicit memory or an automatically resolved tail length with a cap. Distance, timing, transport, or memory changes can invalidate calibration and seed caches.

## 7. Manage runs, results, and provenance

### 7.1 Read progress

For CLI runs, watch the stage label, completed task count, worker messages, warnings, and final summary. For dashboard runs, use the persistent monitor and log tail.

A quiet terminal does not necessarily mean the run has stalled. Check CPU use, worker state, log timestamps, and new per-seed records before stopping a long task.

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
| Scenario | Processed physical values, mode, channel profile, CTRL, and correlation policy |
| Timing | Distance, symbol period, decision window, ISI state, and memory |
| Statistical schedule | Seed IDs, sequence length, calibration, target or qualification policy |
| Stage | Stage ID, grid, anchor, branch, and stage-specific options |

`--resume` reuses work only when the relevant fingerprint and per-seed evidence match. A cache hit means the stored work is compatible with that software contract. It does not independently validate the scientific assumptions.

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

MC-BRIDGE supports source-tree extensions. Version 1.0.0 does not define an external plug-in ABI or package entry-point interface.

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

### 8.2 Component map and contracts

| Component | Entry point | Contract | Focused tests |
| --- | --- | --- | --- |
| Transport | `src/mc_channel/transport.py` | Molecule count, distance, time grid, diffusion, clearance, observer geometry to molar concentration | `tests/test_transport_*.py` |
| Binding | `src/mc_receiver/binding.py` | Concentration, analyte, config, RNG, and optional occupancy to bounded occupancy and current traces | `tests/test_binding_transition_probabilities.py` |
| OECT | `src/mc_receiver/oect.py` | Bound-site trajectories and device config to current-component arrays in amperes | `analysis/tests/test_oect_noise_validation.py` |
| Noise | `src/mc_receiver/noise.py` | PSD, grid, covariance, and window policy to correlated current or charge noise | `tests/test_continuous_noise.py`, `tests/test_revision_noise_evidence.py` |
| Detection | `src/mc_detection/algorithms.py` | Current or charge statistics and calibration to decoded symbols and diagnostics | `tests/test_detection_thresholds.py` |
| Receiver engine | `src/pipeline.py` | One processed scenario to a result mapping for one sequence | `tests/test_receiver_deterministic_mode.py`, `tests/test_pipeline_numerical_safety.py` |
| Analysis stages | `analysis/stages/`, `analysis/services/` | Per-seed results and stage context to owned artifacts and progress | `analysis/tests/test_stage_*.py`, service tests |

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
  observer_model: square_area
  observer_quadrature_order: 12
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
python -m pytest -q analysis/tests/test_stage_catalog.py analysis/tests/test_stage_results_services.py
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

`processed_config` must already contain the validated receiver mapping expected by `src.pipeline.run_sequence`. The facade does not load YAML, select stages, create resume caches, or write analysis CSV files. `examples/quickstart.py` shows the supported small example, but its configuration-loading helpers under `analysis` and `src` remain internal.

The stable result keys are the documented high-level fields such as `modulation` and `SER`. Additional diagnostic keys depend on modulation and detector policy and can evolve with the numerical implementation.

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
| 04 / `4` | Guard and ISI frontier | Core or pipeline | `guard_frontier_*.csv`, `guard_tradeoff_*.csv` | Experimental |
| 08 / `8` | Sensitivity | Pipeline | `sensitivity_*.csv`, sensitivity figures | Scenario modulation |
| 09 / `9` | Symbol-period sweep | Pipeline | `snr_vs_ts_*.csv`, timing figures | Stage-specific seeds and anchor |
| 10 / `10` | Information-retention proxy | Pipeline | `capacity_bounds*.csv` | Diagnostic, not capacity |
| 11 / `11` | Hybrid multidimensional summaries | Pipeline | HDS, QNSI, and IRT figures | Experimental |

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

Preview all maintenance targets:

```bash
mc-bridge-pipeline --maintenance-only --maintenance-dry-run \
  --list-maintenance overview
```

Preview a Stage 01 reset:

```bash
mc-bridge-pipeline --maintenance-only --maintenance-dry-run \
  --reset-stage 1
```

Read the target list. To apply the Stage 01 reset, repeat the command without `--maintenance-dry-run`.

Other scoped options include `--clear-threshold-cache`, `--clear-lod-state`, `--clear-seed-cache`, `--clear-distance`, `--clear-nm`, and pipeline-only `--clear-run-state`.

### 11.2 Reset cache or all generated results

```bash
python setup_project.py --reset cache
```

```bash
python setup_project.py --reset all
```

The second command deletes `results/`, including its quarantine directory, and recreates the required folders. Back up irreplaceable output first.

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
| Processed configuration | A configuration mapping after the preprocessing path used by its caller. The lightweight Python and full CLI paths are not equivalent. |
| Run fingerprint | Identifier derived from inputs and version tokens that distinguish reusable work |
| SER | Symbol error rate |
| SNR | Signal-to-noise ratio under the recorded definition |
| Stage | A registered receiver-analysis workflow with a persistent ID and defined artifacts |
| Ts | Symbol period in seconds |

MC-BRIDGE is distributed under the [MIT License](../LICENSE).
