# MC-BRIDGE command-line reference

This guide covers the stable v1 command surface. Run a command with `--help` for the complete parser-generated option list.

## Commands

| Command | Entry point | Intended use |
| --- | --- | --- |
| `mc-bridge` | `analysis.run_core_stages:main` | Core receiver-analysis stages and focused sweeps. |
| `mc-bridge-pipeline` | `analysis.run_pipeline:main` | Multi-stage orchestration, derived analyses, figures, and tables. |
| `mc-bridge-dashboard` | `analysis.dashboard.launcher:main` | Local Streamlit control panel. |

Each command supports `--version` and reports `MC-BRIDGE 1.1.0` for this release.

## Core runner

```bash
mc-bridge [OPTIONS]
```

Common options:

| Option | Meaning |
| --- | --- |
| `--config PATH` | YAML configuration; defaults to `config/default.yaml`. |
| `--run-stages IDS` | Comma/semicolon-separated registry IDs or aliases; `all` selects every supported core stage. |
| `--mode MODE` | One mode: `MoSK`, `CSK`, `Hybrid`, or `ALL`. |
| `--modes MODE...` | One or more modes; `all` selects MoSK, CSK, and Hybrid. |
| `--num-seeds N` | Monte Carlo seeds per scheduled point. |
| `--seed-base N` | Base for deterministic seed generation. |
| `--sequence-length N` | Symbols simulated per seed. |
| `--nm-grid CSV` | Override the molecule-budget grid. |
| `--distances SPEC` | Override mode-specific LoD distances, for example `MoSK=25,35,45`. |
| `--with-ctrl` / `--no-ctrl` | Enable or disable matched-control processing. |
| `--ablation {both,on,off}` | Run CSK and Hybrid with the control channel on, off, or once each (`both`: first off, then on; with `--parallel-modes` above 1 and more than one mode the runs can overlap). When given, it takes the place of `--with-ctrl` / `--no-ctrl`. MoSK always runs without the control channel. |
| `--enable-isi` / `--disable-isi` | Enable or disable baseline ISI. |
| `--correlation-mode MODE` | Fixed/scenario or measured/calibration correlation policy. |
| `--detector-mode MODE` | `raw`, `zscore`, or `whitened` decision statistic. |
| `--max-workers N` | Explicit process-worker limit; omit for the runtime heuristic. |
| `--progress BACKEND` | `tqdm`, `rich`, `gui`, or `none` where supported. |
| `--resume` | Reuse compatible completed work and append missing rows. |
| `--recalibrate` | Rebuild calibration thresholds instead of using compatible cache entries. |
| `--lod-max-nm N` | Upper molecule budget of the LoD search for this run; without it, `pipeline.lod_nm_max` of the configuration (or the older top-level key `lod_max_nm`), else 1,000,000. |
| `--lod-seq-len N` | Symbols per seed of the LoD search (default 250). |
| `--lod-validate-seq-len N` | Symbols per seed of the full-seed LoD validation; without it, `--sequence-length`. |
| `--lod-skip-retry` | On `--resume`, accept failed LoD distances and LoD rows without a validation result instead of computing them again. |
| `--noise-only-seeds N`, `--noise-only-seq-len N`, `--skip-noise-sweep` | Size of the Stage 01 zero-signal noise sweep, or skip it and use analytic noise. |
| `--freeze-calibration` | Reuse the baseline thresholds and noise during parameter sweeps; `calibration_baseline_id` identifies the threshold values, the calibrated window and the noise of that baseline. |
| `--no-log` | Disable file logging for a small interactive run. |

Command-line values are checked with the same launch validation as the configuration file before any simulation starts; for example, `--sequence-length 0` is refused. If no seed of a sweep point returns a result, the point is skipped with a warning that names the sweep, the point and the last engine error, and the other points are written. A sweep that writes no row at all stops the run with an error and a non-zero exit code, unless the engine refused every point for a sample budget, which gives a warning (a Stage 09 sweep process ends with an error in that case as well).

`--analytic-lod-bracket` is set by default and cannot be switched off.

### Core stage identifiers

| ID | Family |
| --- | --- |
| `1` / `01` | SER versus molecule budget. |
| `2` / `2A` / `02A` | LoD and distance behavior. |
| `12` / `2B` / `02B` | Hybrid decision-surface grid. |
| `3` / `03` | OECT device figure of merit. |
| `4` / `04` | Guard/ISI frontier (experimental registry stage). |

Examples:

```bash
# Small MoSK sweep
mc-bridge --run-stages 1 --modes MoSK --num-seeds 2 \
  --sequence-length 100 --nm-grid 500,1000 --progress rich --no-log

# CSK and Hybrid at selected stages with resume
mc-bridge --run-stages 1,2A --modes CSK Hybrid \
  --num-seeds 8 --sequence-length 500 --resume --progress rich

# Explicit ISI-enabled Hybrid study
mc-bridge --run-stages 1,4 --modes Hybrid --enable-isi \
  --isi-memory-cap 30 --guard-factor 0.15 --resume
```

## Full pipeline

```bash
mc-bridge-pipeline [OPTIONS]
```

The pipeline accepts most core-runner options and adds orchestration controls.

| Option | Meaning |
| --- | --- |
| `--preset {ieee,verify,production}` | Apply a named workload profile. Review the resolved command/settings before long runs. |
| `--ablation {both,on,off}` | Run CTRL-on, CTRL-off, or both branches. MoSK has no CTRL branch and runs only in the CTRL-off branch, so `--ablation on` skips it. |
| `--ablation-parallel` | Run the two CTRL branches concurrently. |
| `--parallel-modes N` | Execute modulation modes concurrently. |
| `--run-stages IDS` | Select registry stages from the full release catalog. |
| `--studies LIST` | Select supported optional study families. |
| `--channel-suite` | Add single-/dual-channel physical baselines. |
| `--list-stages` | Print stage labels and descriptions without running. |
| `--maintenance-only` | Apply only explicitly requested maintenance actions. |
| `--maintenance-dry-run` | Show what the maintenance options would do without changing any file. No file, folder or table row is removed, the pipeline resume state is not edited, the maintenance log is not written, and no confirmation is asked. Without `--maintenance-only` the requested analysis runs afterwards (see the user manual, [Preview a scoped reset](USER_MANUAL.md#111-preview-a-scoped-reset)). |
| `--run-final-extra-args=ARGS` | Extra options appended to every core-stage command, which `mc-bridge-pipeline` does not accept itself. Write the option with an equals sign, because a value that starts with a dash is otherwise read as a new option: `--run-final-extra-args="--skip-noise-sweep"` or `--run-final-extra-args="--noise-only-seq-len 50"`. |

Examples:

```bash
# Fast orchestration check
mc-bridge-pipeline --preset verify --run-stages 1 --modes MoSK --progress rich

# Resume a multi-mode analysis
mc-bridge-pipeline --modes all --run-stages 1,2A,3,8,9 \
  --resume --parallel-modes 3 --progress rich

# List what a results folder holds, without deleting anything
# (categories: overview, thresholds, ser, lod, device, guard, sensitivity, ts, capacity, stages, cache, data, figures, logs)
mc-bridge-pipeline --maintenance-only --maintenance-dry-run --list-maintenance overview thresholds ser lod
```

Pipeline options such as `--nuke-results`, `--reset all`, and `--reset-stage`, the setup command `python setup_project.py --reset all`, and dashboard maintenance controls can delete generated outputs. Preview targets first and retain external backups of irreplaceable data.

## Engine options in the configuration

`transport.boundary`, `detection.decision_window_anchor: offset` with `detection.decision_window_start_s`, and `pipeline.warmup_symbols` are configuration keys, not command-line options. Set them in the YAML file passed with `--config`.

- `transport.boundary: reflecting_plane` works with every command and stage.
- The offset window and `pipeline.warmup_symbols` greater than 0 are for direct engine runs at a fixed symbol period (`mc_bridge.run_sequence`). `mc-bridge`, `mc-bridge-pipeline`, and dashboard launches refuse them with a message, because the packaged stages derive the symbol period per point and have their own calibration warm-up (`analysis.calibration_warmup_symbols`).

See the user manual section [Decision window and ISI memory](USER_MANUAL.md#65-decision-window-and-isi-memory) for the constraints.

## Options that replace configuration keys

The options below have a default value. The core stages (01, 02A, 02B, 03, and 04, started by `mc-bridge` or by `mc-bridge-pipeline`) use the option or its default whether or not it is given, so the listed configuration key has no effect on them. Direct engine calls (`mc_bridge.run_sequence`) read the `pipeline.*` keys of this table, and so do Stage 08 and Stage 09 for the sequence length and the detector statistic (see the note below the table); the `_cal_*` and `_min_decision_points` entries that `config/default.yaml` lists under `pipeline:` are read by no part of MC-BRIDGE.

| Option (`mc-bridge` default; `mc-bridge-pipeline` default) | Replaces |
| --- | --- |
| `--sequence-length` (1000; 1000, or the value of `--preset`) | `pipeline.sequence_length` (the LoD search uses `--lod-seq-len`, default 250 in `mc-bridge`) |
| `--mode` / `--modes` (MoSK; all three modes) | `pipeline.modulation` |
| `--detector-mode` (`zscore`; no such option, the core stages use `zscore`) | `pipeline.detector_mode` |
| `--cal-eps-rel` (0.01; 0.01) | top-level `_cal_eps_rel` |
| `--cal-patience` (2; 2) | top-level `_cal_patience` |
| `--cal-min-seeds` (4; 4) | top-level `_cal_min_seeds` |
| `--cal-min-samples` (50; 50) | top-level `_cal_min_samples_per_class` |
| `--min-decision-points` (4; 4) | top-level `_min_decision_points` |
| `--max-lod-validation-seeds` (12; passed on only when given or set by `--preset`, so the core stages use 12 otherwise) | top-level `max_lod_validation_seeds` |
| `--baseline-isi` (no such option; `off`) | `pipeline.enable_isi`; `mc-bridge` uses the configuration value unless `--enable-isi` or `--disable-isi` is given |
| `--ablation` (not set; `both`) | `pipeline.use_control_channel`. Without `--ablation`, `mc-bridge` uses the configuration value unless `--with-ctrl` or `--no-ctrl` is given. With `--ablation on` or `--ablation off` it runs CSK and Hybrid with the control channel on or off, and with `--ablation both` it runs each of them twice, first without and then with the control channel. MoSK always runs without the control channel. |
| `--num-seeds` (20; 20) and `--seed-base` (2026; 2026) | `pipeline.random_seed` as the seed of the simulations: every engine call of a stage gets its seed from the stage's seed plan. The key is still the default `base_seed` of the held-out LoD qualification. |

Other options with a default write settings that have no key in `config/default.yaml`: `--target-ci`, `--min-ci-seeds`, `--lod-screen-delta`, `--watchdog-secs`, `--nonlod-watchdog-secs`, `--seed-timeout-retries`, `--seed-timeout-restarts`, `--ctrl-rho-min-abs`, `--ctrl-snr-min-gain-db`, and `--correlation-mode`. In `mc-bridge-pipeline`, `--target-ci` defaults to 0.0 and `--min-ci-seeds` to 6, and both are always passed to the core stages. `--lod-max-nm` and `--guard-max-ts` take effect only when given.

Stage 08 (the sensitivity study) and Stage 09 read `pipeline.sequence_length` and `pipeline.detector_mode` from the configuration. The sensitivity study has no `--sequence-length` option and uses `--detector-mode` only when it is given; Stage 09 uses the configuration values unless `--stage9-extra-args` sets `--sequence-length` or `--detector-mode`.

## Dashboard launcher

```bash
mc-bridge-dashboard [STREAMLIT_OPTIONS]
```

The launcher uses a project-local environment when available and binds to `localhost` by default. A specific local port can be supplied as:

```bash
mc-bridge-dashboard --server.port=8501
```

Direct non-loopback binding is refused unless remote dashboard access and trusted proxy authentication are both asserted. See `SECURITY.md`; the recommended deployment remains local loopback access.

## Public environment variables

Public v1 environment variables use the `MC_BRIDGE_` prefix. The runtime maps these names to tested legacy internal keys.

| Variable | Purpose |
| --- | --- |
| `MC_BRIDGE_CONFIG_PATH` | Default configuration path when `--config` is omitted. |
| `MC_BRIDGE_LOD_DEBUG` | Enable verbose LoD debug records when set to a truthy value. |
| `MC_BRIDGE_DASHBOARD_STATE_DIR` | Override the local dashboard state directory. |
| `MC_BRIDGE_DASHBOARD_REMOTE` | Explicitly allow a non-loopback dashboard address when combined with trusted proxy authentication. |
| `MC_BRIDGE_TRUSTED_PROXY_AUTH` | Assert that an upstream proxy or lab gateway enforces authentication. |
| `MC_BRIDGE_ENABLE_STREAMLIT_AUTH` | Enable Streamlit authentication integration when intentionally configured. |
| `MC_BRIDGE_KEEP_CPU_AFFINITY` | Keep the CPU affinity of simulation workers in every case when set to a value other than empty, `0`, `false`, `no`, or `off`. Without it, workers on Windows with an Intel hybrid processor pin themselves to the performance cores unless they inherit a restricted CPU set. |

Do not place secrets in tracked YAML files or command lines. Use institution-approved secret management for any authenticated deployment.

## Metric interpretation

- **SER** is the simulated symbol error rate under the recorded scenario and Monte Carlo schedule.
- **LoD** is a target-qualified simulator quantity under the recorded error, distance, calibration, and uncertainty policy.
- Wilson intervals are approximate diagnostics when ISI introduces serial dependence.
- Empirical confusion-matrix MI and the Stage-10 memoryless scalar soft-MI proxy are information-retention diagnostics, not finite-memory channel capacity.
- Absolute runtime is machine-specific; record hardware, operating system, Python, and dependency versions.
