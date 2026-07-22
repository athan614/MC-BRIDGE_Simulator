# MC-BRIDGE command-line reference

This guide covers the stable v1.0 command surface. Run a command with `--help` for the complete parser-generated option list.

## Commands

| Command | Entry point | Intended use |
| --- | --- | --- |
| `mc-bridge` | `analysis.run_core_stages:main` | Core receiver-analysis stages and focused sweeps. |
| `mc-bridge-pipeline` | `analysis.run_pipeline:main` | Multi-stage orchestration, derived analyses, figures, and tables. |
| `mc-bridge-dashboard` | `analysis.dashboard.launcher:main` | Local Streamlit control panel. |

Each command supports `--version` and reports `MC-BRIDGE 1.0.1` for this release.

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
| `--enable-isi` / `--disable-isi` | Enable or disable baseline ISI. |
| `--correlation-mode MODE` | Fixed/scenario or measured/calibration correlation policy. |
| `--detector-mode MODE` | `raw`, `zscore`, or `whitened` decision statistic. |
| `--max-workers N` | Explicit process-worker limit; omit for the runtime heuristic. |
| `--progress BACKEND` | `tqdm`, `rich`, `gui`, or `none` where supported. |
| `--resume` | Reuse compatible completed work and append missing rows. |
| `--recalibrate` | Rebuild calibration thresholds instead of using compatible cache entries. |
| `--no-log` | Disable file logging for a small interactive run. |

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
| `--ablation {both,on,off}` | Run CTRL-on, CTRL-off, or both branches. |
| `--ablation-parallel` | Run the two CTRL branches concurrently. |
| `--parallel-modes N` | Execute modulation modes concurrently. |
| `--run-stages IDS` | Select registry stages from the full release catalog. |
| `--studies LIST` | Select supported optional study families. |
| `--channel-suite` | Add single-/dual-channel physical baselines. |
| `--list-stages` | Print stage labels and descriptions without running. |
| `--maintenance-only` | Apply only explicitly requested maintenance actions. |
| `--maintenance-dry-run` | Preview maintenance targets without modifying results. |

Examples:

```bash
# Fast orchestration check
mc-bridge-pipeline --preset verify --run-stages 1 --modes MoSK --progress rich

# Resume a multi-mode analysis
mc-bridge-pipeline --modes all --run-stages 1,2A,3,8,9 \
  --resume --parallel-modes 3 --progress rich

# Inspect maintenance targets without deleting anything
mc-bridge-pipeline --maintenance-only --maintenance-dry-run --list-maintenance overview
```

Options such as `--nuke-results`, `--reset all`, or dashboard maintenance controls can delete generated outputs. Preview targets first and retain external backups of irreplaceable data.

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

v1.0 documentation uses the `MC_BRIDGE_` prefix. The runtime maps these names to tested legacy internal keys.

| Variable | Purpose |
| --- | --- |
| `MC_BRIDGE_CONFIG_PATH` | Default configuration path when `--config` is omitted. |
| `MC_BRIDGE_LOD_DEBUG` | Enable verbose LoD debug records when set to a truthy value. |
| `MC_BRIDGE_DASHBOARD_STATE_DIR` | Override the local dashboard state directory. |
| `MC_BRIDGE_DASHBOARD_REMOTE` | Explicitly allow a non-loopback dashboard address when combined with trusted proxy authentication. |
| `MC_BRIDGE_TRUSTED_PROXY_AUTH` | Assert that an upstream proxy or lab gateway enforces authentication. |
| `MC_BRIDGE_ENABLE_STREAMLIT_AUTH` | Enable Streamlit authentication integration when intentionally configured. |

Do not place secrets in tracked YAML files or command lines. Use institution-approved secret management for any authenticated deployment.

## Metric interpretation

- **SER** is the simulated symbol error rate under the recorded scenario and Monte Carlo schedule.
- **LoD** is a target-qualified simulator quantity under the recorded error, distance, calibration, and uncertainty policy.
- Wilson intervals are approximate diagnostics when ISI introduces serial dependence.
- Empirical confusion-matrix MI and the Stage-10 memoryless scalar soft-MI proxy are information-retention diagnostics, not finite-memory channel capacity.
- Absolute runtime is machine-specific; record hardware, operating system, Python, and dependency versions.
