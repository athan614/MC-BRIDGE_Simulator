# MC-BRIDGE

**A Modular Receiver-Chain Simulation Framework for OECT-Based Molecular Communication**

[![Version](https://img.shields.io/badge/version-1.0.0-1f6feb)](CHANGELOG.md)
[![Python](https://img.shields.io/badge/python-3.11--3.13-3776ab)](pyproject.toml)
[![License](https://img.shields.io/badge/license-MIT-2ea44f)](LICENSE)
[![CI](https://github.com/athan614/MC-BRIDGE_Simulator/actions/workflows/ci.yml/badge.svg)](https://github.com/athan614/MC-BRIDGE_Simulator/actions/workflows/ci.yml)

MC-BRIDGE (**M**olecular **C**ommunication **B**ioelectronic **R**eceiver-chain **I**ntegrated **D**esign and **G**uided **E**valuation) is a scientific Python framework for designing and evaluating organic electrochemical transistor (OECT)-based molecular-communication receivers. It maps transmitted molecule budgets through finite release, restricted diffusion and inter-symbol interference (ISI), stochastic binding, OECT transduction, correlated device noise, matched-control processing, calibrated charge-domain detection, and receiver-level analysis.

The prepared v1.0 release supports molecule-shift keying (MoSK), concentration-shift keying (CSK), and Hybrid detection across single-, dual-, and tri-channel receiver profiles. The baseline configuration uses dopamine (DA), serotonin (5-HT; `SERO` in configuration identifiers), and a matched control (`CTRL`).

> **Scientific scope.** MC-BRIDGE is a receiver-design simulator. Its numerical checks establish implementation consistency over specified test ranges; they are not experimental validation of a physical OECT device. SER, LoD, mutual-information diagnostics, and runtime values are scenario- and configuration-specific.

![MC-BRIDGE receiver-chain architecture](docs/images/mc-bridge-architecture.png)

## Why MC-BRIDGE

MC-BRIDGE connects physical and communication-level quantities that are often studied separately:

- Finite rectangular or gamma-like release profiles and configurable molecule budgets.
- Restricted molecular communication via diffusion (MCvD), clearance, finite-release convolution, point or square-area observer models, and finite ISI memory.
- Mean-field Langmuir and stochastic birth-death receptor occupancy.
- Quasi-static OECT current transduction with configurable signed effective coupling.
- Continuous sequence-level thermal, flicker, drift, and cross-channel correlated device noise with an independent electrical sampling grid.
- Matched-control subtraction and correlation-aware reference processing.
- Tail-window charge statistics with calibrated MoSK, CSK, and Hybrid decisions.
- Receiver analyses for symbol error rate (SER), limit of detection (LoD), device co-design, guard/ISI behavior, sensitivity, timing, Hybrid decision surfaces, and information-retention diagnostics.
- Seeded, resume-aware execution with structured progress, provenance, and testable stage ownership.

The modules are replaceable through explicit input/output contracts. A new transport, binding, transduction, noise, or detector model can be introduced without rebuilding the entire workflow, provided it preserves the contract and adds an appropriate verification check.

## Requirements

- Python 3.11, 3.12, or 3.13.
- Windows, Linux, or macOS.
- A cloned source checkout. The prepared v1.0 source release is installed in editable mode so repository-local configuration, analysis modules, and the generated `results/` workspace remain together.
- Optional: a multi-core workstation for long Monte Carlo sweeps.

## Installation

### Windows one-click setup

Clone or download the repository, then run:

```bat
Setup_MC-BRIDGE.bat
```

The script creates `.venv`, installs the core and dashboard dependencies, validates the environment, creates the local results workspace, and opens the control panel. Use `Setup_MC-BRIDGE.bat --no-launch` to install without launching.

### PowerShell, Linux, or macOS

```bash
python -m venv .venv
```

Activate the environment:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# Linux or macOS
source .venv/bin/activate
```

Install MC-BRIDGE:

```bash
python -m pip install --upgrade pip wheel setuptools
python -m pip install -e ".[ui]"
python setup_project.py
```

For development and tests, install `.[ui,dev]`. For the fully resolved reference dependency snapshot in [requirements.lock.txt](requirements.lock.txt), run `python setup_env.py --use-freeze --extras ui --editable`.

Verify the installation:

```bash
mc-bridge --version
mc-bridge-pipeline --version
mc-bridge-dashboard --version
```

All three commands should report `MC-BRIDGE 1.0.0`.

## Five-minute quick start

Run the deterministic end-to-end receiver example:

```bash
python examples/quickstart.py
```

Expected output:

```text
MC-BRIDGE 1.0.0
mode=MoSK symbols=8 SER=0
```

This fast check loads the reference configuration and executes the transport, OECT, noise, and detection path without creating a study workspace. A zero error count in this eight-symbol check is only a software sanity result, not a statistical SER claim.

Launch the graphical control panel:

```bash
mc-bridge-dashboard
```

The equivalent source-tree module command is:

```bash
python -m analysis.dashboard.launcher
```

Windows users can also double-click `Launch_MC-BRIDGE.bat`. The launcher binds to loopback by default; see [SECURITY.md](SECURITY.md) before considering remote access.

## Public commands

| Command | Purpose |
| --- | --- |
| `mc-bridge` | Preferred core runner for receiver-analysis stages 01, 02A, 02B, 03, and 04. |
| `mc-bridge-pipeline` | Full orchestrator for core simulations, derived plots, tables, sensitivity/timing studies, and other registered stages. |
| `mc-bridge-dashboard` | Local Streamlit control panel for run setup, monitoring, results inspection, and system mapping. |

Use `COMMAND --help` for the authoritative option list. The release-focused command guide is [docs/CLI_REFERENCE.md](docs/CLI_REFERENCE.md).

## Dashboard

The dashboard is a user interface over the same CLI and stage registry; it does not introduce a second numerical implementation.

- **Overview** summarizes the configuration, stage registry, workspace health, and receiver architecture.
- **Run setup** selects stages, modes, presets, ablations, concurrency, and advanced CLI overrides while showing the exact command before launch.
- **Results** explores generated datasets, figures, logs, debug records, provenance, and workspace maintenance actions.
- **System map** connects public entry points to analysis services and physics modules.

Long jobs run in a background process with live stage/task telemetry, log tailing, worker status, stop controls, and resume metadata. Destructive maintenance actions are guarded and require explicit confirmation in the UI.

## Configuration

The public base configuration is [config/default.yaml](config/default.yaml). It uses the validated schema and includes the transport, binding, OECT, noise, detector, channel-profile, and analysis settings needed by the CLI, dashboard, and deterministic quickstart. Create scenario-specific YAML files from this documented baseline rather than relying on private study configurations.

The configuration files contain:

- physical and biological constants;
- DA, `SERO` (serotonin/5-HT), and CTRL channel parameters;
- release, transport, binding, OECT, noise, and detection settings;
- simulation time grid, sequence length, seed, modulation, ISI, and guard policy;
- stage and dashboard safety settings.

Run with a custom configuration:

```bash
mc-bridge --config path/to/scenario.yaml --run-stages 1 --modes MoSK
```

Configuration values are resolved and validated before execution. Keep units explicit in derived scenario files; the baseline uses SI units in code and suffixes such as `_s`, `_Hz`, `_F`, `_S`, `_m2_s`, and `_um` in YAML keys where practical.

## Receiver-analysis registry

| ID | Analysis family | Primary diagnostic |
| --- | --- | --- |
| 01 | SER versus molecule budget | SER curves and uncertainty summaries. |
| 02A | LoD versus distance | Target-qualified LoD trends across distance. |
| 02B | Hybrid decision-surface grid | Hybrid operating regions over molecule-budget and distance grids. |
| 03 | OECT device figure of merit | Receiver feasibility or SER over device parameters. |
| 04 | Guard/ISI frontier *(experimental registry stage)* | Reliability, memory, guard, and effective-rate trade-offs. |
| 08 | Sensitivity | Transport, binding, device, noise, and reference sensitivities. |
| 09 | Symbol-period sweep | Timing, SER, empirical MI, and effective-rate trends. |
| 10 | Information-retention proxy | Memoryless scalar soft-MI proxy from calibrated statistics. |
| 11 | Hybrid multidimensional summaries *(experimental registry stage)* | Hybrid multidimensional benchmark plots. |

Stage 10 is not a finite-memory channel-capacity estimator. Confusion-matrix empirical MI and the separate scalar soft-MI proxy are finite-sample diagnostics and must be interpreted with their recorded assumptions.

## Outputs and reproducibility

MC-BRIDGE creates the following workspace on demand:

```text
results/
├── cache/       # resume-compatible per-seed/intermediate state
├── data/        # CSV and structured numerical outputs
├── dashboard/   # local dashboard state, configs, and transcripts
├── figures/     # rendered plots
├── logs/        # execution logs
└── tables/      # tabular exports
```

Reproducibility features include deterministic seed plans, isolated symbol/release/binding/electrical RNG streams, atomic writes, cache identities tied to numerical-model versions and relevant configuration, run fingerprints, configuration snapshots, structured progress records, and resume-aware aggregation. Optional LoD qualification fixes the adaptively nominated candidate before evaluating it once on disjoint held-out seeds, with both Wilson and stratified moving-block-bootstrap upper bounds recorded in the output.

When publishing results, record at minimum:

1. MC-BRIDGE version and Git commit.
2. Configuration file and any CLI overrides.
3. Seed base, seed count, sequence length, and ISI policy.
4. Calibration and correlation mode.
5. Hardware and software provenance for absolute runtime claims.

## Validation boundary

The baseline implementation includes analytical component checks, stochastic-reference comparisons, deterministic end-to-end closure checks, convergence studies, calibration-stability checks, and runtime/reproducibility tests. These checks support implementation consistency over the tested ranges.

They do **not** establish experimental accuracy for a particular aptamer, hydrogel, OECT geometry, biological preparation, or organoid. Device-specific use requires measured transport, binding, transduction, and noise calibration. Wilson intervals attached to ISI-enabled error traces are approximate diagnostics because serial dependence weakens independent-binomial coverage assumptions. Dependence-aware claims should use the public stratified moving-block-bootstrap utilities and report the selected block policy.

## Python API

The stable v1 facade exposes the release version and single-sequence entry point:

```python
from mc_bridge import __version__, run_sequence

print(__version__)
result = run_sequence(processed_config)
print(result["SER"])
```

See [examples/quickstart.py](examples/quickstart.py) for a complete small deterministic example.

## Repository layout

```text
mc_bridge/       # stable public facade and version
src/             # transport, binding, OECT, noise, detection, and pipeline engine
analysis/        # runners, stages, services, validation, plotting, and dashboard
config/          # validated baseline scenario configuration
examples/        # minimal programmatic examples
tests/           # numerical and physics-level tests
docs/            # user manual, CLI guide, screenshots, and versioning policy
tools/           # production-tree builder and release verifier
```

`requirements.lock.txt` records the resolved Python 3.11 reference environment. The version ranges in `pyproject.toml` and `requirements.in` remain the portable installation policy for Python 3.11-3.13.

Generated results, simulator-paper/SP workflows, manuscript sources and evidence archives, the separate `analysis/experimental/` sandbox, optional MATLAB-only helpers, caches, local environments, and internal assistant instructions are intentionally excluded from the public base repository. Registry stages 04 and 11 remain available because they are integrated simulator analyses, but they are explicitly labeled experimental in the dashboard, CLI metadata, and manual.

## Documentation

- [Technical user manual](docs/USER_MANUAL.md)
- [Publication-ready PDF user manual](docs/MC-BRIDGE_User_Manual_v1.0.pdf)
- [Downloadable Word user manual](docs/MC-BRIDGE_User_Manual_v1.0.docx)
- [CLI reference](docs/CLI_REFERENCE.md)
- [Versioning policy](docs/VERSIONING.md)
- [Contributing guide](CONTRIBUTING.md)
- [Security policy](SECURITY.md)

## Citation

Use the repository's [CITATION.cff](CITATION.cff) through GitHub's **Cite this repository** control. Cite the exact software release or commit used to generate your results. Add an archive DOI only after one has been issued; do not invent or reuse a placeholder DOI.

## License

MC-BRIDGE is released under the [MIT License](LICENSE).

## Status

Prepared release version: **1.0.0** (publish with tag **v1.0.0**). See [CHANGELOG.md](CHANGELOG.md) for release notes.
