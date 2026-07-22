# Changelog

All notable changes to MC-BRIDGE are documented here. The project follows [Semantic Versioning](https://semver.org/).

## [1.0.1]

### Fixed

- Made dashboard and stage-control tests portable across Windows and Linux.
- Preserved raw transcript line endings consistently across supported platforms.

### Notes

- This patch does not change simulator models, numerical calculations, configuration behaviour, or scientific outputs.

## [1.0.0]

### Added

- First public MC-BRIDGE release of the modular OECT-based molecular-communication receiver-chain simulator.
- Stable public Python facade (`mc_bridge`) and public commands (`mc-bridge`, `mc-bridge-pipeline`, and `mc-bridge-dashboard`).
- Streamlit control panel for configuring runs, monitoring progress, inspecting results, and mapping module ownership.
- Reproducible seeded execution, resume-aware caches, structured progress records, and provenance-oriented outputs.
- Professional README, technical user manual, versioning policy, citation metadata, release-verification tooling, and automated CI.

### Scientific scope

- Finite release, restricted molecular communication via diffusion (MCvD), clearance, point or square-area observation, and finite inter-symbol-interference memory.
- Mean-field and stochastic binding, quasi-static OECT transduction, continuous sequence-level correlated thermal/flicker/drift noise, matched-control processing, and calibrated MoSK/CSK/Hybrid detection.
- Receiver-analysis stages for SER, LoD, device co-design, guard/ISI, sensitivity, timing, Hybrid decision surfaces, and information-retention diagnostics.
- Optional disjoint held-out LoD qualification and stratified moving-block-bootstrap uncertainty services for serially dependent symbol sequences.

### Notes

- Results are scenario-specific simulator outputs, not experimental device validation.
- Empirical mutual information and the Stage-10 soft-MI proxy are diagnostics, not finite-memory channel-capacity estimates.
- v1.0.0 is prepared for distribution as a GitHub source release and supports editable installation from a cloned checkout.
- The public base intentionally excludes simulator-paper/SP workflows, manuscript evidence, generated results, and internal development-only assets.

[1.0.1]: https://github.com/athan614/MC-BRIDGE_Simulator/compare/v1.0.0...v1.0.1
[1.0.0]: https://github.com/athan614/MC-BRIDGE_Simulator/releases/tag/v1.0.0
