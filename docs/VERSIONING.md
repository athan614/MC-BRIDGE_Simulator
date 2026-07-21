# Versioning and release policy

MC-BRIDGE follows Semantic Versioning (`MAJOR.MINOR.PATCH`).

- **MAJOR** changes may alter public commands, configuration contracts, output schemas, or numerical behavior in backward-incompatible ways.
- **MINOR** changes add backward-compatible models, stages, diagnostics, or interfaces.
- **PATCH** changes correct defects or documentation without intentionally changing public contracts.

The single source of the runtime version is `mc_bridge/_version.py`. Hatch reads the same value for package metadata. A release must synchronize:

1. `mc_bridge/_version.py`
2. `CITATION.cff`
3. `CHANGELOG.md`
4. README and user-manual release labels
5. the Git tag (`vMAJOR.MINOR.PATCH`) and GitHub release title

The prepared release version is **1.0.0**. Publish it with tag **v1.0.0** so the source, tag, and GitHub release title agree.

## Compatibility

Public v1 variables use the `MC_BRIDGE_` prefix. The runtime mirrors those variables to established internal `MCVD_` keys so v0.x automation remains usable. Internal CSS identifiers and cache keys are not public APIs unless documented explicitly.

## Distribution model

v1.0.0 is prepared as a GitHub source release. The supported installation path is a cloned checkout with an editable install (`python -m pip install -e .` or `python -m pip install -e ".[ui]"`). This preserves the repository-local configuration, analysis modules, and generated `results/` workspace used by the release workflows.
