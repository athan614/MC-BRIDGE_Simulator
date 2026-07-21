# Contributing

Thanks for helping improve MC-BRIDGE.

## Ground rules

- Keep the release, transport, binding, OECT, noise/reference, and detector contracts stable. Changes that alter equations or default physical assumptions require a design note and focused validation.
- Favor vectorized NumPy and profile performance-sensitive paths before optimizing them.
- Add tests for new logic and run `python -m pytest -q` before opening a pull request.

## Dev environment

```bash
python -m pip install -e ".[ui,dev]"
python setup_project.py
python -m pytest -q
```

## Style

- Support Python 3.11-3.13 and add type hints to new public interfaces.
- Keep user-facing terminology consistent across the public API and documentation, and define statistical assumptions explicitly.
- Plotting code should use `analysis.common.ieee_plot_style.apply_ieee_style()` where appropriate.
- Figures should use consistent fonts and markers; include uncertainty intervals when they are statistically justified.

## Pull requests

1. Open an issue summarizing the change and why it’s needed.
2. Keep PRs focused; include benchmarks if runtime changes.
3. Update the README, user manual, and CLI help if you add flags or outputs.
4. Include before/after images for plot changes.

## Reproducibility checklist

- Independent RNG (`SeedSequence`) per worker.
- Resume & checkpoints verified with `--resume` (no duplicate work).
- Calibration cache keys update when Nm/distance/guard changes.
- Configuration, seed plan, and software version are recorded with derived outputs.

## License & attribution

- By contributing, you agree to license your contribution under the repository’s MIT license.
- If you add data/figures from external sources, include clear attribution.
