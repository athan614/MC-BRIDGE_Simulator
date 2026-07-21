"""Release-facing figure builders.

Plot modules consume versioned CSV artifacts; they do not rerun the simulator.
Keeping rendering separate from simulation makes figures reproducible and lets
new presentation layers reuse the same audited data products.
"""
