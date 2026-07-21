"""Legacy transport entry point.

``finite_burst_concentration`` is retained here as an alias to the configured
burst model. New channel models belong in :mod:`src.mc_channel.transport`.
"""

from .mc_channel.transport import burst_profile as finite_burst_concentration

__all__ = ["finite_burst_concentration"]
