"""MC-BRIDGE analysis and orchestration package.

Public v1.0 environment variables use the ``MC_BRIDGE_`` prefix.  The runtime
currently keeps its tested ``MCVD_`` keys internally, so new names are mirrored
to their legacy equivalents at package import time.  Existing v0.x automation
therefore continues to work while new documentation can use MC-BRIDGE naming.
"""

from __future__ import annotations

import os


def _install_environment_aliases() -> None:
    public_prefix = "MC_BRIDGE_"
    legacy_prefix = "MCVD_"
    for key, value in tuple(os.environ.items()):
        if key.startswith(public_prefix):
            os.environ.setdefault(f"{legacy_prefix}{key[len(public_prefix):]}", value)


_install_environment_aliases()
