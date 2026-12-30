"""Single source of truth for the SDK version.

Lives in its own leaf module so both the package root and the gateways can
import it without circular imports.
"""

from __future__ import annotations

__version__ = "1.4.0"
