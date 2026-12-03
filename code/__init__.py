"""Independent, controlled wind-turbine experiment package.

The package is intentionally self-contained under ``experiment/code``.  It
never imports implementation modules from ``RHDK``; RHDK is used only as the
read-only source of the configured raw CSV files.
"""

from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parent

__all__ = ["PACKAGE_ROOT", "PROJECT_ROOT"]
