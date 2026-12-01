"""Orbitforecast package infrastructure.

Scientific propagation and learning modules are introduced by later tasks.  The
package is deliberately importable without importing optional scientific stacks.
"""

from importlib.metadata import PackageNotFoundError, version


try:
    __version__ = version("orbit-research-base")
except PackageNotFoundError:
    # Allows source-tree tooling to run before editable installation.
    __version__ = "0+unknown"


__all__ = ["__version__"]
