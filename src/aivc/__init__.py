"""Backward-compatible import alias for the Cytoweave package.

New code should import ``cytoweave``.  This alias preserves the initial
stage-A examples and will be removed only through an explicit major-version
migration.
"""

from cytoweave import *  # noqa: F401,F403
from cytoweave import __version__
