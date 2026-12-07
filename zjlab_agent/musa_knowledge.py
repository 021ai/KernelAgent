"""Compatibility import for :mod:`zjlab_agent.prompts.knowledge`."""

import sys

from .prompts import knowledge as _implementation

sys.modules[__name__] = _implementation
