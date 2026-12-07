"""Compatibility import for :mod:`zjlab_agent.prompts.context`."""

import sys

from .prompts import context as _implementation

sys.modules[__name__] = _implementation
