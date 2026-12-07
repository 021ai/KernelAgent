"""Compatibility import for :mod:`zjlab_agent.targets.torch_runtime`."""

import sys

from .targets import torch_runtime as _implementation

sys.modules[__name__] = _implementation
