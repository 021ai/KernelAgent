# Copyright (c) Meta Platforms, Inc. and affiliates.
# Licensed under the Apache License, Version 2.0

"""Compatibility import for :mod:`zjlab_agent.targets.backends`."""

import sys

from .targets import backends as _implementation

sys.modules[__name__] = _implementation
