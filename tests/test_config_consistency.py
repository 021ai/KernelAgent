# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Verify that default YAML configs stay consistent with their class __init__ defaults."""

import inspect
from importlib.resources import files

import pytest
from omegaconf import OmegaConf

from zjlab_agent.fusion.routing import AutoKernelRouter


# Add new (cls, yaml_path) pairs here to cover more configs.
_CONFIG_PAIRS = [
    (AutoKernelRouter, files("zjlab_agent.fusion") / "config" / "autoagent_default.yml"),
]


def _get_init_defaults(cls):
    """Extract defaults from the exported constructor signature."""
    params = inspect.signature(cls).parameters
    return {
        name: argument.default
        for name, argument in params.items()
        if argument.default is not inspect.Parameter.empty
    }


@pytest.mark.parametrize(
    "cls, yaml_path",
    _CONFIG_PAIRS,
    ids=[cls.__name__ for cls, _ in _CONFIG_PAIRS],
)
def test_yaml_matches_init_defaults(cls, yaml_path):
    """YAML keys and values must exactly match __init__ defaults."""
    with yaml_path.open(encoding="utf-8") as yaml_file:
        yaml_data = OmegaConf.to_container(OmegaConf.load(yaml_file), resolve=True)
    init_defaults = _get_init_defaults(cls)

    # Python equality alone treats false and zero as the same default.
    assert {key: (type(value), value) for key, value in yaml_data.items()} == {
        key: (type(value), value) for key, value in init_defaults.items()
    }
