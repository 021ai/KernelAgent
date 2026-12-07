# Copyright (c) Meta Platforms, Inc. and affiliates.
# Modified for ZJlabAgent. See repository history for changes.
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

"""Bind YAML values to the original callable signature."""

from collections.abc import Mapping
from functools import wraps
from inspect import BoundArguments, Parameter, Signature, signature

from omegaconf import OmegaConf


_VARIADIC = {Parameter.VAR_POSITIONAL, Parameter.VAR_KEYWORD}


def _yaml_options(path) -> Mapping:
    if path is None:
        return {}
    options = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    if not isinstance(options, Mapping):
        raise TypeError("YAML argument configuration must be a mapping")
    return options


def _bind_arguments(call: Signature, args: tuple, kwargs: dict) -> BoundArguments:
    config_path = kwargs.pop("config", None)
    bound = call.bind_partial(*args, **kwargs)
    options = _yaml_options(config_path)
    parameters = call.parameters.values()
    named = {parameter.name for parameter in parameters if parameter.kind not in _VARIADIC}
    for name in named:
        if name in options and name not in bound.arguments:
            bound.arguments[name] = options[name]

    for parameter in parameters:
        if parameter.kind is Parameter.VAR_KEYWORD:
            extras = {name: value for name, value in options.items() if name not in named}
            explicit = bound.arguments.get(parameter.name, {})
            bound.arguments[parameter.name] = {**extras, **explicit}
            break

    bound.apply_defaults()
    missing = [name for name in call.parameters if name not in bound.arguments]
    if missing:
        raise TypeError(f"Missing required arguments: {missing}")
    return bound


def _configured_call(function):
    call = signature(function)

    @wraps(function)
    def invoke(*args, **kwargs):
        bound = _bind_arguments(call, args, kwargs)
        return function(*bound.args, **bound.kwargs)

    return invoke


def config_injectable(target):
    """Supply arguments from YAML with explicit values taking precedence."""
    if isinstance(target, type):
        target.__init__ = _configured_call(target.__init__)
        return target
    return _configured_call(target)
