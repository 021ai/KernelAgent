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

"""Config injection contracts for functions, methods and constructors."""

import pytest

from utils.config_injectable import config_injectable


def _argument_values(a, b, c=10):
    return a, b, c


_configured_function = config_injectable(_argument_values)


class _ExampleMethods:
    @config_injectable
    def values(self, a, b, c=10):
        return _argument_values(a, b, c)


@config_injectable
class _ConfiguredInstance:
    def __init__(self, a, b, c=10):
        self.values = _argument_values(a, b, c)


@config_injectable
class _OptionsInstance:
    def __init__(self, name, mode="default", **extra):
        self.settings = name, mode, extra


@config_injectable
def _configured_options(a, b=10, **opts):
    return a, b, opts


@pytest.fixture
def from_yaml(tmp_path):
    def create(content):
        settings = tmp_path / "settings.yaml"
        settings.write_text(content, encoding="utf-8")
        return {"config": settings}

    return create


@pytest.mark.parametrize(
    ("args", "provided", "settings", "expected"),
    [
        pytest.param((1, 2), {"c": 3}, None, (1, 2, 3), id="explicit"),
        pytest.param((), {}, "a: 5\nb: 10\nc: 20\n", (5, 10, 20), id="yaml"),
        pytest.param((1,), {}, "a: 999\nb: 100\nc: 200\n", (1, 100, 200), id="positional-wins"),
    ],
)
def test_injection_across_functions_and_constructors(args, provided, settings, expected, from_yaml):
    options = {**(from_yaml(settings) if settings is not None else {}), **provided}
    assert _configured_function(*args, **options) == expected
    assert _ConfiguredInstance(*args, **options).values == expected


def test_injection_binds_the_instance_method(from_yaml):
    options = from_yaml("b: 100\nc: 200\n")
    assert _ExampleMethods().values(1, **options) == (1, 100, 200)


@pytest.mark.parametrize(
    ("args", "settings"),
    [
        pytest.param((1,), None, id="explicit-missing"),
        pytest.param((), "a: 5\n", id="yaml-missing"),
    ],
)
def test_injection_rejects_missing_required_values(args, settings, from_yaml):
    options = from_yaml(settings) if settings is not None else {}
    with pytest.raises(TypeError, match="Missing required arguments"):
        _configured_function(*args, **options)


@pytest.mark.parametrize(
    ("args", "settings", "provided", "expected"),
    [
        pytest.param(("test",), None, {"foo": 1, "bar": 2}, ("test", "default", {"foo": 1, "bar": 2}), id="explicit"),
        pytest.param((), "name: from_yaml\nmode: fast\n", {"warmup": 25, "repeat": 100},
                     ("from_yaml", "fast", {"warmup": 25, "repeat": 100}), id="yaml-and-extras"),
        pytest.param((), "name: solo\n", {}, ("solo", "default", {}), id="no-extras"),
    ],
)
def test_constructor_injection_preserves_extra_kwargs(args, settings, provided, expected, from_yaml):
    options = {**(from_yaml(settings) if settings is not None else {}), **provided}
    assert _OptionsInstance(*args, **options).settings == expected


@pytest.mark.parametrize(
    ("settings", "provided", "expected"),
    [
        pytest.param("a: 1\nb: 2\n", {"debug": True}, (1, 2, {"debug": True}), id="explicit-extra"),
        pytest.param("a: 1\nb: 2\nextra_one: 100\nextra_two: 200\n", {},
                     (1, 2, {"extra_one": 100, "extra_two": 200}), id="yaml-extras"),
        pytest.param("a: 1\nextra: from_yaml\n", {"extra": "from_kwarg"},
                     (1, 10, {"extra": "from_kwarg"}), id="same-key-override"),
    ],
)
def test_function_injection_preserves_extra_kwargs(settings, provided, expected, from_yaml):
    assert _configured_options(**from_yaml(settings), **provided) == expected


def test_yaml_values_preserve_positional_only_and_variadic_arguments(tmp_path):
    @config_injectable
    def target(first, /, second=2, *extra, choice, **options):
        return first, second, extra, choice, options

    settings = tmp_path / "arguments.yaml"
    settings.write_text("first: 4\nchoice: from_yaml\nflag: true\n", encoding="utf-8")

    assert target(config=settings) == (4, 2, (), "from_yaml", {"flag": True})
    assert target(5, 6, 7, config=settings, flag=False) == (
        5, 6, (7,), "from_yaml", {"flag": False},
    )
