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

"""Discover and apply the optional proxy used by provider clients."""

import logging
import os
import shutil
import subprocess


_PROXY_KEYS = ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy")


def _get_meta_proxy_config() -> dict[str, str] | None:
    executable = shutil.which("with-proxy")
    if executable is None:
        return None
    try:
        response = subprocess.run([executable, "env"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return None
    if response.returncode:
        return None

    values = {}
    for line in response.stdout.splitlines():
        key, separator, value = line.partition("=")
        if separator and key.lower() in ("http_proxy", "https_proxy"):
            values[key.lower()] = value
    return values or None


def configure_proxy_environment() -> dict[str, str | None] | None:
    """Apply a discovered proxy and return the previous environment values."""
    settings = _get_meta_proxy_config()
    if not settings:
        return None

    previous = {name: os.environ.get(name) for name in _PROXY_KEYS}
    proxy = settings.get("https_proxy") or settings.get("http_proxy")
    if proxy:
        os.environ.update(dict.fromkeys(_PROXY_KEYS, proxy))
        logging.getLogger(__name__).info("Using environment-discovered model proxy")
    return previous
