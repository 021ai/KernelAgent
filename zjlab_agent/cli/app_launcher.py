#!/usr/bin/env python3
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

"""Shared command-line and server settings for the Gradio entry points."""

import argparse
import os
from pathlib import Path

_META_CERTIFICATE = Path("/var/facebook/x509_identities/server.pem")


ConsoleValues = tuple[str, str, str, str, str | None]


def console_values(
    status: str, report: str, code: str, details: str, download: Path | None,
) -> ConsoleValues:
    return status, report, code, details, str(download) if download else None


def parse_ui_address(
    description: str, default_port: int, *, address_help: bool = False
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    port_help = "Port to run the UI on" if address_help else None
    host_help = "Host to bind to" if address_help else None
    parser.add_argument("--port", type=int, default=default_port, help=port_help)
    parser.add_argument("--host", default="localhost", help=host_help)
    return parser.parse_args()


def launch_ui(app, host: str, port: int, *, theme=None) -> None:
    options = {"share": False, "show_error": True, "server_port": port}
    if theme is not None:
        options["theme"] = theme

    if _META_CERTIFICATE.exists():
        host = os.uname()[1]
        certificate = str(_META_CERTIFICATE)
        options.update(
            ssl_keyfile=certificate, ssl_certfile=certificate, ssl_verify=False,
            inbrowser=False,
        )
        print(f"Visit https://{host}:{port}/")
    else:
        options["inbrowser"] = True
        print(f"Visit http://{host}:{port}/")

    app.launch(server_name=host, **options)
