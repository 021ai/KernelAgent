"""Shared model transport for fusion generation and shape extraction."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from .event_adapter import EventAdapter


def request_fusion(
    provider: Any,
    model: str,
    system: str,
    prompt: str,
    *,
    timeout_s: int,
    events_path: Path,
    extras: dict[str, Any],
    store_responses: bool = False,
    stop_event=None,
    on_delta=None,
) -> dict[str, Any]:
    """Send one request and return the fusion response envelope."""
    openai = provider.name == "openai"
    responses = openai and os.getenv("OPENAI_WIRE_API", "responses").strip().lower() == "responses"
    try:
        if responses:
            adapter = EventAdapter(
                model=model, store_responses=store_responses, timeout_s=timeout_s,
                jsonl_path=events_path, stop_event=stop_event, on_delta=on_delta,
                client=getattr(provider, "client", None),
            )
            return adapter.stream(system_prompt=system, user_prompt=prompt, extras=extras)

        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ]
        options = {"max_tokens": 16000, **extras}
        if openai:
            options["timeout"] = timeout_s
        reply = provider.get_response(model, messages, **options)
        text = reply.content or ""
        if openai and text and on_delta is not None:
            try:
                on_delta(text)
            except Exception:
                pass
        return {"output_text": text, "response_id": reply.response_id or None, "error": None}
    except Exception as exc:
        return {
            "output_text": "",
            "response_id": None,
            "error": f"stream_error: {type(exc).__name__}: {exc}",
        }
