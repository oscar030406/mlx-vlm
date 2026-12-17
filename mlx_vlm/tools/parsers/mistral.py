# Vendored from mlx-lm 0.31.3 (mlx_lm/tool_parsers/mistral.py).
# Copyright © 2026 Apple Inc.

import json
from typing import Any

import regex as re

# Mistral emits two official tool-call shapes after the [TOOL_CALLS] marker:
#   - v11/tekken tokenizer: ``name[ARGS]{json}`` (Mistral-Small-3.x, Devstral),
#     with ``[CALL_ID]id`` after the name in some versions. Parallel calls follow
#     each other on one line, each behind its own marker.
#   - classic v3 tokenizer: a JSON array ``[{"name": ..., "arguments": ...}]``
#     (Mistral-7B-v0.3, Mixtral, Ministral-8B)
_call_header = re.compile(r"\s*([^\s\[\]]+)(?:\[CALL_ID\]\w+)?\[ARGS\]\s*(?=\{)")
_decoder = json.JSONDecoder()

tool_call_start = "[TOOL_CALLS]"
tool_call_end = ""


def parse_tool_call(text: str, tools: Any | None = None):
    calls = []
    match = _call_header.match(text)
    while match is not None:
        try:
            arguments, end = _decoder.raw_decode(text, match.end())
        except json.JSONDecodeError:
            if not calls:
                raise
            break  # Keep the calls before a truncated one.
        calls.append(dict(name=match.group(1), arguments=arguments))
        marker = text.find(tool_call_start, end)
        if marker < 0:
            break
        match = _call_header.match(text, marker + len(tool_call_start))
    if calls:
        return calls if len(calls) > 1 else calls[0]

    try:
        parsed = json.loads(text.strip())
    except json.JSONDecodeError as exc:
        raise ValueError(f"Could not parse tool call from: {text}") from exc

    calls = parsed if isinstance(parsed, list) else [parsed]
    if calls and all(isinstance(c, dict) and "name" in c for c in calls):
        return [dict(name=c["name"], arguments=c.get("arguments", {})) for c in calls]
    raise ValueError(f"Could not parse tool call from: {text}")
