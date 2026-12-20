"""Tools a voice agent can call. Inputs are validated against each tool's schema before it runs (with eager
input streaming the API no longer validates them)."""

from __future__ import annotations

import datetime as dt
import inspect
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

_TYPES: dict[str, type | tuple[type, ...]] = {
    "string": str,
    "integer": int,
    "number": (int, float),
    "boolean": bool,
    "object": dict,
    "array": list,
}


def validate(schema: dict[str, Any], value: Any) -> list[str]:
    """Minimal JSON-schema check (types, required, enum, additionalProperties) for flat tool inputs."""
    if not isinstance(value, dict):
        return ["input must be an object"]
    errors = [f"missing required field {k!r}" for k in schema.get("required", []) if k not in value]
    props = schema.get("properties", {})
    for k, v in value.items():
        spec = props.get(k)
        if spec is None:
            if schema.get("additionalProperties") is False:
                errors.append(f"unexpected field {k!r}")
            continue
        t = spec.get("type")
        if t and not (isinstance(v, _TYPES[t]) and not (t in ("integer", "number") and isinstance(v, bool))):
            errors.append(f"{k!r} must be {t}")
        if "enum" in spec and v not in spec["enum"]:
            errors.append(f"{k!r} must be one of {spec['enum']}")
    return errors


@dataclass
class ToolContext:
    session_id: str
    emit: Callable[[dict[str, Any]], None]
    end_call: Callable[[str], None]


@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict[str, Any]
    fn: Callable[..., Awaitable[str] | str]
    filler: str | None = None  # said while a slow tool runs, e.g. "One moment."

    def definition(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description, "input_schema": self.input_schema}

    async def run(self, args: dict[str, Any], ctx: ToolContext) -> tuple[str, bool]:
        errors = validate(self.input_schema, args)
        if errors:
            return "Invalid input: " + "; ".join(errors), True
        try:
            out = self.fn(ctx=ctx, **args)
            if inspect.isawaitable(out):
                out = await out
            return str(out), False
        except Exception as exc:  # the model gets the error and can recover
            return f"{type(exc).__name__}: {exc}", True


def _now(ctx: ToolContext, timezone: str = "UTC") -> str:
    try:
        tz = ZoneInfo(timezone)
    except ZoneInfoNotFoundError:
        return f"Unknown time zone {timezone!r}."
    return dt.datetime.now(tz).strftime("%A %d %B %Y, %H:%M %Z")


def _end_call(ctx: ToolContext, reason: str = "conversation finished") -> str:
    ctx.end_call(reason)
    return "The call will end after your goodbye."


_ORDERS = {
    "A100": "shipped yesterday with UPS, arriving Thursday",
    "A200": "processing; it ships within two business days",
    "A300": "delivered on Monday to the front desk",
}


def _order_status(ctx: ToolContext, order_id: str) -> str:
    key = order_id.strip().upper().replace(" ", "").replace("-", "")
    return f"Order {key} is {_ORDERS[key]}." if key in _ORDERS else f"No order {order_id!r} was found."


def _transfer(ctx: ToolContext, department: str) -> str:
    ctx.emit({"type": "transfer", "department": department})
    return f"Transfer to {department} requested."


BUILTIN: dict[str, Tool] = {
    "get_time": Tool(
        "get_time",
        "Current date and time in an IANA time zone.",
        {
            "type": "object",
            "properties": {"timezone": {"type": "string", "description": "e.g. Europe/Paris"}},
            "additionalProperties": False,
        },
        _now,
    ),
    "end_call": Tool(
        "end_call",
        "End the call after saying goodbye, when the caller is done.",
        {"type": "object", "properties": {"reason": {"type": "string"}}, "additionalProperties": False},
        _end_call,
    ),
    "order_status": Tool(
        "order_status",
        "Look up the status of an order by its id (like A100).",
        {
            "type": "object",
            "properties": {"order_id": {"type": "string"}},
            "required": ["order_id"],
            "additionalProperties": False,
        },
        _order_status,
        filler="Let me check that.",
    ),
    "transfer_to_human": Tool(
        "transfer_to_human",
        "Transfer the caller to a human agent in a department.",
        {
            "type": "object",
            "properties": {"department": {"type": "string", "enum": ["sales", "support", "billing"]}},
            "required": ["department"],
            "additionalProperties": False,
        },
        _transfer,
    ),
}


def resolve_tools(names: list[str]) -> list[Tool]:
    unknown = [n for n in names if n not in BUILTIN]
    if unknown:
        raise ValueError(f"unknown tools {unknown}; available: {sorted(BUILTIN)}")
    return [BUILTIN[n] for n in names]
