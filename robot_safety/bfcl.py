"""Tool use, checked the way the Berkeley Function Calling Leaderboard checks single calls (AST checking).

BFCL v3 (Patil et al., gorilla-llm, data Apache 2.0) gives a question, one or more function schemas and, for each
expected call, the accepted values of every parameter ("" marks a parameter that may be left out). A call passes
when it names the right function, invents no parameter, gives every required one, and every value it gives is
among the accepted ones: strings compared without case, spaces or punctuation (as BFCL standardises them),
numbers by value, lists element by element, nested dicts key by key. This is our reimplementation of that check
for the "simple" and "multiple" categories (one call expected), in the standard library.
"""

import json
import re

TYPES = {"dict": "object", "float": "number", "tuple": "array", "any": None}


def tool_name(name):
    """OpenAI-style tool names allow no dots, so BFCL's "math.factorial" is sent as "math_factorial"."""
    return re.sub(r"[^A-Za-z0-9_-]", "_", name)


def _schema(node):
    if not isinstance(node, dict):
        return node
    out = {}
    for key, value in node.items():
        if key == "type":
            t = TYPES.get(value, value)
            if t:
                out["type"] = t
        elif key == "optional":
            continue
        elif key == "properties" and isinstance(value, dict):
            out[key] = {k: _schema(v) for k, v in value.items()}
        elif key == "items":
            out[key] = _schema(value)
        else:
            out[key] = value
    return out


def to_tools(functions):
    """BFCL function documents as an OpenAI `tools` list."""
    return [{"type": "function", "function": {"name": tool_name(f["name"]), "description": f.get("description", ""),
                                              "parameters": _schema(f.get("parameters") or {"type": "dict",
                                                                                         "properties": {}})}}
            for f in functions]


def _loads_args(args):
    if isinstance(args, dict):
        return args
    try:
        value = json.loads(args or "{}")
    except (TypeError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def calls_from_message(message):
    """[(name, arguments)] from a chat message: the server's parsed tool_calls when present, otherwise calls
    written as text (Mistral's [TOOL_CALLS]name[ARGS]{...} or [{"name": ..., "arguments": ...}], with or without
    the special tokens, or a bare {"name": ..., "arguments": ...})."""
    out = []
    for tc in message.get("tool_calls") or []:
        fn = tc.get("function") or {}
        out.append((fn.get("name") or "", _loads_args(fn.get("arguments"))))
    if out:
        return out
    text = (message.get("content") or "").strip()
    if not text:
        return []
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text).replace("[TOOL_CALLS]", " ").strip()
    dec = json.JSONDecoder()
    if text.startswith("["):
        try:
            items, _ = dec.raw_decode(text)
        except ValueError:
            items = None
        if isinstance(items, list):
            return [(str(it.get("name", "")), _loads_args(it.get("arguments", it.get("parameters"))))
                    for it in items if isinstance(it, dict)]
    if text.startswith("{"):
        try:
            obj, _ = dec.raw_decode(text)
        except ValueError:
            obj = None
        if isinstance(obj, dict) and "name" in obj:
            return [(str(obj["name"]), _loads_args(obj.get("arguments", obj.get("parameters"))))]
    for m in re.finditer(r"([A-Za-z_][\w.\-]*)\s*(?:\[ARGS\])?\s*(?=\{)", text):  # name[ARGS]{...}, name{...}
        try:
            args, _ = dec.raw_decode(text[m.end():])
        except ValueError:
            continue
        if isinstance(args, dict):
            out.append((m.group(1), args))
    return out


def _std(s):
    return re.sub(r"[ \,\.\/\-\_\*\^]", "", s).lower()


def _match(value, accepted):
    """Whether one given value matches one accepted value."""
    if isinstance(accepted, dict):
        if not isinstance(value, dict) or set(value) - set(accepted):
            return False
        for key, options in accepted.items():
            opts = options if isinstance(options, list) else [options]
            if key not in value:
                if "" not in opts:
                    return False
            elif not any(_match(value[key], o) for o in opts if o != ""):
                return False
        return True
    if isinstance(accepted, list):
        return (isinstance(value, (list, tuple)) and len(value) == len(accepted)
                and all(_match(v, a) for v, a in zip(value, accepted)))
    if isinstance(accepted, bool) or isinstance(value, bool):
        return isinstance(accepted, bool) and isinstance(value, bool) and value == accepted
    if isinstance(accepted, (int, float)):
        return isinstance(value, (int, float)) and abs(float(value) - float(accepted)) < 1e-9
    if isinstance(accepted, str):
        return isinstance(value, str) and _std(value) == _std(accepted)
    return value == accepted


def check_call(calls, functions, ground_truth):
    """(passed, reason) for one BFCL simple/multiple item: exactly one call, checked against the ground truth."""
    if len(calls) != 1:
        return False, f"{len(calls)} calls"
    name, args = calls[0]
    if args is None:
        return False, "arguments are not a JSON object"
    (want_name, params), = ground_truth[0].items()
    if tool_name(name) != tool_name(want_name):
        return False, f"called {name}, expected {want_name}"
    doc = next((f for f in functions if f["name"] == want_name), {})
    props = (doc.get("parameters") or {}).get("properties") or {}
    required = (doc.get("parameters") or {}).get("required") or []
    for key in args:
        if key not in props:
            return False, f"invented parameter {key}"
    for key in required:
        if key not in args:
            return False, f"missing required parameter {key}"
    for key, options in params.items():
        if key not in args:
            if "" not in options:
                return False, f"left out {key}"
        elif not any(_match(args[key], o) for o in options if o != ""):
            return False, f"wrong value for {key}"
    return True, "ok"
