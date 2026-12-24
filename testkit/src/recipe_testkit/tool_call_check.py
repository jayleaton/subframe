"""Tool-calling readiness check across non-streaming, streaming, and optional CLI smoke runs."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass

from .coding_acceptance_io import chat_request
from .opencode_check import opencode_check

LEAKED_CONTROL_TOKENS = (
    "[TOOL_CALLS]",
    "[CALL_ID]",
    "[ARGS]",
    "[/TOOL_CALLS]",
    "<tool_call>",
    "</tool_call>",
    "<|tool_call|>",
    "<|tool_calls_section_begin|>",
    "<function=",
    "<|python_tag|>",
)

TYPED_TOOL = {
    "type": "function",
    "function": {
        "name": "configure_service",
        "description": "Configure a service with typed parameters.",
        "parameters": {
            "type": "object",
            "properties": {
                "service": {"type": "string"},
                "port": {"type": "integer"},
                "dry_run": {"type": "boolean"},
                "tags": {"type": "array", "items": {"type": "string"}},
                "limits": {
                    "type": "object",
                    "properties": {"retries": {"type": "integer"}, "mode": {"type": "string"}},
                    "required": ["retries", "mode"],
                },
            },
            "required": ["service", "port", "dry_run", "tags", "limits"],
        },
    },
}

FS_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a project file by relative path.",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": "List entries in a project directory.",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        },
    },
]

PATCH_TOOL = {
    "type": "function",
    "function": {
        "name": "apply_patch",
        "description": "Write a multiline code patch to a file.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}, "patch": {"type": "string"}},
            "required": ["path", "patch"],
        },
    },
}


@dataclass(frozen=True)
class ToolCallConfig:
    max_tokens: int = 1024
    timeout_s: float = 180.0
    stream_modes: tuple[bool, ...] = (False, True)
    require_parallel_tools: bool = True
    check_tool_choice: bool = True
    with_opencode: bool = False
    require_opencode: bool = False
    mock: bool = False


def find_leaked_tokens(text: str) -> list[str]:
    """Return any raw tool or control markup tokens leaked into assistant content."""
    return [tok for tok in LEAKED_CONTROL_TOKENS if tok in (text or "")]


def _validate_call(tc: dict, expected_name: str | None = None) -> tuple[dict | None, str | None]:
    call_id = str(tc.get("id") or "").strip()
    fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
    name = str(fn.get("name") or "").strip()
    raw_args = fn.get("arguments")
    if not call_id:
        return None, f"tool call {name or '<unnamed>'!r} missing non-empty id"
    if not name:
        return None, "tool call missing function.name"
    if expected_name and name != expected_name:
        return None, f"expected function {expected_name!r}, got {name!r}"
    if isinstance(raw_args, dict):
        return raw_args, None
    if not isinstance(raw_args, str) or not raw_args.strip():
        return None, f"tool call {name!r} missing JSON arguments"
    try:
        parsed = json.loads(raw_args)
    except ValueError as err:
        return None, f"malformed tool call JSON for {name!r}: {err}"
    if not isinstance(parsed, dict):
        return None, f"tool call {name!r} arguments must decode to a JSON object"
    return parsed, None


def _check_typed_single(url: str, model: str, stream: bool, cfg: ToolCallConfig) -> dict:
    prompt = (
        "Call configure_service with service='worker-api', port=8443, dry_run=true, "
        "tags=['blue', 'canary'], and limits={'retries': 3, 'mode': 'strict'}."
    )
    res = chat_request(
        url,
        model,
        {
            "messages": [{"role": "user", "content": prompt}],
            "tools": [TYPED_TOOL],
            "temperature": 0.0,
            "max_tokens": cfg.max_tokens,
        },
        cfg.timeout_s,
        stream=stream,
    )
    failures: list[str] = []
    if not res.get("ok"):
        failures.append(f"request failed: {res.get('error')}")
        return {"passed": False, "failures": failures}
    if leaked := find_leaked_tokens(res.get("content", "")):
        failures.append(f"leaked control tokens in content: {leaked}")
    calls = res.get("tool_calls") or []
    if res.get("finish_reason") != "tool_calls" or not calls:
        failures.append(f"expected finish_reason='tool_calls' with >=1 call, got {res.get('finish_reason')!r}")
        return {"passed": False, "failures": failures}
    parsed, err = _validate_call(calls[0], "configure_service")
    if err:
        failures.append(err)
    elif parsed is not None:
        if not isinstance(parsed.get("service"), str) or not parsed["service"]:
            failures.append("argument 'service' must be a non-empty string")
        if type(parsed.get("port")) is not int:
            failures.append(f"argument 'port' must be an int, got {type(parsed.get('port')).__name__}")
        if type(parsed.get("dry_run")) is not bool:
            failures.append(f"argument 'dry_run' must be a bool, got {type(parsed.get('dry_run')).__name__}")
        tags = parsed.get("tags")
        if not isinstance(tags, list) or not tags or not all(isinstance(t, str) for t in tags):
            failures.append("argument 'tags' must be a non-empty string array")
        limits = parsed.get("limits")
        if (
            not isinstance(limits, dict)
            or type(limits.get("retries")) is not int
            or not isinstance(limits.get("mode"), str)
        ):
            failures.append("argument 'limits' must be an object with int 'retries' and string 'mode'")
    return {"passed": not failures, "calls": len(calls), "failures": failures}


def _check_multi_turn_roundtrip(url: str, model: str, stream: bool, cfg: ToolCallConfig) -> dict:
    user_msg = {
        "role": "user",
        "content": "Call read_file with path='deploy_manifest.txt' and report the CONFIG_TOKEN.",
    }
    t1 = chat_request(
        url,
        model,
        {"messages": [user_msg], "tools": FS_TOOLS, "temperature": 0.0, "max_tokens": cfg.max_tokens},
        cfg.timeout_s,
        stream=stream,
    )
    failures: list[str] = []
    if not t1.get("ok"):
        return {"passed": False, "failures": [f"turn1 failed: {t1.get('error')}"]}
    if leaked := find_leaked_tokens(t1.get("content", "")):
        failures.append(f"turn1 leaked control tokens: {leaked}")
    calls = t1.get("tool_calls") or []
    if t1.get("finish_reason") != "tool_calls" or not calls:
        failures.append(f"turn1 expected tool_calls, got {t1.get('finish_reason')!r}")
        return {"passed": False, "failures": failures}
    _, err = _validate_call(calls[0], "read_file")
    if err:
        failures.append(f"turn1 {err}")
        return {"passed": False, "failures": failures}
    marker = "READY-7331"
    t2 = chat_request(
        url,
        model,
        {
            "messages": [
                user_msg,
                {"role": "assistant", "content": None, "tool_calls": calls},
                {"role": "tool", "tool_call_id": calls[0]["id"], "content": f"CONFIG_TOKEN={marker}"},
            ],
            "tools": FS_TOOLS,
            "temperature": 0.0,
            "max_tokens": cfg.max_tokens,
        },
        cfg.timeout_s,
        stream=stream,
    )
    if not t2.get("ok"):
        failures.append(f"turn2 failed: {t2.get('error')}")
    else:
        if leaked := find_leaked_tokens(t2.get("content", "")):
            failures.append(f"turn2 leaked control tokens: {leaked}")
        if t2.get("finish_reason") not in ("stop", "length"):
            failures.append(f"turn2 expected stop/length, got {t2.get('finish_reason')!r}")
        content = (t2.get("content") or "").strip()
        if not content:
            failures.append("turn2 returned empty content")
        elif marker not in content and "7331" not in content:
            failures.append(f"turn2 reply did not reference tool output marker {marker!r}")
    return {"passed": not failures, "failures": failures}


def _check_parallel_roundtrip(url: str, model: str, stream: bool, cfg: ToolCallConfig) -> dict:
    user_msg = {
        "role": "user",
        "content": (
            "In a single turn, call BOTH list_dir(path='.') AND read_file(path='README.md'), then report both tokens."
        ),
    }
    t1 = chat_request(
        url,
        model,
        {"messages": [user_msg], "tools": FS_TOOLS, "temperature": 0.0, "max_tokens": cfg.max_tokens},
        cfg.timeout_s,
        stream=stream,
    )
    failures: list[str] = []
    if not t1.get("ok"):
        return {"passed": False, "parallel_calls": 0, "failures": [f"turn1 failed: {t1.get('error')}"]}
    if leaked := find_leaked_tokens(t1.get("content", "")):
        failures.append(f"turn1 leaked control tokens: {leaked}")
    calls = t1.get("tool_calls") or []
    valid = 0
    ids: list[str] = []
    for tc in calls:
        _, err = _validate_call(tc)
        if err:
            failures.append(err)
        else:
            valid += 1
            ids.append(tc["id"])
    if len(ids) != len(set(ids)):
        failures.append("parallel tool calls reused duplicate tool_call_id")
    if cfg.require_parallel_tools and valid < 2:
        failures.append(f"parallel prompt emitted {valid} valid calls (need >= 2)")
    if valid >= 1 and not failures:
        markers = [f"RESULT-{9101 + i}" for i in range(len(calls))]
        tool_msgs = [
            {"role": "tool", "tool_call_id": tc["id"], "content": f"OUT_{i}={markers[i]}"} for i, tc in enumerate(calls)
        ]
        t2 = chat_request(
            url,
            model,
            {
                "messages": [user_msg, {"role": "assistant", "content": None, "tool_calls": calls}, *tool_msgs],
                "tools": FS_TOOLS,
                "temperature": 0.0,
                "max_tokens": cfg.max_tokens,
            },
            cfg.timeout_s,
            stream=stream,
        )
        if not t2.get("ok"):
            failures.append(f"parallel turn2 failed: {t2.get('error')}")
        else:
            if leaked := find_leaked_tokens(t2.get("content", "")):
                failures.append(f"parallel turn2 leaked control tokens: {leaked}")
            text = (t2.get("content") or "").strip()
            if not text:
                failures.append("parallel turn2 returned empty content")
            else:
                for m in markers[:2]:
                    code = m.split("-", 1)[1]
                    if m not in text and code not in text:
                        failures.append(f"parallel turn2 did not reference tool output {m!r}")
    return {"passed": not failures, "parallel_calls": valid, "failures": failures}


def _check_multiline_patch(url: str, model: str, stream: bool, cfg: ToolCallConfig) -> dict:
    prompt = (
        "Call apply_patch with path='parser.py' and a multiline patch containing double quotes, "
        'a newline, and a backslash regex pattern like re.compile(r"\\d+\\n").'
    )
    res = chat_request(
        url,
        model,
        {
            "messages": [{"role": "user", "content": prompt}],
            "tools": [PATCH_TOOL],
            "temperature": 0.0,
            "max_tokens": cfg.max_tokens,
        },
        cfg.timeout_s,
        stream=stream,
    )
    failures: list[str] = []
    if not res.get("ok"):
        return {"passed": False, "failures": [f"request failed: {res.get('error')}"]}
    if leaked := find_leaked_tokens(res.get("content", "")):
        failures.append(f"leaked control tokens: {leaked}")
    calls = res.get("tool_calls") or []
    if res.get("finish_reason") != "tool_calls" or not calls:
        failures.append(f"expected tool_calls, got {res.get('finish_reason')!r}")
        return {"passed": False, "failures": failures}
    parsed, err = _validate_call(calls[0], "apply_patch")
    if err:
        failures.append(err)
    elif parsed is not None:
        patch = parsed.get("patch")
        if not isinstance(patch, str):
            failures.append("argument 'patch' must be a string")
        else:
            if "\n" not in patch:
                failures.append("argument 'patch' missing multiline newline character")
            if '"' not in patch:
                failures.append("argument 'patch' missing double quote character")
            if "\\" not in patch:
                failures.append("argument 'patch' missing backslash character")
    return {"passed": not failures, "failures": failures}


def _check_tool_choice_and_plain(url: str, model: str, stream: bool, cfg: ToolCallConfig) -> dict:
    failures: list[str] = []
    auto_res = chat_request(
        url,
        model,
        {
            "messages": [{"role": "user", "content": "Call read_file with path='README.md'."}],
            "tools": FS_TOOLS,
            "tool_choice": "auto",
            "temperature": 0.0,
            "max_tokens": cfg.max_tokens,
        },
        cfg.timeout_s,
        stream=stream,
    )
    if not auto_res.get("ok") or auto_res.get("finish_reason") != "tool_calls" or not auto_res.get("tool_calls"):
        failures.append(f"tool_choice=auto failed: finish={auto_res.get('finish_reason')} err={auto_res.get('error')}")
    elif leaked := find_leaked_tokens(auto_res.get("content", "")):
        failures.append(f"tool_choice=auto leaked tokens: {leaked}")

    req_res = chat_request(
        url,
        model,
        {
            "messages": [{"role": "user", "content": "Inspect the repository root directory."}],
            "tools": FS_TOOLS,
            "tool_choice": "required",
            "temperature": 0.0,
            "max_tokens": cfg.max_tokens,
        },
        cfg.timeout_s,
        stream=stream,
    )
    if not req_res.get("ok") or req_res.get("finish_reason") != "tool_calls" or not req_res.get("tool_calls"):
        failures.append(
            f"tool_choice=required failed: finish={req_res.get('finish_reason')} err={req_res.get('error')}"
        )
    else:
        _, err = _validate_call(req_res["tool_calls"][0])
        if err:
            failures.append(f"tool_choice=required {err}")

    none_res = chat_request(
        url,
        model,
        {
            "messages": [{"role": "user", "content": "Reply with one sentence saying hello."}],
            "tools": FS_TOOLS,
            "tool_choice": "none",
            "temperature": 0.0,
            "max_tokens": min(cfg.max_tokens, 256),
        },
        cfg.timeout_s,
        stream=stream,
    )
    if not none_res.get("ok"):
        failures.append(f"tool_choice=none failed: {none_res.get('error')}")
    else:
        if none_res.get("tool_calls") or none_res.get("finish_reason") == "tool_calls":
            failures.append("tool_choice=none emitted spurious tool_calls")
        if not (none_res.get("content") or "").strip():
            failures.append("tool_choice=none returned empty content")
        if leaked := find_leaked_tokens(none_res.get("content", "")):
            failures.append(f"tool_choice=none leaked tokens: {leaked}")

    plain_res = chat_request(
        url,
        model,
        {
            "messages": [{"role": "user", "content": "What is 17*23? Answer briefly."}],
            "temperature": 0.0,
            "max_tokens": min(cfg.max_tokens, 256),
        },
        cfg.timeout_s,
        stream=stream,
    )
    if not plain_res.get("ok"):
        failures.append(f"plain_chat failed: {plain_res.get('error')}")
    else:
        if plain_res.get("tool_calls") or plain_res.get("finish_reason") == "tool_calls":
            failures.append("plain_chat emitted spurious tool_calls")
        if not (plain_res.get("content") or "").strip():
            failures.append("plain_chat returned empty content")
        if leaked := find_leaked_tokens(plain_res.get("content", "")):
            failures.append(f"plain_chat leaked tokens: {leaked}")
    return {"passed": not failures, "failures": failures}


def run_tool_call_check(url: str, model: str, cfg: ToolCallConfig | None = None) -> dict:
    """Run the OpenAI tool-calling readiness matrix (stream=False and stream=True) plus optional OpenCode smoke."""
    cfg = cfg or ToolCallConfig()
    t0 = time.perf_counter()
    matrix: dict[str, dict] = {}
    failures: list[str] = []
    for stream in cfg.stream_modes:
        mode = "stream" if stream else "non_stream"
        cases = {
            "typed_single": _check_typed_single(url, model, stream, cfg),
            "multi_turn_roundtrip": _check_multi_turn_roundtrip(url, model, stream, cfg),
            "parallel_roundtrip": _check_parallel_roundtrip(url, model, stream, cfg),
            "multiline_patch": _check_multiline_patch(url, model, stream, cfg),
        }
        if cfg.check_tool_choice:
            cases["tool_choice_and_plain"] = _check_tool_choice_and_plain(url, model, stream, cfg)
        matrix[mode] = cases
        for case_name, res in cases.items():
            for err in res.get("failures") or ():
                failures.append(f"{mode}.{case_name}: {err}")

    opencode_res: dict = {"ran": False, "status": "skipped", "tasks": [], "failures": []}
    if cfg.with_opencode and not cfg.mock:
        opencode_res = opencode_check(url, model, cfg.timeout_s)
        if opencode_res.get("status") == "failed":
            failures.extend(opencode_res.get("failures") or ["opencode smoke failed"])
        elif cfg.require_opencode and opencode_res.get("status") != "passed":
            failures.append(f"opencode required but status={opencode_res.get('status')!r}")

    total_cases = sum(len(cases) for cases in matrix.values())
    passed_cases = sum(1 for cases in matrix.values() for res in cases.values() if res.get("passed"))
    return {
        "check": "tool_call",
        "passed": not failures,
        "duration_s": round(time.perf_counter() - t0, 3),
        "cases_passed": passed_cases,
        "cases_total": total_cases,
        "matrix": matrix,
        "opencode": opencode_res,
        "failures": failures,
        "warnings": [],
    }
