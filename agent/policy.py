"""Deterministic workflow decisions, separate from the LLM."""
import ast
import json
import re


def unpack(raw):
    """Decode a structured MCP result or its JSON/text representation."""
    for _ in range(4):
        if isinstance(raw, dict):
            if set(raw) == {"result"}:
                raw = raw["result"]
                continue
            return raw
        if not isinstance(raw, str):
            break
        try:
            raw = json.loads(raw)
        except (ValueError, TypeError):
            try:
                raw = ast.literal_eval(raw)
            except (ValueError, SyntaxError):
                break
    raise ValueError("Expected structured MCP result")


def parse_plan(text):
    steps = [
        match.group(1).strip()
        for line in str(text).splitlines()
        if (match := re.match(r"^\s*\d+[.)]\s+(.+)$", line))
    ]
    return steps[:8] or ["Inspect and implement the requested change"]


def advance(state):
    if state.get("repairing"):
        return {"repairing": "", "step_completed": True}
    next_step = state["current_step"] + 1
    return {"current_step": next_step,
            "step_completed": next_step >= len(state["plan"])}


def advance_router(state):
    return "test" if state["step_completed"] else "agent"


def test_passed(result):
    try:
        data = unpack(result)
        return data.get("status") == "completed" and type(data.get("returncode")) is int and data["returncode"] == 0
    except ValueError:
        return False


def test_router(state):
    if state.get("test_passed"):
        return "review"
    return "repair" if state["retry_count"] < state["max_retries"] else "final"


def review_router(state):
    if state.get("review_passed"):
        return "validate_scope"
    return "repair" if state["review_attempts"] < state["max_retries"] else "final"


def review_passed(text):
    verdicts = re.findall(r"(?im)^\s*VERDICT:\s*(PASS|NEEDS_CHANGES)\s*$", str(text))
    return len(verdicts) == 1 and verdicts[0].upper() == "PASS"


def route_after_scope(state):
    return "approval" if (
        state.get("commit_requested")
        and state.get("test_passed")
        and state.get("review_passed")
        and state.get("scope_valid")
        and state.get("baseline", {}).get("clean") is True
        and state.get("snapshot", {}).get("eligible") is True
        and state.get("snapshot", {}).get("paths")
        and state.get("tested_token") == state["snapshot"].get("token")
        and state.get("reviewed_token") == state["snapshot"].get("token")
    ) else "final"
