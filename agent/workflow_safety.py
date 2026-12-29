"""Deterministic safeguards shared by the LangGraph workflow."""
import ast
import json
import re
from pathlib import PurePosixPath

MAX_TOOL_FAILURE_ROUNDS = 3
MAX_TOOL_ROUNDS = 60
MAX_REVIEW_FILES = 40
MAX_REVIEW_CHARS = 100_000


def normalize_tool_arguments(name, args):
    arguments = dict(args)
    if name == "write_file":
        content = arguments.get("content")
        if isinstance(content, (list, dict)):
            arguments["content"] = json.dumps(
                content, indent=4, ensure_ascii=False
            )
    return arguments


def unwrap_result(raw):
    if isinstance(raw, str):
        try:
            parsed = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            return raw
        if isinstance(parsed, dict) and "result" in parsed:
            return str(parsed["result"])
        return raw
    if isinstance(raw, dict) and "result" in raw:
        return str(raw["result"])
    return str(raw)


def tool_failed(name, result):
    value = unwrap_result(result).strip()
    return str(result).lstrip().startswith("ERROR:") or (
        name != "read_file" and (
            value.startswith("ERROR:") or
            (name == "run_python" and not value.endswith("EXIT CODE: 0"))
        )
    )


def tests_passed(result):
    return unwrap_result(result).rstrip().endswith(
        "EXIT CODE: 0\nTEST STATUS: PASSED"
    )


def review_passed(feedback):
    verdicts = re.findall(
        r"(?im)^\s*(?:\*\*)?\s*VERDICT:\s*(PASS|NEEDS_CHANGES)\s*(?:\*\*)?\s*$",
        feedback,
    )
    return len(verdicts) == 1 and verdicts[0].upper() == "PASS"


def workspace_path(path):
    if not isinstance(path, str):
        return None
    p = PurePosixPath(path)
    if p.is_absolute() or ".." in p.parts:
        return None
    parts = p.parts
    if parts and parts[0] == "workspace":
        parts = parts[1:]
    if not parts or any(part in {".git", "__pycache__", ".pytest_cache", ".venv"} for part in parts):
        return None
    return PurePosixPath(*parts).as_posix()


def review_file_paths(inventory, accessed):
    """Changed files (including untracked) plus related project source/tests.
    Deleted paths are returned separately as evidence, not read from disk.
    """
    changed = {workspace_path(p) for p in inventory["changed"]} - {None}
    deleted = {workspace_path(p) for p in inventory["deleted"]} - {None}
    touched = {workspace_path(p) for p in accessed} - {None}
    available = {workspace_path(p) for p in inventory["files"]} - {None}
    def text_file(p):
        return PurePosixPath(p).suffix.lower() in {
            ".py", ".json", ".toml", ".yaml", ".yml", ".ini", ".cfg",
            ".txt", ".md", ".js", ".ts", ".html", ".css", ".sql", ".sh",
        } or PurePosixPath(p).name in {"Makefile", "Dockerfile"}
    relevant = changed | touched
    roots = {p.split("/")[0] for p in relevant if "/" in p}
    related = {p for p in available if p.split("/")[0] in roots and text_file(p)}
    # Explicitly accessed ignored files are still eligible. Missing files
    # that were read/written earlier should fail evidence collection.
    candidates = relevant | related
    return sorted(candidates - deleted), sorted(deleted)


def tool_limit_reason(failed_rounds, total_rounds):
    if failed_rounds >= MAX_TOOL_FAILURE_ROUNDS:
        return f"Tool recovery stopped after {failed_rounds} failed rounds."
    if total_rounds >= MAX_TOOL_ROUNDS:
        return f"Tool execution stopped at the {MAX_TOOL_ROUNDS}-round limit."
    return ""
