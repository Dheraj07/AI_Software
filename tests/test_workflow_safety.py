"""Deterministic regression tests; no Ollama or MCP process required."""
import ast
import asyncio
import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch, AsyncMock
from types import SimpleNamespace

from agent.workflow_safety import (
    normalize_tool_arguments, tool_failed, tests_passed, review_passed,
    review_file_paths, tool_limit_reason,
)

ROOT = Path(__file__).resolve().parents[1]


def load_functions(path, names, namespace):
    """Load actual pure functions / server handlers without optional runtime dependencies."""
    tree = ast.parse(path.read_text())
    nodes = [node for node in ast.walk(tree)
             if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in names]
    for node in nodes:
        node.decorator_list = []
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


class PolicyTests(unittest.TestCase):
    def test_json_normalization(self):
        for content in ([], {}, {"name": "日本語"}, [1, 2]):
            original = {"file_path": "task_manager/tasks.json", "content": content}
            result = normalize_tool_arguments("write_file", original)
            self.assertEqual(json.loads(result["content"]), content)
            self.assertEqual(original["content"], content)
            self.assertEqual(result["content"], json.dumps(content, indent=4, ensure_ascii=False))
        self.assertEqual(normalize_tool_arguments("write_file", {"content": "[]"}), {"content": "[]"})
        self.assertEqual(normalize_tool_arguments("other", {"content": []}), {"content": []})

    def test_test_output_not_substring(self):
        self.assertTrue(tests_passed({"result": "STDOUT:\npassed\nEXIT CODE: 0\nTEST STATUS: PASSED"}))
        self.assertFalse(tests_passed("TEST STATUS: PASSED\nEXIT CODE: 1\nTEST STATUS: FAILED"))
        self.assertFalse(tests_passed("EXIT CODE: 5\nTEST STATUS: PASSED"))
        self.assertFalse(tests_passed("ERROR: timeout"))

    def test_tool_failure_detection_and_bounds(self):
        self.assertTrue(tool_failed("write_file", "ERROR: ValidationError"))
        self.assertTrue(tool_failed("run_python", {"result": "EXIT CODE: 1"}))
        self.assertTrue(tool_failed("run_tests", {"result": "ERROR: timeout"}))
        self.assertFalse(tool_failed("read_file", {"result": "ERROR: literal file content"}))
        self.assertFalse(tool_limit_reason(2, 10))
        self.assertTrue(tool_limit_reason(3, 10))
        self.assertTrue(tool_limit_reason(0, 60))

    def test_review_verdict_is_unambiguous(self):
        self.assertTrue(review_passed("VERDICT: PASS\nFINDINGS:\n- None"))
        self.assertFalse(review_passed("probably PASS"))
        self.assertFalse(review_passed("VERDICT: PASS\nVERDICT: NEEDS_CHANGES"))

    def test_discovery_includes_new_project_and_related_tests(self):
        paths, deleted = review_file_paths({
            "changed": ["workspace/task_manager/tasks.json", "workspace/task_manager/old.py"],
            "deleted": ["workspace/task_manager/old.py"],
            "files": ["workspace/task_manager/tasks.json", "workspace/task_manager/task_manager.py",
                      "workspace/task_manager/tests/test_task_manager.py",
                      "workspace/calculator/utils.py", "workspace/task_manager/__pycache__/a.pyc"],
        }, ["workspace/task_manager/task_manager.py"])
        self.assertEqual(paths, ["task_manager/task_manager.py", "task_manager/tasks.json",
                                 "task_manager/tests/test_task_manager.py"])
        self.assertEqual(deleted, ["task_manager/old.py"])

    def test_read_only_discovery(self):
        self.assertEqual(review_file_paths({
            "changed": [], "deleted": [], "files": ["workspace/other/main.py", "workspace/other/test_main.py"]
        }, ["other/main.py"])[0], ["other/main.py", "other/test_main.py"])


class RoutingTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.ns = load_functions(ROOT / "agent/langgraph_agent.py",
            {"should_continue", "test_router", "verify_router", "advance_router", "after_tools",
             "advance_step_node", "review_router", "route_after_scope", "dynamic_tool_node",
             "unresolved_tool_node", "test_node"},
            {"AgentState": dict, "asyncio": asyncio, "normalize_tool_arguments": normalize_tool_arguments,
             "tool_failed": tool_failed, "tool_limit_reason": tool_limit_reason,
             "tests_passed": tests_passed, "HumanMessage": SimpleNamespace, "ToolMessage": SimpleNamespace,
             "agent_tool_names": {"write_file", "read_file", "run_python"}})

    async def test_final_plan_step_is_executed(self):
        state = {"plan": ["first", "last"], "current_step": 0}
        state.update(await self.ns["advance_step_node"](state))
        self.assertEqual(self.ns["advance_router"](state), "agent")
        self.assertEqual(self.ns["verify_router"](state), "advance_step")
        state.update(await self.ns["advance_step_node"](state))
        self.assertEqual(self.ns["advance_router"](state), "test")
        self.assertEqual(self.ns["verify_router"](state), "test")

    async def test_failed_review_never_advances_or_approves(self):
        state = {"step_completed": True, "review_passed": False, "test_passed": True,
                 "review_attempts": 1, "max_retries": 3, "commit_requested": True, "ran_tests": True}
        self.assertEqual(self.ns["review_router"](state), "repair")
        self.assertEqual(self.ns["verify_router"](state), "test")
        self.assertEqual(self.ns["route_after_scope"](state), "final")
        state["review_attempts"] = 3
        self.assertEqual(self.ns["review_router"](state), "final")
        state["review_passed"] = True
        self.assertEqual(self.ns["review_router"](state), "validate_scope")

    async def test_normalization_before_invocation_and_failed_tool_limit(self):
        write = AsyncMock(return_value={"result": "Successfully wrote"})
        git = AsyncMock()
        self.ns["tool_map"] = {"write_file": SimpleNamespace(ainvoke=write),
                               "git_commit": SimpleNamespace(ainvoke=git)}
        state = {"messages": [SimpleNamespace(tool_calls=[
            {"name": "write_file", "args": {"file_path": "tasks.json", "content": []}, "id": "1"}])]}
        update = await self.ns["dynamic_tool_node"](state)
        write.assert_awaited_once_with({"file_path": "tasks.json", "content": "[]"})
        self.assertEqual(update["review_paths"], ["tasks.json"])
        state["messages"] = [SimpleNamespace(tool_calls=[{"name": "git_commit", "args": {}, "id": "2"}])]
        for _ in range(3):
            state.update({k: v for k, v in (await self.ns["dynamic_tool_node"](state)).items() if k != "messages"})
        git.assert_not_awaited()
        self.assertEqual(self.ns["after_tools"](state), "final")

    async def test_model_cannot_skip_failed_tool(self):
        state = {"tool_failure_rounds": 2, "messages": [SimpleNamespace(tool_calls=[])]}
        self.assertEqual(self.ns["should_continue"](state), "retry_tools")
        state.update(await self.ns["unresolved_tool_node"](state))
        self.assertEqual(self.ns["after_tools"](state), "final")

    async def test_failed_test_retries_and_actual_status(self):
        state = {"retry_count": 2, "max_retries": 3}
        tool = SimpleNamespace(ainvoke=AsyncMock(return_value={"result": "EXIT CODE: 1\nTEST STATUS: FAILED"}))
        state.update(await self.ns["test_node"](state, tool))
        self.assertEqual(self.ns["test_router"](state), "failed")
        self.assertFalse(state["review_passed"])


class ReviewEvidenceTests(unittest.IsolatedAsyncioTestCase):
    async def test_review_reads_untracked_project_not_calculator(self):
        from agent.workflow_safety import MAX_REVIEW_FILES, MAX_REVIEW_CHARS, unwrap_result
        def tool(result):
            return SimpleNamespace(ainvoke=AsyncMock(return_value=result))
        status = "?? workspace/task_manager/tasks.json\nEXIT CODE: 0"
        inventory = json.dumps({
            "changed": ["workspace/task_manager/tasks.json"],
            "deleted": [],
            "files": ["workspace/task_manager/tasks.json",
                      "workspace/task_manager/test_tasks.py", "workspace/calculator/utils.py"],
        })
        reader = tool({"result": "[]"})
        llm = tool(SimpleNamespace(content="VERDICT: PASS\nFINDINGS:\n- None"))
        ns = load_functions(ROOT / "agent/langgraph_agent.py", {"review_node", "git_command_succeeded"},
            {"AgentState": dict, "HumanMessage": SimpleNamespace, "asyncio": asyncio, "json": json,
             "unwrap_git_result": unwrap_result, "review_file_paths": review_file_paths,
             "MAX_REVIEW_FILES": MAX_REVIEW_FILES, "MAX_REVIEW_CHARS": MAX_REVIEW_CHARS,
             "review_passed": review_passed, "llm": llm,
             "tool_map": {"git_status": tool(status), "git_diff": tool("EXIT CODE: 0"),
                          "git_diff_cached": tool("EXIT CODE: 0"),
                          "git_review_files": tool(inventory), "read_file": reader}})
        result = await ns["review_node"]({"messages": [SimpleNamespace(content="Inspect task manager")],
                                        "test_output": "actual output", "test_passed": True})
        self.assertTrue(result["review_passed"], result.get("review_feedback"))
        self.assertEqual([call.args[0]["file_path"] for call in reader.ainvoke.await_args_list],
                         ["task_manager/tasks.json", "task_manager/test_tasks.py"])
        prompt = llm.ainvoke.await_args.args[0][0].content
        self.assertIn("CURRENT FILE: workspace/task_manager/tasks.json", prompt)
        self.assertNotIn("CURRENT FILE: workspace/calculator", prompt)
        reader.ainvoke.return_value = "ERROR: permission denied"
        result = await ns["review_node"]({"messages": [], "test_passed": True})
        self.assertFalse(result["review_passed"])


@unittest.skipUnless(all(importlib.util.find_spec(n) for n in
                         ("langgraph", "langchain_ollama", "aiosqlite", "mcp")),
                     "Requires the repository's pinned LangGraph/MCP dependencies")
class LiveGraphTests(unittest.IsolatedAsyncioTestCase):
    async def test_checkpointed_graph_repairs_review_and_retests(self):
        from agent import langgraph_agent as mod
        from langchain_core.messages import AIMessage, HumanMessage
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

        class FakeLLM:
            def __init__(self):
                self.reviews = 0
                self.calls = 0
            def bind_tools(self, tools):
                return SimpleNamespace(ainvoke=self.agent)
            async def agent(self, messages):
                self.calls += 1
                if self.calls == 1:
                    return AIMessage(content="", tool_calls=[{
                        "name": "write_file", "args": {"file_path": "task_manager/tasks.json", "content": []},
                        "id": "write-json"}])
                return AIMessage(content="Step completed")
            async def ainvoke(self, messages):
                if "HIGH-LEVEL execution plan" in messages[-1].content:
                    return AIMessage(content="1. Implement task manager\n2. Inspect the result")
                self.reviews += 1
                return AIMessage(content="VERDICT: NEEDS_CHANGES" if self.reviews == 1 else "VERDICT: PASS")

        def tool(name, result):
            return SimpleNamespace(name=name, ainvoke=AsyncMock(return_value=result))
        write = tool("write_file", {"result": "Successfully wrote"})
        tests = tool("run_tests", {"result": "EXIT CODE: 0\nTEST STATUS: PASSED"})
        tools = [write, tests, tool("git_status", "## stable\nEXIT CODE: 0"),
                 tool("git_diff", "EXIT CODE: 0"), tool("git_diff_cached", "EXIT CODE: 0"),
                 tool("git_review_files", json.dumps({"changed": ["workspace/task_manager/tasks.json"],
                      "deleted": [], "files": ["workspace/task_manager/tasks.json"]})),
                 tool("read_file", {"result": "[]"})]
        model = FakeLLM()
        with patch.object(mod, "llm", model):
            async with AsyncSqliteSaver.from_conn_string(":memory:") as saver:
                graph = mod.build_graph(tools, saver)
                config = {"configurable": {"thread_id": "regression"}, "recursion_limit": 100}
                result = await graph.ainvoke({
                    "messages": [HumanMessage(content="Create task manager")],
                    "plan": [], "current_step": 0, "step_completed": False, "ran_tests": False,
                    "test_passed": False, "review_passed": False, "retry_count": 0,
                    "max_retries": 3, "review_attempts": 0, "commit_requested": False,
                }, config)
                self.assertTrue(result["step_completed"])
                self.assertTrue(result["review_passed"], result.get("review_feedback"))
                self.assertEqual(tests.ainvoke.await_count, 2)
                write.ainvoke.assert_awaited_once_with({"file_path": "task_manager/tasks.json", "content": "[]"})
                snapshot = await graph.aget_state(config)
                self.assertTrue(snapshot.values["review_passed"])


class ServerTests(unittest.IsolatedAsyncioTestCase):
    async def test_git_inventory_real_untracked_and_deleted(self):
        import os
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def git(*args):
                subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)
            git("init")
            git("config", "user.name", "Test")
            git("config", "user.email", "test@example.com")
            (root / "workspace").mkdir()
            old = root / "workspace/old.py"
            old.write_text("old")
            git("add", ".")
            git("commit", "-m", "baseline")
            old.unlink()
            new = root / "workspace/task manager"
            new.mkdir()
            (new / "tasks.json").write_text("[]")
            (new / "test_new.py").write_text("def test_ok(): pass")
            ns = load_functions(ROOT / "mcp_server/git_server.py", {"git_review_files"},
                {"WORKSPACE": root, "json": json, "os": os, "subprocess": subprocess})
            evidence = json.loads(await ns["git_review_files"]())
            self.assertIn("workspace/task manager/tasks.json", evidence["changed"])
            self.assertIn("workspace/task manager/test_new.py", evidence["files"])
            self.assertEqual(evidence["deleted"], ["workspace/old.py"])

    async def test_execution_targets_workspace_and_rejects_escape(self):
        import sys
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "workspace/new_project").mkdir(parents=True)
            ns = load_functions(ROOT / "mcp_server/execution_server.py", {"run_tests"},
                {"WORKSPACE": root, "Path": Path, "sys": sys, "subprocess": subprocess})
            with patch.object(subprocess, "run", return_value=SimpleNamespace(stdout="test output", stderr="", returncode=0)) as run:
                self.assertTrue(tests_passed(await ns["run_tests"]()))
                self.assertEqual(run.call_args.args[0][-1], str(root / "workspace"))
                self.assertTrue(tests_passed(await ns["run_tests"]("new_project")))
                self.assertEqual(run.call_args.args[0][-1], str(root / "workspace/new_project"))
                self.assertFalse(tests_passed(await ns["run_tests"]("..")))
                self.assertEqual(run.call_count, 2)


if __name__ == "__main__":
    unittest.main()
