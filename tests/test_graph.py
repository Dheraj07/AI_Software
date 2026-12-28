import importlib.util
import unittest

HAS_GRAPH = all(importlib.util.find_spec(name) is not None
                for name in ("langgraph", "langchain_core", "langchain_ollama"))


@unittest.skipUnless(HAS_GRAPH, "LangGraph/LangChain dependencies unavailable")
class GraphTests(unittest.IsolatedAsyncioTestCase):
    async def test_all_steps_then_test_review(self):
        from langchain_core.messages import AIMessage
        from langgraph.checkpoint.memory import MemorySaver
        from agent.langgraph_agent import build_graph

        calls = []
        snap = {"head":"h","branch":"main","tree":"tree","paths":["workspace/a.py"],
                "diff":"+change","clean":True,"eligible":True,"token":"token"}

        class FakeModel:
            def bind_tools(self, tools):
                return self

            async def ainvoke(self, messages):
                content = messages[-1].content
                if "Return a numbered plan" in content:
                    return AIMessage(content="1. Inspect\n2. Implement\n3. Verify")
                if "Review the current changes" in content:
                    calls.append("review")
                    return AIMessage(content="VERDICT: PASS")
                calls.append("step")
                return AIMessage(content="Done")

        class Tool:
            def __init__(self, name, result):
                self.name, self.result = name, result

            async def ainvoke(self, args):
                calls.append(self.name)
                return self.result

        graph = build_graph([Tool("git_snapshot", snap), Tool("run_tests", {"status":"completed","returncode":0}),
                             Tool("git_status", "clean")], MemorySaver(), llm=FakeModel())
        result = await graph.ainvoke({"task":"task","messages":[],"retry_count":0,"max_retries":3,
                    "review_attempts":0,"tool_rounds":0,"max_tool_rounds":60,"test_target":".",
                    "commit_requested":False}, {"configurable":{"thread_id":"test"}})
        self.assertEqual(calls.count("step"), 3)
        self.assertLess(calls.index("run_tests"), calls.index("review"))
        self.assertTrue(result["scope_valid"])
        self.assertIn("Verified", result["report"])
