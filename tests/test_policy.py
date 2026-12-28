import unittest
from agent import policy


class PolicyTests(unittest.TestCase):
    def test_final_plan_step_executes(self):
        state = {"plan": ["inspect", "implement", "verify"], "current_step": 0}
        for expected in (1, 2):
            state.update(policy.advance(state))
            self.assertEqual(state["current_step"], expected)
            self.assertEqual(policy.advance_router(state), "agent")
        state.update(policy.advance(state))
        self.assertEqual(policy.advance_router(state), "test")

    def test_repair_retests_without_advancing(self):
        state = {"repairing": "review", "current_step": 3, "plan": ["one", "two", "three"]}
        state.update(policy.advance(state))
        self.assertEqual(state["repairing"], "")
        self.assertEqual(state["current_step"], 3)
        self.assertEqual(policy.advance_router(state), "test")

    def test_retries_bounded(self):
        state = {"retry_count": 3, "review_attempts": 3, "max_retries": 3}
        self.assertEqual(policy.test_router(state), "final")
        self.assertEqual(policy.review_router(state), "final")

    def test_structured_test_result(self):
        self.assertFalse(policy.test_passed({"status":"completed","returncode":1,"stdout":"TEST STATUS: PASSED"}))
        self.assertFalse(policy.test_passed({"status":"completed","returncode":False}))
        self.assertTrue(policy.test_passed('{"result":{"status":"completed","returncode":0}}'))
        self.assertFalse(policy.test_passed("TEST STATUS: PASSED"))

    def test_ambiguous_review_fails(self):
        self.assertTrue(policy.review_passed("VERDICT: PASS\nNo findings."))
        self.assertFalse(policy.review_passed("VERDICT: PASS\nVERDICT: NEEDS_CHANGES"))

    def test_commit_requires_every_gate(self):
        state = {"commit_requested":True,"test_passed":True,"review_passed":True,"scope_valid":True,
                 "baseline":{"clean":True},"snapshot":{"eligible":True,"paths":["workspace/a"],"token":"t"},
                 "tested_token":"t","reviewed_token":"t"}
        self.assertEqual(policy.route_after_scope(state), "approval")
        for key in ("commit_requested","test_passed","review_passed","scope_valid","tested_token","reviewed_token"):
            self.assertEqual(policy.route_after_scope({**state,key:False}), "final", key)
        self.assertEqual(policy.route_after_scope({**state,"baseline":{"clean":False}}), "final")


if __name__ == "__main__":
    unittest.main()
