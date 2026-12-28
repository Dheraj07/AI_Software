from pathlib import Path
from unittest import TestCase, mock
from mcp_server.sandbox import run_sandbox, sandbox_command


class SandboxTests(TestCase):
    def test_command_restrictions(self):
        command = sandbox_command(Path("/tmp/workspace"), "test:local", "test", ["python", "-c", "print(1)"])
        for flag in ("--network=none", "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges", "--pull=never"):
            self.assertIn(flag, command)
        self.assertIn("type=bind,source=/tmp/workspace,target=/workspace,readonly", command)

    @mock.patch("mcp_server.sandbox.shutil.which", return_value=None)
    @mock.patch("mcp_server.sandbox.subprocess.Popen")
    def test_no_host_fallback(self, popen, which):
        self.assertEqual(run_sandbox(Path("."), ["python", "-c", "print(1)"], 1)["status"], "unavailable")
        popen.assert_not_called()
