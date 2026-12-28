from pathlib import Path
import subprocess
import tempfile
import unittest
from mcp_server.git_safety import GitSafety


class GitSafetyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.git = GitSafety(self.root)
        self.git.git("init", "-q")
        self.git.git("config", "user.email", "test@example.invalid")
        self.git.git("config", "user.name", "Test")
        (self.root / "workspace").mkdir()
        self.file = self.root / "workspace" / "a file.txt"
        self.file.write_text("baseline\n")
        self.git.git("add", ".")
        self.git.git("commit", "-qm", "baseline")

    def test_exact_commit_with_new_file(self):
        self.file.write_text("modified\n")
        (self.root / "workspace" / "new.txt").write_text("new\n")
        snap = self.git.snapshot()
        self.assertTrue(snap["eligible"])
        self.assertIn("new.txt", snap["diff"])
        self.assertEqual(self.git.git("diff", "--cached"), b"")
        result = self.git.commit_approved(snap["token"], "approved")
        self.assertEqual(result["tree"], snap["tree"])
        self.assertEqual(self.git.git("status", "--porcelain"), b"")

    def test_changed_content_rejected(self):
        self.file.write_text("approved\n")
        snap = self.git.snapshot()
        self.file.write_text("different\n")
        with self.assertRaises(RuntimeError):
            self.git.commit_approved(snap["token"], "approved")
        self.assertEqual(self.git.git("rev-parse", "HEAD").strip().decode(), snap["head"])

    def test_existing_staging_and_outside_changes_blocked(self):
        self.file.write_text("modified\n")
        self.git.git("add", "--", "workspace")
        self.assertFalse(self.git.snapshot()["eligible"])
        self.git.git("reset", "--mixed", "HEAD")
        (self.root / "other.txt").write_text("outside")
        self.assertFalse(self.git.snapshot()["eligible"])


if __name__ == "__main__":
    unittest.main()
