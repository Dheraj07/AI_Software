"""Git snapshots and exact-tree commits. No model-controlled shell commands."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile


class GitSafety:
    def __init__(self, root: Path):
        self.root = root.resolve()

    def git(self, *args, index=None, input_data=None):
        # Avoid inheriting an alternate Git repository/index from the caller.
        env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
        if index is not None:
            env["GIT_INDEX_FILE"] = str(index)
        result = subprocess.run(
            ["git", "-c", "core.hooksPath=/dev/null", *args],
            cwd=self.root, env=env, input=input_data, capture_output=True, timeout=30,
        )
        if result.returncode:
            raise RuntimeError(result.stderr.decode("utf-8", "replace").strip() or "Git command failed")
        return result.stdout

    def status(self):
        raw = self.git("status", "--porcelain=v1", "-z", "--no-renames", "--untracked-files=all")
        return [(os.fsdecode(line[:2]), os.fsdecode(line[3:]))
                for line in raw.split(b"\0") if line]

    def snapshot(self):
        head = self.git("rev-parse", "HEAD").strip().decode()
        branch = self.git("symbolic-ref", "HEAD").strip().decode()
        entries = self.status()
        paths = sorted(path for _, path in entries)
        eligible = all(
            path.startswith("workspace/") and (status == "??" or status[0] == " ")
            for status, path in entries
        )
        with tempfile.TemporaryDirectory(prefix="agent-index-") as tmp:
            index = Path(tmp) / "index"
            self.git("read-tree", head, index=index)
            if (self.root / "workspace").exists() or any(p.startswith("workspace/") for p in paths):
                self.git("add", "-A", "--", "workspace", index=index)
            tree = self.git("write-tree", index=index).strip().decode()
            diff = self.git("diff", "--cached", "--binary", "--full-index",
                            "--no-ext-diff", "--no-textconv", head, index=index)
        token = hashlib.sha256(json.dumps([head, branch, tree, entries], ensure_ascii=True).encode()).hexdigest()
        return {"head": head, "branch": branch, "tree": tree, "paths": paths,
                "clean": not entries, "eligible": eligible, "token": token,
                "diff": diff.decode("utf-8", "replace"), "status": entries}

    def commit_approved(self, token: str, message: str):
        if not token or not message.strip():
            raise ValueError("Approval token and commit message required")
        snap = self.snapshot()
        if not snap["eligible"] or not snap["paths"] or snap["token"] != token:
            raise RuntimeError("Workspace or Git index changed after approval")
        # Stage only the approved workspace. A concurrent content change is
        # detected by comparing the resulting exact tree, not just file names.
        self.git("add", "-A", "--", "workspace")
        tree = self.git("write-tree").strip().decode()
        if tree != snap["tree"]:
            raise RuntimeError("Staged content differs from approval; inspect Git index manually")
        # Commit the immutable approved tree; update branch with compare-and-swap.
        # This avoids committing a different index even if it changes concurrently.
        commit = self.git("commit-tree", tree, "-p", snap["head"],
                          input_data=(message.strip() + "\n").encode()).strip().decode()
        if self.git("symbolic-ref", "HEAD").strip().decode() != snap["branch"]:
            raise RuntimeError("Branch changed; inspect Git index manually")
        self.git("update-ref", snap["branch"], commit, snap["head"])
        return {"status": "committed", "commit": commit, "tree": tree}
