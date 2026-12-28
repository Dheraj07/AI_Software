"""Fail-closed Docker execution; never runs generated code on the host."""
import os
from pathlib import Path
import shutil
import subprocess
import threading
import uuid

OUTPUT_LIMIT = 65536


def sandbox_command(workspace: Path, image: str, name: str, args: list[str]):
    return [
        "docker", "run", "--rm", "--name", name, "--pull=never",
        "--network=none", "--read-only", "--cap-drop=ALL",
        "--security-opt=no-new-privileges", "--pids-limit=128",
        "--memory=512m", "--cpus=1", "--user=65534:65534",
        "--tmpfs=/tmp:rw,noexec,nosuid,nodev,size=64m",
        "--mount", f"type=bind,source={workspace.resolve()},target=/workspace,readonly",
        "--workdir=/workspace", "--env=PYTHONDONTWRITEBYTECODE=1",
        "--env=PYTEST_ADDOPTS=-p no:cacheprovider", "--log-driver=none",
        image, *args,
    ]


def run_sandbox(workspace: Path, args: list[str], timeout: int):
    if not shutil.which("docker"):
        return {"status": "unavailable", "returncode": None, "stderr": "Docker is required; no host execution fallback."}
    image = os.environ.get("AI_SOFTWARE_SANDBOX_IMAGE", "ai-software-sandbox:local")
    name = "ai-software-" + uuid.uuid4().hex
    buffers = [bytearray(), bytearray()]
    def drain(stream, buf):
        with stream:
            while chunk := stream.read(8192):
                remaining = OUTPUT_LIMIT - len(buf)
                if remaining > 0:
                    buf.extend(chunk[:remaining])

    try:
        with subprocess.Popen(sandbox_command(workspace, image, name, args),
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE) as process:
            threads = [threading.Thread(target=drain, args=(stream, buf), daemon=True)
                       for stream, buf in zip((process.stdout, process.stderr), buffers)]
            for thread in threads:
                thread.start()
            try:
                rc = process.wait(timeout=timeout)
                status = "completed" if rc not in (125, 126, 127) else "unavailable"
            except subprocess.TimeoutExpired:
                status, rc = "timeout", None
                process.kill()
                process.wait()
            for thread in threads:
                thread.join(timeout=2)
        return {"status": status, "returncode": rc,
                "stdout": buffers[0].decode("utf-8", "replace"),
                "stderr": buffers[1].decode("utf-8", "replace")}
    except OSError as exc:
        return {"status": "unavailable", "returncode": None, "stderr": str(exc)}
    finally:
        try:
            subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            pass
