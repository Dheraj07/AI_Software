import asyncio
from pathlib import Path
from server_compat import MCPServer
from sandbox import run_sandbox

WORKSPACE = Path(__file__).resolve().parent.parent / "workspace"
server = MCPServer(name="execution-server", description="Isolated workspace execution and testing.")


@server.tool()
async def run_python(code: str) -> dict:
    """Run Python in the read-only, network-isolated workspace container."""
    return await asyncio.to_thread(run_sandbox, WORKSPACE, ["python", "-c", code], 30)


@server.tool()
async def run_tests(target: str = ".") -> dict:
    """Run pytest in the isolated workspace against a relative file or directory."""
    path = (WORKSPACE / target).resolve()
    if not path.is_relative_to(WORKSPACE.resolve()) or not path.exists():
        return {"status": "invalid_target", "returncode": None, "stderr": "Test target must exist inside workspace"}
    relative = path.relative_to(WORKSPACE.resolve()).as_posix()
    return await asyncio.to_thread(run_sandbox, WORKSPACE,
                                   ["python", "-m", "pytest", "-q", "--", "./" + relative], 90)


if __name__ == "__main__":
    asyncio.run(server.run_stdio_async())
