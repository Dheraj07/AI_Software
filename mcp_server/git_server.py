from pathlib import Path
import asyncio
from server_compat import MCPServer
from git_safety import GitSafety

server = MCPServer(name="git-server", description="Repository inspection and approval-bound commits.")
git = GitSafety(Path(__file__).resolve().parent.parent)


@server.tool()
async def git_status() -> str:
    """Show current repository status."""
    return (await asyncio.to_thread(git.git, "status", "--short", "--branch")).decode("utf-8", "replace")


@server.tool()
async def git_diff() -> str:
    """Show unstaged changes."""
    return (await asyncio.to_thread(git.git, "diff", "--no-ext-diff", "--no-textconv")).decode("utf-8", "replace")


@server.tool()
async def git_diff_cached() -> str:
    """Show staged changes."""
    return (await asyncio.to_thread(git.git, "diff", "--cached", "--no-ext-diff", "--no-textconv")).decode("utf-8", "replace")


@server.tool()
async def git_log() -> str:
    """Show recent commits."""
    return (await asyncio.to_thread(git.git, "log", "--oneline", "-10")).decode("utf-8", "replace")


@server.tool()
async def git_snapshot() -> dict:
    """Capture status, workspace content tree, and exact proposed diff without staging."""
    return await asyncio.to_thread(git.snapshot)


@server.tool()
async def git_commit_approved(token: str, message: str) -> dict:
    """Commit a workspace snapshot after the orchestrator verifies human approval."""
    return await asyncio.to_thread(git.commit_approved, token, message)


if __name__ == "__main__":
    asyncio.run(server.run_stdio_async())
