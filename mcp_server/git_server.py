from pathlib import Path
import subprocess
import sys

from mcp.server.mcpserver import MCPServer


# ============================================================
# CONFIGURATION
# ============================================================

WORKSPACE = Path(__file__).resolve().parent.parent


# ============================================================
# MCP SERVER
# ============================================================

server = MCPServer(
    name="git-server",
    description="MCP server for interacting with the local Git repository.",
)


# ============================================================
# HELPER
# ============================================================


def run_git_command(*args: str) -> str:

    command = ["git", *args]

    print(
        f"Executing: {command}",
        file=sys.stderr,
        flush=True,
    )

    print(
        f"Git workspace: {WORKSPACE}",
        file=sys.stderr,
        flush=True,
    )

    try:
        result = subprocess.run(
            command,
            cwd=WORKSPACE,
            capture_output=True,
            text=True,
            timeout=30,
        )

        output = result.stdout or ""

        if result.stderr:
            output += f"\nSTDERR:\n{result.stderr}"

        output += f"\nEXIT CODE: {result.returncode}"

        if result.returncode != 0:
            print(
                f"Git command failed: {output}",
                file=sys.stderr,
                flush=True,
            )

        return output

    except subprocess.TimeoutExpired:
        raise RuntimeError(
            f"Git command timed out: {command}"
        )

    except Exception as exc:
        print(
            f"Git execution exception: {type(exc).__name__}: {exc}",
            file=sys.stderr,
            flush=True,
        )
        raise



# ============================================================
# GIT STATUS
# ============================================================

@server.tool()
async def git_status() -> str:
    """
    Show the current Git repository status.
    """

    print(
        "🔍 GIT STATUS",
        file=sys.stderr,
        flush=True,
    )

    return run_git_command(
        "status",
        "--short",
        "--branch",
    )


# ============================================================
# GIT DIFF
# ============================================================

@server.tool()
async def git_diff() -> str:
    """
    Show unstaged changes in the Git repository.
    """

    print(
        "🔍 GIT DIFF",
        file=sys.stderr,
        flush=True,
    )

    return run_git_command(
        "diff",
    )


# ============================================================
# STAGED GIT DIFF
# ============================================================

@server.tool()
async def git_diff_cached() -> str:
    """
    Show staged changes that would be included in a commit.
    """

    print(
        "🔍 GIT DIFF CACHED",
        file=sys.stderr,
        flush=True,
    )

    return run_git_command(
        "diff",
        "--cached",
    )

# ============================================================
# GIT LOG
# ============================================================

@server.tool()
async def git_log() -> str:
    """
    Show recent Git commits.
    """

    print(
        "🔍 GIT LOG",
        file=sys.stderr,
        flush=True,
    )

    return run_git_command(
        "log",
        "--oneline",
        "-10",
    )

@server.tool()
async def git_add(files: list[str]) -> str:
    """
    Stage files for the next Git commit.
    """

    print(
        f"📦 GIT ADD: {files}",
        file=sys.stderr,
        flush=True,
    )

    return run_git_command(
        "add",
        "--",
        *files,
    )

@server.tool()
async def git_commit(message: str) -> str:
    """
    Create a Git commit with the provided commit message.
    """

    print(
        f"📝 GIT COMMIT: {message}",
        file=sys.stderr,
        flush=True,
    )

    return run_git_command(
        "commit",
        "-m",
        message,
    )

# ============================================================
# START SERVER
# ============================================================

if __name__ == "__main__":

    print(
        "Starting Git MCP Server...",
        file=sys.stderr,
        flush=True,
    )

    server.run(
        transport="stdio"
    )