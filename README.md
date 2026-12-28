# Autonomous AI Software Engineering Agent

A local, tool-driven software engineering agent built with Qwen (Ollama), LangGraph, LangChain and Model Context Protocol (MCP). The agent plans a task, edits files in a dedicated workspace, runs isolated Python tests, reviews the changes and optionally creates a Git commit after explicit human approval.

## Development status

**Phase 4 — Reliability and human-in-the-loop control (implemented; integration verification pending).** This is a local development prototype, not a production-ready sandbox or an independent multi-agent team.

| Phase | Status |
| --- | --- |
| 1. MCP foundation | Implemented |
| 2. Git integration | Implemented |
| 3. Planning, coding and self-correction | Implemented |
| 4. Test/review gates, exact-content commit approval, checkpoints and isolated execution | Implemented; full Docker + Ollama end-to-end validation pending |
| 5. Independent specialist agents and supervisor | Planned |
| 6. GitHub issue-to-PR automation | Planned |
| 7. API and dashboard | Planned |

## Architecture

```mermaid
flowchart TD
    Task[User task] --> Planner
    Planner --> Agent[Agent / execution step]
    Agent --> Tools[MCP filesystem and sandbox tools]
    Tools --> Agent
    Agent --> Advance
    Advance -->|More steps| Agent
    Advance -->|All steps completed| Test
    Test -->|Pass| Review
    Test -->|Repair budget remains| Agent
    Test -->|Budget exhausted or unavailable| Final
    Review -->|Repair budget remains| Agent
    Review -->|Budget exhausted| Final
    Review -->|Pass| Scope[Snapshot validation]
    Scope -->|Eligible commit requested| Approval[Human approval]
    Scope -->|No commit or blocked| Final
    Approval -->|Approve exact snapshot| Commit
    Approval -->|Reject| Final
    Commit --> Final[Final report]
```

LangGraph state is checkpointed locally in SQLite. The planner, executor and reviewer are specialized workflow nodes using the same local model. Git mutation tools are not exposed to the model; the commit node uses a server-side snapshot guard.

## Setup

Install Python 3.11, Git, [Ollama](https://ollama.com/) and Docker. Use a dedicated development machine or disposable VM.

```bash
git clone https://github.com/Dheraj07/AI_Software.git
cd AI_Software
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
ollama pull qwen3:8b
docker build -t ai-software-sandbox:local .
```

Start Ollama if it is not running. The sandbox image contains Python and pytest. For another project, build a trusted image with the required dependencies and set `AI_SOFTWARE_SANDBOX_IMAGE`.

### Run a task

```bash
python -m agent.langgraph_agent --task "Inspect the calculator tests and fix any implementation errors" --test-target calculator/tests
```

Omit `--task` to enter a task interactively. The default test target is the full workspace. Paths are relative to `workspace/`. The agent cannot create files outside it via the filesystem tools.

### Optional human-approved commit

```bash
python -m agent.langgraph_agent --task "Add tests for invalid discounts" --test-target calculator/tests --commit
```

Commits require a clean initial Git tree, passing tests and review, a verified workspace snapshot, and explicit approval of the full proposed diff. Existing staged changes and unrelated changes block automatic commits. New workspace files are included in the proposed diff. A Git commit is local; the agent does not push to a remote.

Git commits are constructed from the immutable approved tree and update the branch with a compare-and-swap against the previous HEAD. This deliberately bypasses Git commit hooks and does not sign commits. If staging fails or the working tree changes concurrently, inspect the Git index before retrying. Do not run concurrent tasks in the same checkout.

### Resume a task

```bash
python -m agent.langgraph_agent --resume coding-task-<id>
```

The Task ID is printed on startup. Saved checkpoints include the proposed diff and human-approval state. Checkpoints from older graph versions are not guaranteed to be compatible; start a new task after upgrading.

Configuration:
- `AI_SOFTWARE_MODEL`: Ollama model (default `qwen3:8b`)
- `OLLAMA_HOST`: endpoint (default `http://localhost:11434`)
- `AI_SOFTWARE_SANDBOX_IMAGE`: trusted local Docker image (default `ai-software-sandbox:local`)

## Tool capabilities

| Server | Tools |
| --- | --- |
| Filesystem | list_files, read_file, write_file |
| Execution | run_python, run_tests |
| Git | git_status, git_diff, git_diff_cached, git_log, git_snapshot, git_commit_approved |

Tool discovery is dynamic, while the executor explicitly allows only the filesystem and isolated Python tools. Test execution, review, Git validation and approval are deterministic graph stages. Failures and timeouts cannot be interpreted as test success based on printed text.

## Security and limitations

- Python execution and pytest require a locally built Docker image; no host execution fallback. The container mounts only the workspace read-only, has no network, drops capabilities and uses CPU/memory/PID limits and a timeout.
- Generated code may still be malicious. Docker is defense in depth, not a guarantee of safe execution. Keep secrets out of the workspace; run in a disposable environment and never expose the Docker socket to the container.
- Filesystem edits are still performed by the local agent. Review changes before trusting or deploying them.
- The Git commit tool is intended for the trusted orchestrator only. Direct access to the MCP server is not an authentication boundary.
- Scope eligibility checks workspace paths and Git snapshots, not semantic task relevance; the reviewer and human still need to inspect the diff.
- Tests run in the current mounted workspace, including ignored files; avoid stale ignored/generated artifacts and ensure project dependencies are reproducible.
- The calculator is an example project, not the only supported test target. The current execution adapter supports Python/pytest only.
- The older demonstration scripts under `agent/` are not the supported production entry point.

## Verification

Run dependency-free regression tests (routing, commit gates and real temporary Git repositories):

```bash
python -m unittest discover -s tests -v
```

Run all configured pytest tests:

```bash
python -m pytest
```

Run the calculator suite in the sandbox:

```bash
docker run --rm --network=none --read-only --tmpfs /tmp \
  --mount "type=bind,source=$(pwd)/workspace,target=/workspace,readonly" \
  -e PYTHONDONTWRITEBYTECODE=1 -e PYTEST_ADDOPTS="-p no:cacheprovider" \
  ai-software-sandbox:local python -m pytest -q calculator/tests
```

## Project structure

```text
agent/
  langgraph_agent.py   # workflow, CLI and checkpointing
  policy.py           # deterministic routing and result validation
  mcp_client.py       # MCP discovery and LangChain tool adaptation
mcp_server/
  filesystem_server.py
  execution_server.py
  sandbox.py          # restricted Docker runner
  git_server.py
  git_safety.py       # Git snapshot and approval-bound commit
tests/                # regression tests
workspace/calculator/ # example project
Dockerfile
requirements.txt
```

## Author

Dheraj Majeti — Computer Science & Engineering, AI / ML / Generative AI / Agentic AI.
