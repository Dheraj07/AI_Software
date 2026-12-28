"""Manual read-only MCP smoke check; does not stage or commit files."""
import asyncio
from mcp_client import MCPClient


async def main():
    client = MCPClient()
    try:
        await client.connect()
        for name in ("git_status", "git_diff", "git_snapshot"):
            result = await client.call_tool(name, {})
            print(name, result)
    finally:
        await client.close()


if __name__ == "__main__":
    asyncio.run(main())
