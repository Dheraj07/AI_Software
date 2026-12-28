"""Manual dynamic-tool smoke check."""
import asyncio
from mcp_client import MCPClient


async def main():
    client = MCPClient()
    try:
        await client.connect()
        tool = next(t for t in client.get_langchain_tools() if t.name == "read_file")
        print(await tool.ainvoke({"file_path": "calculator/utils.py"}))
    finally:
        await client.close()


if __name__ == "__main__":
    asyncio.run(main())
