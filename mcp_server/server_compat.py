"""Keep MCP stdio startup compatible with the installed SDK API."""
try:
    from mcp.server.mcpserver import MCPServer
except ImportError:
    from mcp.server.fastmcp import FastMCP

    def MCPServer(name, description="", version=None):
        return FastMCP(name, instructions=description)
