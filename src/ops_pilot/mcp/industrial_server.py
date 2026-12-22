import os
from typing import Any

from mcp.server import MCPServer
from mcp.server.transport_security import TransportSecuritySettings

from ops_pilot.tools.mes_client import MesHttpClient
from ops_pilot.tools.security import validate_tool_args


def create_industrial_mcp_server(mes_client: MesHttpClient | None = None) -> MCPServer:
    client = mes_client or MesHttpClient()
    server = MCPServer("ops-pilot-industrial-mes")

    @server.tool()
    async def query_scada_metrics(device_model: str) -> dict[str, Any]:
        validate_tool_args("query_scada_metrics", {"device_model": device_model})
        return await client.query_scada_metrics(device_model)

    @server.tool()
    async def read_plc_channel(
        plc_model: str = "PLC-S7-1500", channel: str = "AI-02"
    ) -> dict[str, Any]:
        validate_tool_args("read_plc_channel", {"plc_model": plc_model, "channel": channel})
        return await client.read_plc_channel(plc_model, channel)

    @server.tool()
    async def list_active_alerts(device_model: str | None = None) -> dict[str, Any]:
        validate_tool_args("list_active_alerts", {"device_model": device_model})
        return await client.list_active_alerts(device_model)

    @server.tool()
    async def create_work_order(
        device_model: str, priority: str, summary: str, action_plan: str, idempotency_key: str
    ) -> dict[str, Any]:
        validate_tool_args(
            "create_work_order",
            {
                "device_model": device_model,
                "priority": priority,
                "summary": summary,
                "action_plan": action_plan,
                "idempotency_key": idempotency_key,
            },
        )
        return await client.create_work_order(
            device_model=device_model,
            priority=priority,
            summary=summary,
            action_plan=action_plan,
            idempotency_key=idempotency_key,
        )

    @server.tool()
    async def switch_backup_pump(
        device_model: str, target_pump: str, reason: str, idempotency_key: str
    ) -> dict[str, Any]:
        validate_tool_args(
            "switch_backup_pump",
            {
                "device_model": device_model,
                "target_pump": target_pump,
                "reason": reason,
                "idempotency_key": idempotency_key,
            },
        )
        return await client.switch_backup_pump(
            device_model=device_model,
            target_pump=target_pump,
            reason=reason,
            idempotency_key=idempotency_key,
        )

    return server


mcp_server = create_industrial_mcp_server()
if __name__ == "__main__":
    transport = os.getenv("MCP_TRANSPORT", "stdio").strip().lower()
    if transport == "streamable-http":
        host = os.getenv("MCP_HOST", "0.0.0.0")
        port = int(os.getenv("MCP_PORT", "8082"))
        security = TransportSecuritySettings(
            enable_dns_rebinding_protection=True,
            allowed_hosts=["127.0.0.1:*", "localhost:*", "ops-mcp-gateway:*"],
        )
        mcp_server.run(
            transport="streamable-http",
            host=host,
            port=port,
            stateless_http=True,
            json_response=True,
            transport_security=security,
        )
    else:
        mcp_server.run(transport="stdio")
