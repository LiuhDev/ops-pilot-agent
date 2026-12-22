from typing import Any

import httpx

from ops_pilot.config import settings


class MesHttpClient:
    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout: float = 5.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        self._base_url = (base_url or settings.mes_base_url).rstrip("/")
        self._api_key = api_key or settings.mes_api_key
        self._timeout = timeout
        self._transport = transport

    def _client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            base_url=self._base_url,
            headers={"X-MES-API-Key": self._api_key},
            timeout=self._timeout,
            transport=self._transport,
        )

    async def query_scada_metrics(self, device_model: str) -> dict[str, Any]:
        async with self._client() as client:
            resp = await client.get(
                f"/api/mes/v1/scada/{device_model.strip().upper()}",
            )
            resp.raise_for_status()
            return resp.json()

    async def read_plc_channel(
        self, plc_model: str = "PLC-S7-1500", channel: str = "AI-02"
    ) -> dict[str, Any]:
        async with self._client() as client:
            resp = await client.get(
                f"/api/mes/v1/plc/{plc_model.strip().upper()}/channels/{channel.strip().upper()}",
            )
            resp.raise_for_status()
            return resp.json()

    async def list_active_alerts(self, device_model: str | None = None) -> dict[str, Any]:
        async with self._client() as client:
            params = (
                {"device_model": device_model.strip().upper()}
                if device_model and device_model.strip()
                else None
            )
            resp = await client.get(
                "/api/mes/v1/alerts",
                params=params,
            )
            resp.raise_for_status()
            return resp.json()

    async def create_work_order(
        self,
        *,
        device_model: str,
        priority: str,
        summary: str,
        action_plan: str,
        idempotency_key: str,
    ) -> dict[str, Any]:
        async with self._client() as client:
            resp = await client.post(
                "/api/mes/v1/work-orders",
                headers={"Idempotency-Key": idempotency_key},
                json={
                    "device_model": device_model.strip().upper(),
                    "priority": priority.strip().upper(),
                    "summary": summary,
                    "action_plan": action_plan,
                },
            )
            resp.raise_for_status()
            return resp.json()

    async def switch_backup_pump(
        self, *, device_model: str, target_pump: str, reason: str, idempotency_key: str
    ) -> dict[str, Any]:
        async with self._client() as client:
            resp = await client.post(
                "/api/mes/v1/pumps/switch",
                headers={"Idempotency-Key": idempotency_key},
                json={
                    "device_model": device_model.strip().upper(),
                    "target_pump": target_pump.strip().upper(),
                    "reason": reason,
                },
            )
            resp.raise_for_status()
            return resp.json()
