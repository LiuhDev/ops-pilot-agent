import httpx
from openai import AsyncOpenAI
from pydantic import BaseModel, Field

from ops_pilot.config import settings


class AsyncEmbeddingClient:
    def __init__(self):
        self._client = AsyncOpenAI(
            api_key=settings.embedding_api_key,
            base_url=settings.embedding_base_url,
        )
        self._model = settings.embedding_model

    async def embed_texts(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        if not texts:
            return []
        vectors = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            resp = await self._client.embeddings.create(model=self._model, input=batch)
            ordered = sorted(resp.data, key=lambda item: item.index)
            vectors.extend(item.embedding for item in ordered)
        return vectors

    async def embed_query(self, text: str) -> list[float]:
        return (await self.embed_texts([text]))[0]


class RerankItem(BaseModel):
    index: int = Field(..., description="index")
    score: float = Field(..., description="score")
    document: str = Field(..., description="document")


class AsyncRerankClient:
    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
    ) -> None:
        self._api_key = api_key or settings.reranking_api_key
        self._base_url = (base_url or settings.reranking_base_url).rstrip("/")
        self._model = model or settings.reranking_model

    async def rerank(self, query: str, documents: list[str], top_n: int = 5) -> list[RerankItem]:
        if not documents:
            return []
        url = f"{self._base_url}/rerank"
        headers = {"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"}
        payload = {
            "model": self._model,
            "query": query,
            "documents": documents,
            "top_n": min(top_n, len(documents)),
            "return_documents": False,
        }
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(url, headers=headers, json=payload)
            # 遇到 401/400/500 立刻抛错，不要静默吞掉
            resp.raise_for_status()
            data = resp.json()

        items: list[RerankItem] = []
        for row in data.get("results", []):
            idx = int(row["index"])
            items.append(
                RerankItem(
                    index=idx,
                    score=row["relevance_score"],
                    document=documents[idx],
                )
            )
        items.sort(key=lambda item: item.score, reverse=True)
        return items
