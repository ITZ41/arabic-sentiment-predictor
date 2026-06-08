"""Twitter/X API v2 async client with rate-limit-aware fetching."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import Any

import httpx
from loguru import logger

from configs.settings import settings
from src.models.database import SourceType


class TwitterClient:
    """Async Twitter API v2 client with exponential backoff."""

    BASE_URL = "https://api.twitter.com/2"

    def __init__(self) -> None:
        self.bearer_token = settings.twitter_bearer_token
        self._client: httpx.AsyncClient | None = None
        self._rate_limit_remaining = 300
        self._rate_limit_reset = 0

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                headers={"Authorization": f"Bearer {self.bearer_token}"},
                timeout=30.0,
            )
        return self._client

    async def close(self) -> None:
        if self._client and not self._client.is_closed:
            await self._client.aclose()

    async def _request(
        self, method: str, path: str, params: dict | None = None, retries: int = 3
    ) -> dict[str, Any]:
        """Rate-limit-aware request with exponential backoff."""
        client = await self._get_client()

        for attempt in range(retries):
            # Respect rate limits
            if self._rate_limit_remaining <= 1:
                wait = max(self._rate_limit_reset - asyncio.get_event_loop().time(), 1)
                logger.warning(f"Twitter rate limit hit, waiting {wait:.0f}s")
                await asyncio.sleep(wait)

            resp = await client.request(method, f"{self.BASE_URL}{path}", params=params)

            # Update rate limit tracking
            self._rate_limit_remaining = int(
                resp.headers.get("x-rate-limit-remaining", 300)
            )
            self._rate_limit_reset = int(resp.headers.get("x-rate-limit-reset", 0))

            if resp.status_code == 200:
                return resp.json()
            elif resp.status_code == 429:
                backoff = 2 ** attempt * 15
                logger.warning(f"429 from Twitter, backoff {backoff}s (attempt {attempt + 1})")
                await asyncio.sleep(backoff)
            elif resp.status_code >= 500:
                backoff = 2 ** attempt * 5
                logger.warning(f"Twitter {resp.status_code}, retry in {backoff}s")
                await asyncio.sleep(backoff)
            else:
                resp.raise_for_status()

        raise RuntimeError(f"Twitter API failed after {retries} retries: {path}")

    async def search_recent_arabic(
        self,
        query: str,
        max_results: int = 100,
        start_time: datetime | None = None,
    ) -> list[dict[str, Any]]:
        """Search recent Arabic tweets matching query."""
        params: dict[str, Any] = {
            "query": f"{query} lang:ar",
            "max_results": min(max_results, 100),
            "tweet.fields": "created_at,public_metrics,lang,author_id",
            "expansions": "author_id",
        }
        if start_time:
            params["start_time"] = start_time.isoformat()

        data = await self._request("GET", "/tweets/search/recent", params=params)
        tweets = data.get("data", [])
        logger.info(f"Fetched {len(tweets)} Arabic tweets for query: {query}")
        return tweets

    async def stream_filtered_arabic(
        self,
        keywords: list[str],
        callback: callable,
    ) -> None:
        """Connect to filtered stream for real-time Arabic tweets."""
        # First, set up rules
        rules = [{"value": f"{kw} lang:ar", "tag": kw} for kw in keywords]
        await self._request("POST", "/tweets/search/stream/rules", params={"add": rules})

        client = await self._get_client()
        async with client.stream(
            "GET",
            f"{self.BASE_URL}/tweets/search/stream",
            params={
                "tweet.fields": "created_at,public_metrics,lang",
            },
        ) as resp:
            async for line in resp.aiter_lines():
                if line:
                    import json
                    data = json.loads(line)
                    await callback(data)

    @staticmethod
    def to_raw_post(tweet: dict[str, Any]) -> dict[str, Any]:
        """Convert tweet JSON to RawPost-compatible dict."""
        metrics = tweet.get("public_metrics", {})
        return {
            "external_id": tweet["id"],
            "source": SourceType.TWITTER,
            "text": tweet["text"],
            "timestamp": datetime.fromisoformat(
                tweet["created_at"].replace("Z", "+00:00")
            ),
            "metadata_": {
                "retweet_count": metrics.get("retweet_count", 0),
                "like_count": metrics.get("like_count", 0),
                "reply_count": metrics.get("reply_count", 0),
                "author_id": tweet.get("author_id", ""),
            },
        }
