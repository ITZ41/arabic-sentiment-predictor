"""YouTube Data API v3 client for Arabic comment ingestion."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import Any

import httpx
from loguru import logger

from configs.settings import settings
from src.models.database import SourceType


class YouTubeClient:
    """Async YouTube Data API v3 client."""

    BASE_URL = "https://www.googleapis.com/youtube/v3"

    def __init__(self) -> None:
        self.api_key = settings.youtube_api_key
        self._client: httpx.AsyncClient | None = None

    async def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(timeout=30.0)
        return self._client

    async def close(self) -> None:
        if self._client and not self._client.is_closed:
            await self._client.aclose()

    async def _request(self, endpoint: str, params: dict[str, Any]) -> dict[str, Any]:
        client = await self._get_client()
        params["key"] = self.api_key
        resp = await client.get(f"{self.BASE_URL}/{endpoint}", params=params)
        resp.raise_for_status()
        return resp.json()

    async def search_arabic_videos(
        self,
        query: str,
        max_results: int = 10,
        order: str = "relevance",
    ) -> list[str]:
        """Search for Arabic videos, return video IDs."""
        data = await self._request("search", {
            "q": query,
            "part": "id",
            "type": "video",
            "relevanceLanguage": "ar",
            "maxResults": max_results,
            "order": order,
        })
        return [item["id"]["videoId"] for item in data.get("items", [])]

    async def fetch_comments(
        self,
        video_id: str,
        max_results: int = 100,
    ) -> list[dict[str, Any]]:
        """Fetch top-level comments for a video."""
        data = await self._request("commentThreads", {
            "videoId": video_id,
            "part": "snippet",
            "maxResults": max_results,
            "textFormat": "plainText",
            "order": "relevance",
        })
        comments = []
        for item in data.get("items", []):
            snippet = item["snippet"]["topLevelComment"]["snippet"]
            comments.append({
                "external_id": f"yt_{item['id']}",
                "source": SourceType.YOUTUBE,
                "text": snippet["textDisplay"],
                "timestamp": datetime.fromisoformat(
                    snippet["publishedAt"].replace("Z", "+00:00")
                ),
                "metadata_": {
                    "video_id": video_id,
                    "author": snippet.get("authorDisplayName", ""),
                    "like_count": snippet.get("likeCount", 0),
                },
            })
        logger.info(f"Fetched {len(comments)} YouTube comments for video {video_id}")
        return comments

    async def fetch_comments_for_topic(
        self,
        query: str,
        max_videos: int = 5,
        max_comments_per_video: int = 50,
    ) -> list[dict[str, Any]]:
        """Search videos on topic, then fetch comments from each."""
        video_ids = await self.search_arabic_videos(query, max_results=max_videos)
        tasks = [
            self.fetch_comments(vid, max_results=max_comments_per_video)
            for vid in video_ids
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        all_comments = []
        for vid, result in zip(video_ids, results):
            if isinstance(result, Exception):
                logger.error(f"Failed comments for video {vid}: {result}")
            else:
                all_comments.extend(result)
        return all_comments
