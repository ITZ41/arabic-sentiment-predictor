"""Orchestrated ingestion pipeline — runs all sources, stores to DB."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import Any

from loguru import logger
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from configs.settings import settings
from src.ingestion.reddit_client import RedditClient
from src.ingestion.twitter_client import TwitterClient
from src.ingestion.youtube_client import YouTubeClient
from src.models.database import RawPost, async_session_factory


class IngestionPipeline:
    """Coordinates multi-source data ingestion into PostgreSQL."""

    def __init__(self) -> None:
        self.twitter = TwitterClient()
        self.reddit = RedditClient()
        self.youtube = YouTubeClient()

    async def close(self) -> None:
        await self.twitter.close()
        await self.youtube.close()

    async def ingest_topic(
        self,
        topic: str,
        twitter_limit: int = 100,
        reddit_limit: int = 50,
        youtube_videos: int = 5,
    ) -> dict[str, int]:
        """Ingest from all sources for a given topic keyword."""
        results: dict[str, int] = {"twitter": 0, "reddit": 0, "youtube": 0, "total": 0}

        # Run all sources concurrently
        twitter_task = self._safe_fetch(
            self.twitter.search_recent_arabic(topic, max_results=twitter_limit),
            "twitter",
        )
        reddit_task = self._safe_fetch(
            self.reddit.fetch_all_arabic_subreddits(limit_per_sub=reddit_limit),
            "reddit",
        )
        youtube_task = self._safe_fetch(
            self.youtube.fetch_comments_for_topic(topic, max_videos=youtube_videos),
            "youtube",
        )

        twitter_posts, reddit_posts, youtube_posts = await asyncio.gather(
            twitter_task, reddit_task, youtube_task
        )

        # Filter: only keep posts matching topic keyword
        all_raw = self._filter_by_topic(
            twitter_posts + reddit_posts + youtube_posts, topic
        )

        # Deduplicate + store
        stored = await self._store_posts(all_raw)
        results["twitter"] = len(twitter_posts)
        results["reddit"] = len(reddit_posts)
        results["youtube"] = len(youtube_posts)
        results["total"] = stored

        logger.info(
            f"Ingestion complete for '{topic}': {stored} new posts stored "
            f"(twitter={len(twitter_posts)}, reddit={len(reddit_posts)}, "
            f"youtube={len(youtube_posts)})"
        )
        return results

    async def _safe_fetch(self, coro: Any, source: str) -> list[dict[str, Any]]:
        try:
            return await coro
        except Exception as e:
            logger.error(f"{source} ingestion failed: {e}")
            return []

    @staticmethod
    def _filter_by_topic(posts: list[dict[str, Any]], topic: str) -> list[dict[str, Any]]:
        """Keep posts containing the topic keyword (Arabic-aware)."""
        return [p for p in posts if topic in p.get("text", "")]

    async def _store_posts(self, posts: list[dict[str, Any]]) -> int:
        """Bulk insert posts, skipping duplicates."""
        if not posts:
            return 0

        stored = 0
        async with async_session_factory() as session:
            for post_data in posts:
                # Check for duplicate
                existing = await session.execute(
                    select(RawPost).where(
                        RawPost.external_id == post_data["external_id"]
                    )
                )
                if existing.scalar_one_or_none():
                    continue

                post = RawPost(**post_data)
                session.add(post)
                stored += 1

            await session.commit()

        return stored
