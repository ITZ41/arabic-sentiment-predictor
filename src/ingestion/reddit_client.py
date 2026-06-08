"""Reddit PRAW client for Arabic subreddit ingestion."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import Any

import praw
from loguru import logger

from configs.settings import settings
from src.models.database import SourceType


ARABIC_SUBREDDITS = [
    "arabworld",
    "saudiarabia",
    "Egypt",
    "levantine",
    "arabic",
    "MiddleEast",
]


class RedditClient:
    """Sync PRAW wrapper with async executor for Reddit ingestion."""

    def __init__(self) -> None:
        self.reddit = praw.Reddit(
            client_id=settings.reddit_client_id,
            client_secret=settings.reddit_client_secret,
            user_agent=settings.reddit_user_agent,
        )

    async def fetch_subreddit_posts(
        self,
        subreddit_name: str,
        limit: int = 100,
        sort: str = "new",
    ) -> list[dict[str, Any]]:
        """Fetch recent posts from an Arabic subreddit."""
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None, self._sync_fetch_posts, subreddit_name, limit, sort
        )

    def _sync_fetch_posts(
        self, subreddit_name: str, limit: int, sort: str
    ) -> list[dict[str, Any]]:
        subreddit = self.reddit.subreddit(subreddit_name)
        getter = getattr(subreddit, sort, subreddit.new)
        posts = []
        for submission in getter(limit=limit):
            posts.append({
                "external_id": f"reddit_{submission.id}",
                "source": SourceType.REDDIT,
                "text": f"{submission.title}\n{submission.selftext}",
                "timestamp": datetime.fromtimestamp(
                    submission.created_utc, tz=timezone.utc
                ),
                "metadata_": {
                    "subreddit": subreddit_name,
                    "score": submission.score,
                    "num_comments": submission.num_comments,
                    "url": submission.url,
                    "author": str(submission.author) if submission.author else None,
                },
            })
        logger.info(f"Fetched {len(posts)} posts from r/{subreddit_name}")
        return posts

    async def fetch_all_arabic_subreddits(
        self, limit_per_sub: int = 50
    ) -> list[dict[str, Any]]:
        """Fetch from all configured Arabic subreddits concurrently."""
        tasks = [
            self.fetch_subreddit_posts(name, limit=limit_per_sub)
            for name in ARABIC_SUBREDDITS
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        all_posts = []
        for name, result in zip(ARABIC_SUBREDDITS, results):
            if isinstance(result, Exception):
                logger.error(f"Failed r/{name}: {result}")
            else:
                all_posts.extend(result)
        return all_posts
