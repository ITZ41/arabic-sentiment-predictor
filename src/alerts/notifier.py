"""Alert notification system — email + webhook for sentiment spikes."""

from __future__ import annotations

import asyncio
import json
import smtplib
from email.mime.text import MIMEText
from typing import Any

import httpx
from loguru import logger

from configs.settings import settings


class AlertNotifier:
    """Send sentiment shift alerts via email and/or webhook."""

    def __init__(self) -> None:
        self.smtp_host = settings.alert_email_smtp_host
        self.smtp_port = settings.alert_email_smtp_port
        self.email_from = settings.alert_email_from
        self.email_password = settings.alert_email_password
        self.webhook_url = settings.alert_webhook_url

    async def send_alert(self, alert: dict[str, Any]) -> bool:
        """Send alert through all configured channels."""
        tasks = []

        if self.smtp_host and self.email_from:
            tasks.append(self._send_email(alert))

        if self.webhook_url:
            tasks.append(self._send_webhook(alert))

        if not tasks:
            logger.warning("No alert channels configured")
            return False

        results = await asyncio.gather(*tasks, return_exceptions=True)
        success = any(r is True for r in results if not isinstance(r, Exception))

        if success:
            logger.info(f"Alert sent for topic '{alert.get('topic', '')}'")
        return success

    async def _send_email(self, alert: dict[str, Any]) -> bool:
        """Send alert via email."""
        try:
            subject = (
                f"🚨 Sentiment Shift: {alert['topic']} "
                f"({alert['direction']})"
            )
            body = self._format_alert_text(alert)

            msg = MIMEText(body, "plain", "utf-8")
            msg["Subject"] = subject
            msg["From"] = self.email_from
            msg["To"] = self.email_from  # self-notify; extend for subscribers

            loop = asyncio.get_event_loop()
            await loop.run_in_executor(None, self._sync_send_email, msg)
            return True
        except Exception as e:
            logger.error(f"Email alert failed: {e}")
            return False

    def _sync_send_email(self, msg: MIMEText) -> None:
        with smtplib.SMTP(self.smtp_host, self.smtp_port) as server:
            server.starttls()
            server.login(self.email_from, self.email_password)
            server.send_message(msg)

    async def _send_webhook(self, alert: dict[str, Any]) -> bool:
        """Send alert to webhook URL (Slack, Discord, custom)."""
        try:
            payload = {
                "text": self._format_alert_text(alert),
                "alert": alert,
            }
            async with httpx.AsyncClient() as client:
                resp = await client.post(
                    self.webhook_url,
                    json=payload,
                    timeout=10.0,
                )
                resp.raise_for_status()
            return True
        except Exception as e:
            logger.error(f"Webhook alert failed: {e}")
            return False

    @staticmethod
    def _format_alert_text(alert: dict[str, Any]) -> str:
        direction_emoji = "📈" if alert["direction"] == "positive" else "📉"
        return (
            f"{direction_emoji} Sentiment Shift Alert\n"
            f"Topic: {alert['topic']}\n"
            f"Direction: {alert['direction']}\n"
            f"Z-Score: {alert['z_score']:.2f}\n"
            f"Baseline: {alert['baseline_avg']:.3f}\n"
            f"Current: {alert['current_avg']:.3f}\n"
            f"Window: {alert['window_start']} → {alert['window_end']}\n"
        )
